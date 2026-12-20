#pragma once

#include <cstdint>
#include <stdexcept>
#include <string>

#include "core/tensor.h"

// Device kernels. bf16 tensors are uint16_t buffers; math runs in fp32 (fp64 for accumulations)
// and rounds to bf16 once at the output, matching PyTorch's opmath semantics.
namespace flashrt_train::kernels {

// Row reductions (norm statistics, backward dot products) accumulate in fp32 over consecutive chunks of this many
// elements, then sum the chunk results in order. The chunks run in parallel on the device; host references must use
// the same order. Softmax rows use their own fixed partition: 32 interleaved key sets, set c holding the 8-key runs
// 256 j + 8 c .. +7 (one 16-byte bf16 run per 256-key segment), summed in key order and combined in set order.
constexpr int64_t kReduceChunk = 32;

// ---- dtype / elementwise ---------------------------------------------------------------------------
// Zeroes nbytes of device memory with a kernel on the compute stream (cudaMemset runs on the legacy stream).
void zero_bytes(void* dst, int64_t nbytes);
// dst[r, :width] = src[r, :width] bytes for `rows` rows with their own pitches (bytes): a device-to-device copy by the
// SMs (16-byte vectors when every pitch, width and base allows), where a copy-engine memcpy of the same shape runs at
// a fraction of the memory bandwidth.
void copy_rows(void* dst, int64_t dst_pitch, const void* src, int64_t src_pitch, int64_t width, int64_t rows);
// src [rows, sum of widths] bf16 cut along its columns into up to four arrays, dst[i] [rows, width[i]], in order (a
// piece that is not used: width 0). For a product over stacked weights, whose pieces go to different readers.
void split_columns_bf16(const uint16_t* src, int64_t rows, uint16_t* const dst[4], const int64_t width[4]);
// buf[r, k_len.. k_pitch) = 0 for `rows` bf16 rows of pitch k_pitch: the padding keys of probabilities and logit gradients,
// so that a GEMM over the padded key extent adds exact zeros.
void zero_row_tail_bf16(uint16_t* buf, int64_t rows, int64_t k_len, int64_t k_pitch);
void cast_bf16_to_f32(const uint16_t* in, float* out, int64_t n);
void cast_f32_to_bf16(const float* in, uint16_t* out, int64_t n);
// out[r, :width] = bf16(in[r, :width]) for rows with their own pitches (elements).
void cast_f32_to_bf16_rows(const float* in, int64_t in_pitch, uint16_t* out, int64_t out_pitch, int64_t rows, int64_t width);
void add_bf16(const uint16_t* a, const uint16_t* b, uint16_t* out, int64_t n);           // out may alias a or b
void mul_bf16(const uint16_t* a, const uint16_t* b, uint16_t* out, int64_t n);           // out may alias a or b
void scale_bf16(const uint16_t* in, uint16_t* out, float scale, int64_t n);               // out may alias in
void gelu_tanh_bf16(const uint16_t* in, uint16_t* out, int64_t n);                        // out may alias in
void silu_bf16(const uint16_t* in, uint16_t* out, int64_t n);                             // out may alias in
// out = bf16(bf16(silu(gate)) * up): silu_bf16 then mul_bf16 with their rounding points, in one pass (out may alias gate).
void silu_mul_bf16(const uint16_t* gate, const uint16_t* up, uint16_t* out, int64_t n);
void silu_f32(const float* in, float* out, int64_t n);
// out = exp(in) with the device's expf (the order tests evaluate the softmax exponentials with it).
void exp_f32(const float* in, float* out, int64_t n);
// x[rows * row_len * dim] += table[row_len * dim] (e.g. position embeddings); out may alias x.
void add_broadcast_rows_bf16(const uint16_t* x, const uint16_t* table, uint16_t* out, int64_t rows, int64_t row_len,
                             int64_t dim);
void add_broadcast_rows_f32(const float* x, const float* table, float* out, int64_t rows, int64_t row_len, int64_t dim);
// out[rows, dim] = bf16((a + b) + bias[dim]): a residual stream, a product rounded to bf16 and its bias, the two fp32
// sums in that order and one rounding. out may alias a or b.
void add_rows_bias_bf16(const uint16_t* a, const uint16_t* b, const uint16_t* bias, uint16_t* out, int64_t rows, int64_t dim);
// A rounded product's bias folded into the pass that reads the product next, each biased value bf16(y + bias[d]) as
// add_broadcast_rows_bf16 forms it: x [rows, dim] biased in place and act = gelu_tanh_bf16 of it (act null: none);
// and src [batch, count, width] (per-sample stride src_stride elements) biased into dst (per-sample stride
// dst_stride).
void bias_gelu_tanh_bf16(uint16_t* x, const uint16_t* bias, uint16_t* act, int64_t rows, int64_t dim);
void add_bias_rows_to_bf16(const uint16_t* src, const uint16_t* bias, uint16_t* dst, int64_t batch, int64_t count, int64_t width, int64_t src_stride,
                           int64_t dst_stride);
// The same with a table in b's place: out[rows, row_len, dim] = bf16((x + table[row_len, dim]) + bias[dim]).
void add_table_bias_bf16(const uint16_t* x, const uint16_t* table, const uint16_t* bias, uint16_t* out, int64_t rows, int64_t row_len, int64_t dim);
// ---- fp32 activation streams (a host with fp32 parameters under bf16 autocast keeps its residual streams in fp32;
// linears read bf16 casts of them and write bf16, norms read fp32 and hand the next linear bf16) ----
void add_broadcast_rows_bf16_f32(const uint16_t* x, const float* table, float* out, int64_t rows, int64_t row_len, int64_t dim);
void add_f32(const float* a, const float* b, float* out, int64_t n);          // out may alias a or b
// dst[i] += rows[0][i], then rows[1][i], ... (the adds of `count` add_f32 calls in order, one launch)
void add_rows_f32(float* dst, const float* rows, int64_t count, int64_t width);
// rows x width bf16 slices with their own row strides (elements); out may alias a or b
void add_bf16_rows(const uint16_t* a, const uint16_t* b, uint16_t* out, int64_t rows, int64_t width, int64_t a_stride, int64_t b_stride,
                   int64_t out_stride);
void add_f32_bf16(const float* a, const uint16_t* b, float* out, int64_t n);  // out may alias a
void scale_f32(const float* in, float* out, float scale, int64_t n);           // out may alias in
void add_bf16_into_f32(const uint16_t* src, float* dst, int64_t n, bool accumulate);  // dst = [dst +] widen(src)
// ---- LoRA (PEFT over a bf16 or fp32 linear: the low-rank path computes in fp32 and joins the base output) ----
void add_scaled_f32_into_bf16(const float* src, float scale, uint16_t* dst, int64_t n);  // dst = bf16(float(dst) + src * scale)
void add_scaled_f32(const float* src, float scale, float* dst, int64_t n);               // dst = dst + src * scale
void add_rounded_f32_into_bf16(const float* src, uint16_t* dst, int64_t n);               // dst = bf16(float(dst) + float(bf16(src)))
// ---- a linear of stated order (kernels/shared_arith/linear.cuh) ----
// out f32 [rows, out_features]: for every output element the sum over the inner index k of x[r, k] * weight[o, k] in
// `lanes` lanes, 1 or 32. A lane is the chain p = fma(x[r, k], weight[o, k], p) from +0 over its columns in ascending
// order (every column, or k = c, c + 32, ... for lane c); 32 lanes are added pairwise in index order, five levels;
// then the bias, when given. x f32 or bf16 (widened exactly) [rows, in_features], weight f32 [out_features,
// in_features]. One such sum per element: a row does not depend on the batch, and a host evaluates it bit for bit
// with fmaf. The library's fp32 product splits the inner dimension by the row count for these shapes; this one has
// one order. (One lane over 1024 columns takes tens of microseconds a launch whatever its size; 32 lanes a few.)
void linear_ordered_f32(const DTensor& x, const float* weight, const float* bias, float* out, int64_t rows, int64_t in_features, int64_t out_features,
                        int lanes);
// The 32-lane sums of linear_ordered_f32 for `count` linears over one x in one launch (the same instructions, the same
// bits): weight[l] f32 [out_features, 1024], bias[l] (bias null, or an entry null: none), out[l] f32 [rows, out_features].
// in_features must be 1024 and count 1 to 40; linear_ordered_list_fits also says whether the engine's schedules are on
// (target::kOrderedSchedules), the callers' condition for taking it.
bool linear_ordered_list_fits(int64_t in_features, int count);
void linear_ordered_list_f32(const DTensor& x, const float* const* weight, const float* const* bias, float* const* out, int count, int64_t rows,
                             int64_t in_features, int64_t out_features);
// ---- softmax attention of stated arithmetic (kernels/shared_arith/attention.cuh) ----
// out = the attention of every query row over its group's first `counts[group]` keys and values, by the definition at
// the head of that file: a row's bits depend on the row and on those keys and values alone. q, out [groups, rows,
// minor, head_dim] (q_group elements a group), k, v [groups, keys, minor, head_dim] (kv_group elements a group), all
// bf16; counts int32 [groups] on the device. With w_out (bf16 [groups, minor, rows, w_pitch]) and l_out (fp32 [groups,
// minor, rows]) the weights and their sums are written too (the columns of the 128-key segments the kernel walks, below
// w_pitch: the caller zeroes the rest), and with t_out (fp32, w's layout) the scaled scores; out's bits are the same.
// pairs: q and k are stored with their rotary pairs adjacent (stored column 2 j is column j, 2 j + 1 is head_dim / 2 +
// j); the result is that of the rows in the model's column order.
void attention_stated_bf16(const uint16_t* q, const uint16_t* k, const uint16_t* v, uint16_t* out, const int32_t* counts, uint16_t* w_out,
                           float* l_out, float* t_out, int64_t w_pitch, float scale, int64_t groups, int64_t minor, int64_t rows, int64_t head_dim,
                           int64_t q_group, int64_t kv_group, bool pairs = false);
// Whether the current device runs the stated attention (its launch's own choice takes the device's shared memory a
// block: an H100 or an A100-class device, not an RTX 5090); why, when not, says what the device lacks. On another
// device the attention's calls throw with the same reason.
bool attention_stated_supported(std::string* why = nullptr);
// Whether the current device runs a launch choice of attention_stated_bf16_view (spread, block_rows; 0 0 the launch's
// own): the blocks of a cluster need SM90, each block shape its shared memory.
bool attention_stated_launch_available(int64_t head_dim, int spread, int block_rows, int padded_head_dim = 0);
// A test's view of the same attention: with w_out and l_out also M (m_out, fp32 [groups, minor, rows]), the segments'
// sums l_j (l_seg, fp32 [groups, minor, rows, seg_pitch]) and their products with the values A_j (a_seg, fp32 [groups,
// minor, rows, seg_pitch, head_dim]), each optional; spread (the blocks a row tile's segments are spread over, 1 .. 8)
// and block_rows (32 or 64) are the launch's choices, 0 to let it pick. out's bits are the same with any of them.
// padded_head_dim 64 takes the kernels instantiated for 64 columns (head_dim <= 64; a test's small walk), 0 the usual.
void attention_stated_bf16_view(const uint16_t* q, const uint16_t* k, const uint16_t* v, uint16_t* out, const int32_t* counts, uint16_t* w_out,
                                float* l_out, float* t_out, float* m_out, float* l_seg, float* a_seg, int64_t w_pitch, int64_t seg_pitch, float scale,
                                int64_t groups, int64_t minor, int64_t rows, int64_t head_dim, int64_t q_group, int64_t kv_group, bool pairs, int spread,
                                int block_rows, int padded_head_dim = 0);
// Launches of the stated attention's walk (one block a row tile) that took their scores' products again because the
// scores could not be kept for the second walk (the kernel could share a multiprocessor, no device memory, a capture
// before the memory exists); each cause is printed once on stderr. The same bits either way.
int64_t attention_stated_walk_recomputed();
// The probabilities p = w / l of that attention in a layout whose key columns are not compact: p32 fp32 [batch,
// dst_rows, p32_pitch] (and probs bf16 [batch, dst_rows, k_pitch], optional, its rounding), the `rows` query rows of a
// sample at rows dst_row0 .. . A compact key below counts[b] is its own column; the `tail` keys behind it are the
// columns tail_col ..; every other column is zero.
void attention_stated_probs(const uint16_t* w, const float* l, const int32_t* counts, float* p32, uint16_t* probs, int64_t batch, int64_t rows,
                            int64_t w_pitch, int64_t p32_pitch, int64_t k_pitch, int64_t tail, int64_t tail_col, int64_t dst_rows, int64_t dst_row0);
// dst[b, at[b] + t] = src[b, t] for t < len: rows of `width` bytes (a multiple of 16) to a per-sample position.
void copy_rows_at(void* dst, int64_t dst_len, const void* src, int64_t src_len, const int32_t* at, int64_t len, int64_t width, int64_t batch);
void add_to_counts(const int32_t* in, int32_t* out, int32_t add, int64_t n);  // out = in + add
// out[b] = the number of leading nonzero bytes among the first `limit` of row b of rows [batch, pitch].
void leading_count_u8(const uint8_t* rows, int64_t pitch, int64_t limit, int32_t* out, int64_t batch);
// ---- rollout sampler ----
// out = (x + dt * v) [+ sigma * eps]: the Euler step of a flow rollout and, with `eps`, its flow-SDE form (a Gaussian
// transition of mean x + dt * v). Every product and sum is rounded on its own (no fused multiply-add), as the host's
// tensor expression x + dt * v evaluates; out may alias x.
void policy_step_f32(const float* x, const float* v, const float* eps, float dt, float sigma, float* out, int64_t n);
// out = (a x + b v) + sigma eps (eps may be null: the mean alone), every product and sum rounded on its own.
void policy_step_affine_f32(const float* x, const float* v, const float* eps, float a, float b, float sigma, float* out, int64_t n);
// out f32 [batch, dim] = the mean of bf16 x [batch, tokens, dim] over the tokens with valid [batch, tokens], in token order.
void masked_mean_tokens_bf16(const uint16_t* x, const uint8_t* valid, float* out, int64_t batch, int64_t tokens, int64_t dim);
// The same step with sigma read from one device float (eps required): for a sampler captured as a device graph.
void policy_step_sigma_f32(const float* x, const float* v, const float* eps, float dt, const float* sigma, float* out, int64_t n);
void row_inv_rms_f32(const float* x, float* inv, float eps, int64_t rows, int64_t dim);
void row_mean_inv_std_f32(const float* x, float* mean, float* inv, float eps, int64_t rows, int64_t dim);
void rms_norm_from_inv_f32_to_bf16(const float* x, const float* inv, const float* weight, uint16_t* out, int64_t rows, int64_t dim);
void layer_norm_from_stats_f32_to_bf16(const float* x, const float* mean, const float* inv, const float* weight, const float* bias, uint16_t* out,
                                       int64_t rows, int64_t dim);
void layer_norm_f32_to_bf16(const float* x, const float* weight, const float* bias, uint16_t* out, float eps, int64_t rows, int64_t dim);
void embedding_gather_f32(const float* table, const int64_t* ids, float* out, int64_t count, int64_t dim);
// bf16 copies of fp32 parameter ranges [begin, end) (element indices shared by the fp32 and bf16 layouts).
void cast_ranges_f32_to_bf16(const float* src, uint16_t* dst, const int64_t* begin, const int64_t* end, int64_t tasks);
// out = x + bf16(y * gate) (the host's two rounding points), x/y [batch, len, dim], gate [batch, dim]; out may alias x.
void gated_residual_bf16(const uint16_t* x, const uint16_t* y, const uint16_t* gate, uint16_t* out, int64_t batch,
                         int64_t len, int64_t dim);
// out = bf16(fma(y, gate, x)): the same sum with one rounding, the product unrounded. Same shapes and aliasing. Its
// backward is gated_residual_backward_bf16 (the derivative does not depend on where the forward rounds).
void gated_residual_fma_bf16(const uint16_t* x, const uint16_t* y, const uint16_t* gate, uint16_t* out, int64_t batch, int64_t len, int64_t dim);

// ---- normalization -------------------------------------------------------------------------------
// Activations are bf16 with fp32 statistics. The norm parameters (RMSNorm weight) and the AdaRMS modulation enter the
// fp32 arithmetic as stored: the DTensor overloads take them in bf16 or f32 (a host that keeps its norm weights and
// adaptive-norm dense layers in f32), the pointer overloads in bf16.
// Gemma RMSNorm: out = x * rsqrt(mean(x^2) + eps) * (1 + weight); x/out [rows, dim].
void rms_norm_bf16(const uint16_t* x, const uint16_t* weight, uint16_t* out, float eps, int64_t rows, int64_t dim);
void rms_norm_bf16(const uint16_t* x, const DTensor& weight, uint16_t* out, float eps, int64_t rows, int64_t dim);
// AdaRMS: modulation [batch, 3*dim] = (scale, shift, gate); out = x_hat * (1 + scale) + shift; gate_out [batch, dim] bf16.
void ada_rms_norm_bf16(const uint16_t* x, const uint16_t* modulation, uint16_t* out, uint16_t* gate_out, float eps,
                       int64_t batch, int64_t len, int64_t dim);
void ada_rms_norm_bf16(const uint16_t* x, const DTensor& modulation, uint16_t* out, uint16_t* gate_out, float eps, int64_t batch, int64_t len,
                       int64_t dim);
// LayerNorm computed in fp32, written as bf16 (every consumer is an autocast bf16 Linear).
void layer_norm_bf16(const uint16_t* x, const uint16_t* weight, const uint16_t* bias, uint16_t* out, float eps,
                     int64_t rows, int64_t dim);
// The same three norms from per-row statistics already computed by row_inv_rms / row_mean_inv_std (identical
// arithmetic, one elementwise pass).
void rms_norm_from_inv_bf16(const uint16_t* x, const float* inv, const uint16_t* weight, uint16_t* out, int64_t rows, int64_t dim);
void rms_norm_from_inv_bf16(const uint16_t* x, const float* inv, const DTensor& weight, uint16_t* out, int64_t rows, int64_t dim);
void ada_rms_norm_from_inv_bf16(const uint16_t* x, const float* inv, const uint16_t* modulation, uint16_t* out, uint16_t* gate_out,
                                int64_t batch, int64_t len, int64_t dim);
void ada_rms_norm_from_inv_bf16(const uint16_t* x, const float* inv, const DTensor& modulation, uint16_t* out, uint16_t* gate_out, int64_t batch,
                                int64_t len, int64_t dim);
void layer_norm_from_stats_bf16(const uint16_t* x, const float* mean, const float* inv, const uint16_t* weight, const uint16_t* bias,
                                uint16_t* out, int64_t rows, int64_t dim);
// A row's norm in one launch: the statistics and the outputs together, the same operations in the same order as the
// statistic kernels followed by the elementwise one (the same bits), without the second pass over the rows. inv (and
// mean) receive the rows' statistics as those kernels write them. Rows too long for one block (row_norm_fits false)
// take the separate launches, and with target::kRowNormOneLaunch off every row takes two: the statistics' launch (both
// of LayerNorm's in one), then the apply's.
bool row_norm_fits(int64_t dim);
void rms_norm_rows_bf16(const uint16_t* x, const DTensor& weight, uint16_t* out, float* inv, float eps, int64_t rows, int64_t dim);

// Row statistics in the order of a 256-lane tree, the form a native inference pipeline's norms compute: the row in runs
// of `run` elements, run i in lane i mod 256, a run's terms added together before the lane's partial, the lanes summed
// as a tree (lane i takes i + 16, i + 8, i + 4, i + 2, i + 1; the eight warp sums the same way). The mean of a sum is
// rcp(dim / 4) * (sum / 4) with the device's approximate reciprocal, the inverse deviation the device's approximate
// reciprocal square root of fma(rcp, sum / 4, eps); flush-to-zero throughout. A host does not reproduce the two
// approximate instructions bit for bit; `sums` (optional) receives the raw tree sums, which it does.
// row_inv_rms_tree: inv[rows] = rsqrt(mean(x^2) + eps), a run's term e0^2 then fma(e, e, term); sums [rows].
// row_mean_inv_std_tree: pairs; mean[rows], inv[rows] = rsqrt(mean((x - mean)^2) + eps) with a pair's centered term
// fma(d0, d0, d1 * d1); sums [rows, 2] = the sum and the centered sum of squares.
void row_inv_rms_tree(const uint16_t* x, float* inv, float eps, int64_t rows, int64_t dim, int run = 2, float* sums = nullptr);
void row_mean_inv_std_tree(const uint16_t* x, float* mean, float* inv, float eps, int64_t rows, int64_t dim, float* sums = nullptr);
// out = bf16(fma(inv * (x - mean), weight, bias)) and out = bf16(fma(x * inv, 1 + scale, shift)) (gate_out as
// ada_rms_norm_from_inv_bf16 writes it): the applies of that form, each product and sum as written, flush-to-zero.
// Their backwards are layer_norm_backward_bf16 and ada_rms_norm_backward_bf16 on these statistics.
void layer_norm_fma_from_stats_bf16(const uint16_t* x, const float* mean, const float* inv, const uint16_t* weight, const uint16_t* bias,
                                    uint16_t* out, int64_t rows, int64_t dim);
void ada_rms_norm_fma_from_inv_bf16(const uint16_t* x, const float* inv, const DTensor& modulation, uint16_t* out, uint16_t* gate_out, int64_t batch,
                                    int64_t len, int64_t dim);
void layer_norm_rows_bf16(const uint16_t* x, const uint16_t* weight, const uint16_t* bias, uint16_t* out, float* mean, float* inv, float eps,
                          int64_t rows, int64_t dim);

// The policy schedule's fused boundaries: one launch for what gated_residual_bf16, row_inv_rms and
// ada_rms_norm_from_inv_bf16 compute between two products of an action expert layer, and one for rope_bf16 on the
// queries and the key with the copies of the key and the value behind the prefix's. The same bits as those kernels.
// policy_fused_fits: the shapes they take (the pointers 16-byte aligned besides); they throw on any other.
bool policy_fused_fits(int64_t rows, int64_t dim, int64_t head_dim);
// res = x + bf16(y * gate) with gate the third part of gate_modulation's rows (y null: no residual, the row is x);
// out = the adaptive norm of that row by `modulation` [batch, 3 * dim]. x/y/res/out [batch, len, dim].
// residual_one_rounding: the residual as gated_residual_fma_bf16 forms it.
void policy_ada_norm_bf16(const uint16_t* x, const uint16_t* y, const DTensor* gate_modulation, uint16_t* res, const DTensor& modulation,
                          uint16_t* out, float eps, int64_t batch, int64_t len, int64_t dim, bool residual_one_rounding = false);
// The same boundary in the tree form (row_inv_rms_tree with runs of `run`, then ada_rms_norm_fma_from_inv_bf16): the
// bits of gated_residual_bf16 (or its fma form), row_inv_rms_tree and ada_rms_norm_fma_from_inv_bf16 in one launch.
void policy_ada_norm_tree_bf16(const uint16_t* x, const uint16_t* y, const DTensor* gate_modulation, uint16_t* res, const DTensor& modulation,
                               uint16_t* out, float eps, int64_t batch, int64_t len, int64_t dim, bool residual_one_rounding, int run);
// q [batch, len, heads, head_dim] rotated into q_rot; k and v [batch, len, head_dim] into rows key_pos.. of k_all and
// v_all [batch, key_rows, head_dim], the key rotated; cos/sin [batch, len, head_dim].
void policy_rope_keys_bf16(const uint16_t* q, const uint16_t* k, const uint16_t* v, const uint16_t* cos, const uint16_t* sin, uint16_t* q_rot,
                           uint16_t* k_all, uint16_t* v_all, int64_t batch, int64_t len, int64_t heads, int64_t head_dim, int64_t key_rows,
                           int64_t key_pos);

// ---- attention helpers ---------------------------------------------------------------------------
// RoPE on x [batch, len, heads, head_dim] with cos/sin [batch, len, head_dim]; out must not alias x.
void rope_bf16(const uint16_t* x, const uint16_t* cos, const uint16_t* sin, uint16_t* out, int64_t batch, int64_t len,
               int64_t heads, int64_t head_dim);
// The same over `count` tokens of every sample, read from tokens in_first.. of a [batch, in_len, heads, head_dim] layout
// and written to tokens out_first.. of a [batch, out_len, heads, head_dim] one, with the table rows ([batch, out_len,
// head_dim]) of the output's tokens: rope_bf16's arithmetic per element, so a layout's rows from several sources take no
// copy. Runs the 16-byte form only: returns false (nothing launched) when head_dim % 16 or an operand's alignment does
// not allow it.
bool rope_rows_bf16(const uint16_t* x, int64_t in_len, int64_t in_first, const uint16_t* cos, const uint16_t* sin, uint16_t* out, int64_t out_len,
                    int64_t out_first, int64_t batch, int64_t count, int64_t heads, int64_t head_dim);
// Row softmax of (logits * scale) in fp32. logits/out [batch, q_len * heads, k_len] with query rows grouped as
// (position, head). allowed [batch, q_len, k_len] (1 = attend) may be null. Rows with no allowed key produce
// the uniform distribution (what fp32 softmax over an all -2.38e38 row yields in PyTorch). k_pitch, when nonzero, is
// the row pitch of logits, out, probs, grad_probs, grad_logits and allowed (elements, resp. bytes, between consecutive
// rows; the first k_len of each row are the keys), for buffers padded to keep rows 16-byte aligned.
void masked_softmax_bf16(const uint16_t* logits, const uint8_t* allowed, uint16_t* out, float scale, int64_t batch,
                         int64_t q_len, int64_t heads, int64_t k_len, int64_t k_pitch = 0);
// Same, also writing the fp32 probabilities that were rounded (0 for masked keys, uniform for rows with no allowed key)
// for masked_softmax_backward_from_probs_bf16. probs has its own row pitch (0: k_pitch); a multiple of 8 keeps its rows
// 32-byte aligned for vector stores whatever the bf16 pitch is.
void masked_softmax_with_probs_bf16(const uint16_t* logits, const uint8_t* allowed, uint16_t* out, float* probs, float scale, int64_t batch,
                                    int64_t q_len, int64_t heads, int64_t k_len, int64_t k_pitch = 0, int64_t probs_pitch = 0);
// The same two over fp32 logits: z = logit * scale in fp32 (no bf16 rounding of the scores: the rounding point of the
// host's fused attention kernels); probabilities, their fp32 copy and the pitches as above. The rows share the bf16
// rows' pitch (fp32 rows of a pitch that is a multiple of 8 take 16-byte accesses).
void masked_softmax_f32_logits(const float* logits, const uint8_t* allowed, uint16_t* out, float scale, int64_t batch, int64_t q_len,
                               int64_t heads, int64_t k_len, int64_t k_pitch);
void masked_softmax_with_probs_f32_logits(const float* logits, const uint8_t* allowed, uint16_t* out, float* probs, float scale, int64_t batch,
                                          int64_t q_len, int64_t heads, int64_t k_len, int64_t k_pitch, int64_t probs_pitch);
// Fused masked attention forward (attention.cu): out = softmax(bf16(bf16(q k^T) * scale), masked) v with the eager
// rounding points, without materializing logits or probabilities. q/out [batch, q_tokens * heads, head_dim] (token-major
// rows; a token's heads share its mask row), k/v [batch, k_len, head_dim], allowed [batch, q_tokens, k_len] or null.
// row_max/row_sum/row_count (fp32 [batch, q_tokens * heads], all three or all null) keep the row statistics for the
// backward. head_dim must be 256; heads must divide 64 with at most 8 tokens per 64-row block.
void fused_attention_forward_bf16(const uint16_t* q, const uint16_t* k, const uint16_t* v, const uint8_t* allowed, uint16_t* out, float* row_max,
                                  float* row_sum, float* row_count, float scale, int64_t batch, int64_t q_tokens, int64_t heads, int64_t k_len,
                                  int64_t head_dim);
// Attention of a few query tokens per sequence over a paged bf16 key/value cache (paged_attention.cu): a decode step
// (one token per sequence) or the verify step of speculative decoding (the last sampled token and the draft tokens),
// the query heads of a key/value head and the sequence's query tokens sharing one pass over the keys and values. A
// query token's output depends on its own rows, the keys below its limit, `chunk` and `scale` only: not on the batch,
// the sequence's other query tokens or the physical blocks.
struct PagedAttention {
  const uint16_t* q = nullptr;  // [query tokens of all sequences, q_heads, head_dim]; q head h * group + g uses key/value head h
  uint16_t* out = nullptr;      // same shape
  // the key of (physical block b, key/value head h, slot s): k + b * block_stride + h * head_stride + s * slot_stride
  // (bf16 elements), its value likewise from v
  const uint16_t* k = nullptr;
  const uint16_t* v = nullptr;
  int64_t block_stride = 0, head_stride = 0, slot_stride = 0;
  const int32_t* block_table = nullptr;  // [sequences, table_width]: physical block of a sequence's position / block_size
  const int32_t* q_begin = nullptr;      // [sequences + 1]: running count of query tokens
  const int32_t* seq_len = nullptr;      // [sequences]: keys the sequence's last query token sees (its own included)
  // [sequences] or null: the first key the sequence's query tokens see, a multiple of chunk (null: 0). Nothing below it
  // is read; the result is that of the sequence without those keys.
  const int32_t* seq_first = nullptr;
  int64_t sequences = 0, table_width = 0, block_size = 0, q_heads = 0, kv_heads = 0, head_dim = 0;
  int64_t max_q = 0;    // a bound of the query tokens of a sequence; max_q * q_heads / kv_heads <= 64
  int64_t max_total_keys = 0;  // a bound of the sum of seq_len - seq_first over the sequences with query tokens
  int64_t chunk = 0;           // keys per partial result, a power of two >= 32: part of the arithmetic, keep it fixed
  float scale = 0.0f;
  void* scratch = nullptr;  // paged_attention_scratch_bytes(...) bytes
  int64_t scratch_bytes = 0;
  void* stream = nullptr;   // cudaStream_t
  // null, or [query tokens, gate_pitch] bf16 (gate_pitch 0: q_heads * head_dim): out = bf16(out sigmoid(gate)) with
  // the sigmoid rounded to bf16 first (mul_sigmoid_bf16), in the launch that writes out.
  const uint16_t* gate = nullptr;
  int64_t gate_pitch = 0;
  // The shape of the work, not part of the arithmetic. 0: picked by the launch. Tests set them to cover every one:
  // the rows of a block (16, 24, 32 or 64, at least max_q * q_heads / kv_heads), the K / V tiles it holds (1 or 2)
  // and the warps a group of 16 rows is on (1; 2 for up to 32 rows, the only way a block has 24).
  int32_t block_rows = 0, buffers = 0, group_warps = 0;
  // The order the blocks take the batch's chunks, not part of the arithmetic either: 1, a sequence's chunks one after
  // another; 2, a chunk of every sequence one after another (the pieces of one long sequence over its cache: the
  // blocks running at once read the same keys). 0: 1.
  int32_t chunk_order = 0;
};
int64_t paged_attention_scratch_bytes(int64_t sequences, int64_t kv_heads, int64_t group, int64_t max_q, int64_t max_total_keys, int64_t chunk);
void paged_attention_bf16(const PagedAttention& p);
// Causal attention over a trajectory's rows, fused, forward and backward (causal_attention.cu): no [heads, rows, keys]
// logits or probabilities in memory. q, d_o [q_heads][rows][256] bf16 and k, v [kv_heads][rows][256] bf16 (query head
// h reads key/value head h / (q_heads / kv_heads)); row t sees the keys 0 .. t. The forward writes out [rows][q_heads *
// 256] bf16 (token-major), lse [q_heads][rows] (log2 of the row's sum of exp2(s scale log2 e)) and delta [q_heads][rows]
// (the row's sum of d_o times its fp32 output); the backward reads them and writes d_q [q_heads][rows][256], d_k and d_v
// [kv_heads][rows][256] fp32 (scale applied to d_q and d_k). Every sum in a fixed order: a call's bits are its inputs'.
struct CausalAttention {
  const uint16_t* q = nullptr;
  const uint16_t* k = nullptr;
  const uint16_t* v = nullptr;
  const uint16_t* d_o = nullptr;
  int64_t rows = 0, q_heads = 0, kv_heads = 0;
  float scale = 0.0f;
  uint16_t* out = nullptr;
  float* lse = nullptr;
  float* delta = nullptr;
  float* d_q = nullptr;
  float* d_k = nullptr;
  float* d_v = nullptr;
  // the query backward's rows: q_first .. q_first + q_count - 1 (0: to the last), d_q [q_heads][those rows][256]
  int64_t q_first = 0, q_count = 0;
  // the kernels' loop forms (the same bits whatever they are; -1: by the environment variable, unset: the default):
  // fwd_unroll the forward's first product's loop unrolled by 4, 8 (the default) or 16 (FRT_TRAIN_ATTENTION_FWD_UNROLL);
  // kv_ahead the key/value backward without the next query block's loads ahead (0), with them and its first products'
  // loops unrolled by 4 (1) or whole (2, the default) (FRT_TRAIN_ATTENTION_KV_AHEAD); q_unroll the query backward's dP
  // loop unrolled by 2, 4 or 16 (the default) (FRT_TRAIN_ATTENTION_Q_UNROLL). The defaults are the fastest at 65536
  // rows on sm_80's large tiles (on sm_120's small ones faster than the earlier defaults too).
  int fwd_unroll = -1, kv_ahead = -1, q_unroll = -1;
};
void causal_attention_forward_bf16(const CausalAttention& a);
void causal_attention_backward_kv_bf16(const CausalAttention& a);  // d_k, d_v
void causal_attention_backward_q_bf16(const CausalAttention& a);   // d_q of the rows asked
void causal_attention_backward_bf16(const CausalAttention& a);     // both
// ---- a sample's keys compact (compact_keys.cu): the valid key columns gathered in their order, and the attention's
// probabilities placed back in the layout they were gathered from ----------------------------------------------------
// From a mask row a sample (rows of `pitch` bytes, a nonzero byte valid), of the columns c < limit: index[b, j] the
// j-th valid one in ascending order (-1 from count[b] on), rank[b, c] the position of column c among them (-1 where it
// is not valid, and for c >= limit), count[b] their number. index and rank int32 [batch, width], limit <= width.
void compact_keys_u8(const uint8_t* mask, int64_t pitch, int64_t limit, int32_t* index, int32_t* rank, int64_t width, int32_t* count, int64_t batch);
// dst[b, j] = src[b, index[b, j]] for j < min(counts[b], len): rows of `width` bytes (a multiple of 16), index
// index_pitch entries a sample; dst's rows from counts[b] on are not written.
void gather_rows_index(void* dst, int64_t dst_len, const void* src, int64_t src_len, const int32_t* index, int64_t index_pitch, const int32_t* counts,
                       int64_t len, int64_t width, int64_t batch);
// The probabilities p = w / l (the quotient rounded to nearest) of the stated attention (attention_stated_bf16's w and
// l) over compact keys, placed in the layout the keys were gathered from: p32 fp32 [batch, dst_rows, p32_pitch] (and
// probs bf16 [batch, dst_rows, k_pitch], optional, its rounding), the `rows` query rows of a sample at rows dst_row0 ..
// . counts are the attention's (every key it read); its last `tail` keys (a block's own, behind the gathered ones) are
// the columns tail_col ..; below tail_col, column c holds compact key rank[b, c] (rank int32 [batch, tail_col]; none
// where it is -1); every other column is zero.
void attention_probs_by_rank(const uint16_t* w, const float* l, const int32_t* counts, const int32_t* rank, float* p32, uint16_t* probs, int64_t batch,
                             int64_t rows, int64_t w_pitch, int64_t p32_pitch, int64_t k_pitch, int64_t tail, int64_t tail_col, int64_t dst_rows,
                             int64_t dst_row0);
// ---- A product of few rows in the order of a pinned cuBLASLt algorithm (few_rows_linear.cu) -------------------------
// y[rows, out] = x[rows, in] w[out, in]^T, bf16 operands (packed rows), y bf16 (nearest, ties to even) or (f32_out) the
// fp32 sums: every output summed by mma.sync.m16n8k16 over the inner dimension's chunks of 16 in ascending order, into
// one fp32 accumulator from +0 (order 0: split-K 1, one warp along the inner dimension) or two whose sum is the result
// (the inner dimension sliced over two warps, each taking half of every tile of 64: order 1 its first and second
// halves of 32, order 2 its even and odd chunks of 16); each weight read once. rows at most kFewRowsMax, in a multiple
// of 64, out of 8; operands 16-byte aligned. shape: the launch's (four or eight warps a block, six or ten tiles in
// flight; 4..7 with two accumulators over a pair of warps, orders 1 and 2): the same sums, another speed.
inline constexpr int64_t kFewRowsMax = 64;
inline constexpr int kFewRowsOrders = 3;
inline constexpr int kFewRowsShapes = 8;
bool few_rows_linear_fits(int64_t rows, int64_t in, int64_t out);
// thrown by few_rows_linear_bf16 when the launch shape's tiles do not fit the device's shared memory at those rows
struct FewRowsShapeDoesNotFit : std::runtime_error {
  FewRowsShapeDoesNotFit() : std::runtime_error("few_rows_linear_bf16: the launch shape's tiles do not fit the device's shared memory") {}
};
void few_rows_linear_bf16(const uint16_t* x, const uint16_t* w, void* y, int64_t rows, int64_t in, int64_t out, bool f32_out, int order = 0, int shape = 0);

// ---- A linear over a few rows that only reads its weights (stream_linear.cu) -------------------------------------
// y[rows, out] = x[rows, in] w[out, in]^T: bf16 operands, fp32 accumulation, y bf16 or (f32_out) the fp32 sums.
// A row's result depends on the row, the weights and `segments` (the cut of `in` whose sums are added in order: part
// of the arithmetic, the caller's per layer) and on nothing else: not on the call's other rows or their number.
// `in` must be a multiple of 32 * segments (stream_linear_fits); x and w 16-byte aligned.
bool stream_linear_fits(int64_t in, int64_t out, int64_t segments);
void stream_linear_bf16(const uint16_t* x, const uint16_t* w, void* y, int64_t rows, int64_t in, int64_t out, int64_t segments, bool f32_out,
                        void* stream = nullptr);
// ---- Gated DeltaNet token mixer (gated_delta.cu) ---------------------------------------------------------------
// The rows of several sessions in one launch. Rows are packed session by session: row_begin [sessions + 1] is the
// running count, row_session [rows] the session of a row, slot [sessions] the session's entry in the carried state.
// commit [sessions]: the state written is the one after the session's first commit[s] rows (0: left as it was);
// outputs are given for every row. What a row gets depends on its session's state before the call and the session's
// rows up to it: not on how rows are cut into calls, nor on the other sessions.
//
// Causal depthwise convolution over time and SiLU: out[row, c] = bf16(silu(bf16(sum_j w[c, j] x[t - (width-1) + j]))),
// the inputs before the session's first row taken from carried [slots, channels, width - 1] (zeros for a new session).
// x and out [rows, channels] bf16 (out must not alias x), weight [channels, width] bf16.
void causal_conv_silu_bf16(const uint16_t* x, const uint16_t* weight, uint16_t* carried, const int32_t* slot,
                           const int32_t* row_session, const int32_t* row_begin, const int32_t* commit, uint16_t* out,
                           int64_t sessions, int64_t rows, int64_t channels, int64_t width);
// Rows kept without being given again. A call's rows after the committed ones are speculative; when some of them are
// kept, a later call need not compute them a second time: the kernels stage what such a row did (the convolution its
// input, the rule its update of the state), for the first stage_rows of them, and apply [sessions] tells a call how
// many of a session's staged rows precede its rows. Applying staged rows gives the carried inputs and the state that
// giving the rows again as committed rows gives, bit for bit.
struct CausalConv {
  const uint16_t* x = nullptr;
  const uint16_t* weight = nullptr;
  uint16_t* carried = nullptr;
  const int32_t* slot = nullptr;
  const int32_t* row_session = nullptr;
  const int32_t* row_begin = nullptr;
  const int32_t* commit = nullptr;
  uint16_t* out = nullptr;
  int64_t sessions = 0, rows = 0, channels = 0, width = 0;
  int64_t x_pitch = 0;             // the values from a row of x to the next (0: channels): x may be columns of a wider array
  uint16_t* staged = nullptr;      // [slots, stage_rows, channels] bf16; null: nothing staged, nothing applied
  const int32_t* apply = nullptr;  // [sessions]; null: none
  int64_t stage_rows = 0;
};
void causal_conv_silu_bf16(const CausalConv& p);
// The rule's stage: gated_delta_stage_floats(slots, stage_rows, value_heads) fp32.
int64_t gated_delta_stage_floats(int64_t slots, int64_t stage_rows, int64_t value_heads);
// The gated delta rule token by token and the gated norm of its output (arithmetic and rounding points in
// gated_delta.cu). qkv [rows, 2 * key_heads * 128 + value_heads * 128] bf16: queries, keys, values; a and b
// [rows, value_heads] bf16; z and out [rows, value_heads * 128] bf16; a_log and dt_bias [value_heads] fp32;
// norm_weight [128] bf16; state [slots, value_heads, 128 (key), 128 (value)] fp32.
struct GatedDeltaScan {
  const uint16_t* qkv = nullptr;
  const uint16_t* a = nullptr;
  const uint16_t* b = nullptr;
  const uint16_t* z = nullptr;
  const float* a_log = nullptr;
  const float* dt_bias = nullptr;
  const uint16_t* norm_weight = nullptr;
  float* state = nullptr;
  const int32_t* slot = nullptr;
  const int32_t* row_begin = nullptr;
  const int32_t* commit = nullptr;
  uint16_t* out = nullptr;
  int64_t sessions = 0, key_heads = 0, value_heads = 0, head_dim = 128;
  int64_t z_pitch = 0, gate_pitch = 0;  // the values from a row to the next of z, and of a and b (0: their own widths)
  float norm_eps = 1e-6f;
  bool plain = false;  // the rule written one element at a time: the same codes, slower (the reference of the default)
  float* stage = nullptr;          // staged rows (CausalConv): null: nothing staged, nothing applied
  const int32_t* apply = nullptr;  // [sessions]; null: none
  int64_t stage_rows = 0;
  // the launch's rows (row_begin[sessions], row_begin[0] = 0): known, a head's columns may go over several blocks
  // (column_parts of them: 1, 2, 4 or 8; 0: as many as fill the device, for sessions of 16 rows or more), the same codes
  int64_t rows = 0;
  int column_parts = 0;
};
void gated_delta_scan_bf16(const GatedDeltaScan& p);
// ---- decoder rows (decoder_rows.cu) ----------------------------------------------------------------------------
// Rotary embedding of the first `rot` elements of every head, in place: x [rows, heads, head_dim] bf16, cos and sin
// [rows, rot] bf16 (a row's tables; the host builds them from the row's position along each axis). With the host's
// rounding points: x' = bf16(bf16(x cos) + bf16(rotate_half(x) sin)), rotate_half(x) = (-x[rot/2:], x[:rot/2]).
void partial_rotary_bf16(uint16_t* x, const uint16_t* cos_table, const uint16_t* sin_table, int64_t rows, int64_t heads, int64_t head_dim,
                         int64_t rot);
// The same rotation with fp32 tables, computed in fp32 and rounded once: x' = bf16(x cos + rotate_half(x) sin) (a
// host that keeps its residual stream in fp32 builds its tables in fp32 and rounds the rotated vectors).
void partial_rotary_f32_bf16(uint16_t* x, const float* cos_table, const float* sin_table, int64_t rows, int64_t heads, int64_t head_dim,
                             int64_t rot);
// out = bf16(a * bf16(sigmoid(gate))); out may alias a or gate.
void mul_sigmoid_bf16(const uint16_t* a, const uint16_t* gate, uint16_t* out, int64_t n);
// The same with the gates read as `width` columns of a wider array (gate_pitch elements a row).
void mul_sigmoid_rows_bf16(const uint16_t* a, const uint16_t* gate, int64_t gate_pitch, uint16_t* out, int64_t rows, int64_t width);
// The attention sublayer's rows in one launch, read from the stacked product of its projections ([rows, pitch] bf16:
// the queries' heads at q_offset, the keys' at k_offset, the values' at v_offset): queries and keys normalized
// (row_inv_rms, rms_norm_from_inv_bf16 over head_dim under q_weight / k_weight) and rotated (partial_rotary_f32_bf16
// with cos / sin [rows, rot]), the queries to q_out [rows, heads, head_dim], the keys and the values to row
// cache_at[i] of keys / values [.., kv_heads, head_dim] (scatter_rows_bf16). Element for element those kernels.
struct AttentionRows {
  const uint16_t* stacked = nullptr;
  int64_t pitch = 0, q_offset = 0, k_offset = 0, v_offset = 0;
  int64_t rows = 0, heads = 0, kv_heads = 0, head_dim = 0, rot = 0;
  const uint16_t* q_weight = nullptr;
  const uint16_t* k_weight = nullptr;
  const float* cos = nullptr;
  const float* sin = nullptr;
  float eps = 0.0f;
  uint16_t* q_out = nullptr;
  uint16_t* keys = nullptr;
  uint16_t* values = nullptr;
  const int32_t* cache_at = nullptr;
};
void attention_rows_bf16(const AttentionRows& p);
// dst[index[i], :] = src[i, :] for `rows` rows of `dim` bf16 elements (rows of the stream given as embeddings).
void scatter_rows_bf16(uint16_t* dst, const int32_t* index, const uint16_t* src, int64_t rows, int64_t dim);
void scatter_rows_f32(float* dst, const int32_t* index, const float* src, int64_t rows, int64_t dim);
// Per row of logits [rows, vocab]: lse = log sum exp z and log_prob = z[ids[row]] - lse, in fp32 with a fixed order
// (decoder_rows.cu); a row's result depends on the row alone.
void log_prob_rows_f32(const float* logits, const int64_t* ids, float* log_prob, float* lse, int64_t rows, int64_t vocab);
void log_prob_rows_bf16(const uint16_t* logits, const int64_t* ids, float* log_prob, float* lse, int64_t rows, int64_t vocab);
// A draw per row from softmax(z / temperature[row]) by the Gumbel-max rule with addressed noise: token = argmax_i
// (z_i / T + G_i), G_i a standard Gumbel variate from Philox4x32-10 at counter (i, position[row]) under key
// seed[row], the lowest index on ties. The draw depends on the row's logits, its seed and its position: the same
// token whatever batch, call or step the row is computed in.
// `scratch` (sample_scratch_bytes(rows) of this device's memory, or null), here and in the draws below: with it a
// call of few rows cuts each row's columns over several blocks and merges their winners; the token is the same.
int64_t sample_scratch_bytes(int64_t rows);
void sample_gumbel_rows_f32(const float* logits, const uint64_t* seed, const int64_t* position, const float* temperature, int64_t* token, int64_t rows,
                            int64_t vocab, void* scratch = nullptr);
void sample_gumbel_rows_bf16(const uint16_t* logits, const uint64_t* seed, const int64_t* position, const float* temperature, int64_t* token, int64_t rows,
                             int64_t vocab, void* scratch = nullptr);
// token[row] = the index of the row's largest logit, the lowest on ties.
void argmax_rows_bf16(const uint16_t* logits, int64_t* token, int64_t rows, int64_t vocab);
// The two over a list of the vocabulary: logits [rows, count], column i the token ids[i] (ascending). A token's noise
// is its noise in the draw over the whole vocabulary, so the listed draw is that draw whenever its token is on the
// list and the list holds every token the full draw could have preferred to it.
void sample_gumbel_listed_bf16(const uint16_t* logits, const int64_t* ids, const uint64_t* seed, const int64_t* position, const float* temperature,
                               int64_t* token, int64_t rows, int64_t count, void* scratch = nullptr);
void argmax_listed_bf16(const uint16_t* logits, const int64_t* ids, int64_t* token, int64_t rows, int64_t count);
// The pieces of a draw and of a log-probability when a row's logits are held in shares of the vocabulary (a model cut
// over devices): logits [rows, count] of the tokens first .. first + count - 1.
//   sample_gumbel_share  the share's winner under the full draw's rule and noise, and its winning sum in `score`: the
//                        draw is the share winner with the largest score, the lowest token on ties.
//   max_sum_exp_rows     m = max z and s = sum exp(z - m) over the share (log_prob_rows' order within it):
//                        log sum exp over the row = M + log(sum over shares of s exp(m - M)), M the largest m.
//   pick_rows            out[row] = logits[row, index[row] - first] in fp32, for the rows whose index is not negative
//                        (first: the share's first token, for an index that is a token).
void sample_gumbel_share_f32(const float* logits, int64_t first, const uint64_t* seed, const int64_t* position, const float* temperature, int64_t* token,
                             float* score, int64_t rows, int64_t count, void* scratch = nullptr);
void sample_gumbel_share_bf16(const uint16_t* logits, int64_t first, const uint64_t* seed, const int64_t* position, const float* temperature, int64_t* token,
                              float* score, int64_t rows, int64_t count, void* scratch = nullptr);
void max_sum_exp_rows_f32(const float* logits, float* max_out, float* sum_out, int64_t rows, int64_t count);
void max_sum_exp_rows_bf16(const uint16_t* logits, float* max_out, float* sum_out, int64_t rows, int64_t count);
void pick_rows_f32(const float* logits, const int64_t* index, float* out, int64_t rows, int64_t count, int64_t first = 0);
void pick_rows_bf16(const uint16_t* logits, const int64_t* index, float* out, int64_t rows, int64_t count, int64_t first = 0);
// The k largest logits of every row of a share ([rows, count], the share's first token `first`) and their tokens:
// values [rows, k] fp32 and index [rows, k], larger first, of equal ones the lower token first; -1 where a row has
// no more. A row's result depends on the row alone. k up to 64; scratch: top_rows_scratch_bytes(rows, k) of this
// device's memory.
int64_t top_rows_scratch_bytes(int64_t rows, int64_t k);
void top_rows_f32(const float* logits, float* values, int32_t* index, int64_t rows, int64_t count, int64_t first, int64_t k, void* scratch);
void top_rows_bf16(const uint16_t* logits, float* values, int32_t* index, int64_t rows, int64_t count, int64_t first, int64_t k, void* scratch);
// Two devices with peer access ordering their queues without the host: mark_sequence writes `sequence` to this
// device's flag behind whatever its queue holds; wait_sequence, queued on the other device, returns once the peer's
// flag has reached `sequence` (numbers only grow), so the kernels queued after it may read what the peer wrote before
// the mark, where it lies. A wait that runs to its bound writes the sequence to *late (this device's memory).
// base (this device's memory), when given: the sequence is counted from the number in that cell, so the launches of
// a call take the same arguments whatever the sequences before it.
void mark_sequence(int* flag, int sequence, const int* base = nullptr);
void wait_sequence(const int* peer_flag, int sequence, int* late, const int* base = nullptr);
// A model cut in up to kMaxShares shares: a sublayer's partial results in share order, and what a share's kernel waits
// for and marks (direct exchange between devices with peer access). terms: the P results; waits: the cells of the
// other shares' marks this share waits for (each until it reaches `sequence`, counted from *base when given; a wait
// that runs out writes *late); marks: the cells this share's mark of `sequence` goes into (written before the waits).
// The terms are added left to right in share order, ((t0 + t1) + t2) + ..., each add rounded to fp32, then rounded
// once to bf16: for two shares the bits of bf16(t0 + t1).
inline constexpr int kMaxShares = 4;
struct ShareTerms {
  const float* term[kMaxShares] = {};
  int terms = 0;
  const int* wait[kMaxShares] = {};
  int waits = 0;
  int* mark[kMaxShares] = {};
  int marks = 0;
  int sequence = 0;
  const int* base = nullptr;
  int* late = nullptr;
  // a sum made in columns (sum_columns_to_bf16): every share's y, of which share k wrote the columns
  // [k dim / slices, (k + 1) dim / slices)
  const uint16_t* slice[kMaxShares] = {};
  int slices = 0;
};
// The marks and the waits of t alone (one launch each; none of them when t has none).
void mark_sequences(const ShareTerms& t);
void wait_sequences(const ShareTerms& t);
// out = bf16(((t0 + t1) + t2) + ...): the terms' sum (no waits or marks here).
void sum_terms_to_bf16(const ShareTerms& t, uint16_t* out, int64_t n);
// The same sum for calls of many rows in two launches, with fewer bytes across the devices: each share sums its own
// columns of every row (its slice: dim / terms of them), then every share reads the others' columns where they lie
// (t.slices), instead of every share reading every term of every row. The same adds and roundings per element.
// sum_columns_to_bf16: t's marks first, its waits by every block, then y[:, the share's columns] = the terms' sum.
// gather_columns_bf16: t's marks, its waits, then y = the slices' columns (every share's).
bool share_columns_fit(int64_t dim, int shares);
void sum_columns_to_bf16(const ShareTerms& t, int share, uint16_t* y, int64_t rows, int64_t dim);
void gather_columns_bf16(const ShareTerms& t, uint16_t* y, int64_t rows, int64_t dim);
// out[:, the share's columns] = ((t0 + t1) + t2) + ... in fp32, no rounding after (the terms where they lie; out may be
// one of them, each element read before it is written): a sum of fp32 arrays over the shares, each share summing its
// columns into the array of the one that keeps the sum. No marks or waits (the caller orders it).
void sum_columns_f32(const ShareTerms& t, int share, float* out, int64_t rows, int64_t dim);
// A sublayer's close over an fp32 residual stream in one launch, with the rounding points and the orders of the
// kernels it stands for: y = bf16(a + b) (sum_f32_to_bf16; a and b null: the bf16 y given), x += y (add_f32_bf16),
// out = the norm of x under `weight` in bf16 (row_inv_rms_f32, rms_norm_from_inv_f32_to_bf16). With peer_flag: every
// row first waits, on the device, for the peer's mark of `sequence` (wait_sequence), so a and b may lie on the peer;
// with own_flag the kernel writes this device's mark of `sequence` itself before it waits (mark_sequence, without its
// launch: the kernel is queued behind this device's result).
// add_norm_fits: whether a row of `dim` elements is one this kernel takes.
bool add_norm_fits(int64_t dim);
void add_norm_f32_stream(const float* a, const float* b, const uint16_t* y, float* x, const float* weight, uint16_t* out, int64_t rows, int64_t dim,
                         float eps, const int* peer_flag = nullptr, int sequence = 0, int* late = nullptr, int* own_flag = nullptr,
                         const int* base = nullptr);
// The norm of bf16 rows in one launch: out[row] = bf16(x inv (1 + weight)), inv = 1 / sqrt(mean x^2 + eps), the
// values row_inv_rms and rms_norm_from_inv_bf16 give in two. With b: x = bf16(a + b) (add_bf16), stored at `sum` when
// given; without: x = a. `out` rows lie out_pitch elements apart (0: dim); out may be a, sum may be a or b.
// False, and nothing launched: rows this kernel does not take (dim not whole chunks of 32 or over 16384, operands
// not on 16 bytes).
bool rms_norm_rows_bf16(const uint16_t* a, const uint16_t* b, uint16_t* sum, const uint16_t* weight, uint16_t* out, float eps, int64_t rows, int64_t dim,
                        int64_t out_pitch = 0);
// out = bf16(a + b): two fp32 partial results of one product (its inner dimension cut in two) summed and rounded once.
void sum_f32_to_bf16(const float* a, const float* b, uint16_t* out, int64_t n);
// add_norm_f32_stream over the terms of several shares (y null) or the bf16 y given (t with no terms), its marks
// written first and its waits made by every row's block before it reads the terms. With t.slices (no terms, y null):
// y read from the shares' slices, each column from the share that summed it (sum_columns_to_bf16).
void add_norm_f32_stream_shares(const ShareTerms& t, const uint16_t* y, float* x, const float* weight, uint16_t* out, int64_t rows, int64_t dim, float eps);
// The Philox words behind the noise of indices 0 .. count - 1 at (seed, position), on the device and on the host.
void sample_noise_words(uint64_t seed, int64_t position, uint32_t* out, int64_t count);
uint32_t sample_noise_word_host(uint64_t seed, int64_t position, int64_t index);
// The uniform variate a noise word stands for, strictly inside (0, 1) for every word (the Gumbel variate is
// -log(-log(u)): a u of 0 or 1 would make it infinite and decide a draw by itself).
float sample_noise_uniform_host(uint32_t word);
// [b, l, h, d] <-> [b, h, l, d]
void permute_blhd_to_bhld_bf16(const uint16_t* in, uint16_t* out, int64_t batch, int64_t len, int64_t heads,
                               int64_t head_dim);
void permute_bhld_to_blhd_bf16(const uint16_t* in, uint16_t* out, int64_t batch, int64_t len, int64_t heads,
                               int64_t head_dim);

// ---- inputs / embeddings -------------------------------------------------------------------------
void embedding_gather_bf16(const uint16_t* table, const int64_t* ids, uint16_t* out, int64_t count, int64_t dim);
// images [batch, channels, size, size] -> patches [batch, grid*grid, channels*patch*patch] (Conv2d weight order).
void im2col_patches_bf16(const uint16_t* images, uint16_t* out, int64_t batch, int64_t channels, int64_t size,
                         int64_t patch);
// Same with images and patches each bf16 or f32; a bf16 output rounds f32 pixels (pixel_values.to(weight.dtype)).
void im2col_patches(const DTensor& images, const DTensor& out, int64_t batch, int64_t channels, int64_t size, int64_t patch);
// The patches with the channel last (a patch's element (ky * patch + kx) * channels + c), and a convolution's fp32
// weight [filters, channels, patch, patch] as bf16 rows [filters, patch * patch * channels] in that order, each value
// rounded to nearest even: the two operands of a bf16 product whose inner dimension runs in that order.
void im2col_patches_channels_last_bf16(const uint16_t* images, uint16_t* out, int64_t batch, int64_t channels, int64_t size, int64_t patch);
void conv_weight_channels_last_bf16(const float* weight, uint16_t* out, int64_t filters, int64_t channels, int64_t patch);

// ---- objective ------------------------------------------------------------------------------------
// Blend of actions and noise with per-sample coefficients, fp32 math rounded once to bf16:
//   out[i] = (a0 + a1 * t_b) * actions[i] + (n0 + n1 * t_b) * noise[i],  b = i / per_sample,
// where t_b = time[b] when `time` is given and 1 otherwise. Actions may be bf16 or f32.
void blend_actions_noise_bf16(const uint16_t* actions, const float* noise, const float* time, float a0, float a1, float n0, float n1,
                              uint16_t* out, int64_t per_sample, int64_t n);
void blend_actions_noise_f32(const float* actions, const float* noise, const float* time, float a0, float a1, float n0, float n1,
                             uint16_t* out, int64_t per_sample, int64_t n);
// Same with the output dtype from `out` (bf16 or f32). An f32 output rounds the two products and their sum separately,
// as the host's tensor ops do; n = out.numel().
void blend_actions_noise(const DTensor& actions, const float* noise, const float* time, float a0, float a1, float n0, float n1,
                         const DTensor& out, int64_t per_sample);
// Regression target of a squared-error loss.
enum class Target { kActions, kNoiseMinusActions };
// out[i] (f32) = (pi[i] - target[i])^2, added to out when `accumulate` (fp32 math; actions bf16 or f32 by DTensor dtype).
void squared_error_f32(const uint16_t* pi, const DTensor& actions, const float* noise, Target target, bool accumulate, float* out,
                       int64_t n);
void squared_error_f32(const DTensor& pi, const DTensor& actions, const float* noise, Target target, bool accumulate, float* out);
// grad[i] = scale * (pi[i] - target[i]) (fp32 math), in the dtype of pi (bf16 or f32 for the DTensor overload).
void squared_error_backward_bf16(const uint16_t* pi, const DTensor& actions, const float* noise, Target target, float scale,
                                 uint16_t* grad, int64_t n);
void squared_error_backward(const DTensor& pi, const DTensor& actions, const float* noise, Target target, float scale, const DTensor& grad);
// The same for a weighted loss sum(l * w) / count: grad = 2 * (w / count) * (pi - target), w bf16 or f32 [n], count a device
// f32 (loss_mask_count).
void squared_error_backward_bf16(const uint16_t* pi, const DTensor& actions, const float* noise, Target target, const DTensor& weights,
                                 const float* count, uint16_t* grad, int64_t n);
void squared_error_backward(const DTensor& pi, const DTensor& actions, const float* noise, Target target, const DTensor& weights, const float* count,
                            const DTensor& grad);
// count[0] = max(bf16(sum(w)), 1): the host's `mask.sum().clamp(min=1)` over a bf16 mask (the sum rounds to bf16).
void loss_mask_count(const DTensor& weights, float* count);

// ---- backward ------------------------------------------------------------------------------------
// Gradients are bf16 unless noted. "accumulate" adds into an existing bf16 gradient buffer (PyTorch .grad += ...).
// grad_in may alias grad_out.
void gelu_tanh_backward_bf16(const uint16_t* x, const uint16_t* grad_out, uint16_t* grad_in, int64_t n);
// The same backward writing, in its pass, the activation gelu_tanh_bf16 writes from x (bit for bit): act =
// bf16(gelu(x)), grad_in as above (it may alias grad_out; act is its own tensor).
void gelu_tanh_backward_with_act_bf16(const uint16_t* x, const uint16_t* grad_out, uint16_t* act, uint16_t* grad_in, int64_t n);
void silu_backward_bf16(const uint16_t* x, const uint16_t* grad_out, uint16_t* grad_in, int64_t n);
void silu_backward_f32(const float* x, const float* grad_out, float* grad_in, int64_t n);
// GeGLU out = bf16(gelu_tanh(gate)) * up, identical to gelu_tanh_bf16 followed by mul_bf16. out may alias gate or up.
void geglu_bf16(const uint16_t* gate, const uint16_t* up, uint16_t* out, int64_t n);
// The same over `rows` rows of `width` elements with their own row strides (gate and up share in_stride): the gate and
// up halves of one [rows, 2 * width] GEMM output.
void geglu_rows_bf16(const uint16_t* gate, const uint16_t* up, int64_t in_stride, uint16_t* out, int64_t out_stride, int64_t rows, int64_t width);
// Backward of geglu_rows_bf16: grad_up / grad_gate with grad_stride (they may alias up / gate), grad_out with its stride.
void geglu_backward_rows_bf16(const uint16_t* gate, const uint16_t* up, int64_t in_stride, const uint16_t* grad_out, int64_t grad_out_stride,
                              uint16_t* grad_up, uint16_t* grad_gate, int64_t grad_stride, int64_t rows, int64_t width);
// Its backward, identical to grad_up = mul(grad_out, gelu(gate)); grad_gate = gelu_backward(gate, mul(grad_out, up)).
// Outputs may alias inputs elementwise: grad_up may be `up`, grad_gate may be `gate` or `grad_out`.
void geglu_backward_bf16(const uint16_t* gate, const uint16_t* up, const uint16_t* grad_out, uint16_t* grad_up, uint16_t* grad_gate,
                         int64_t n);
// GeGLU in the logistic form: out = bf16(gelu(gate) * up), gelu(x) = x / (1 + exp(-2 beta x (1 + kappa x^2))), the tanh
// approximation written as a logistic, with one bf16 rounding (of the product). In fp32, flush-to-zero: the exponent's
// inner sum is fma(kappa x, x, 1), the exponent (-2 beta x) times it, the quotient the device's full-range approximate
// division (within two units in the last place, not rounded to nearest: the form a native inference pipeline computes;
// a host cannot evaluate that quotient bit for bit). The aliasing and the strides are geglu_bf16's and geglu_rows_bf16's.
void geglu_logistic_bf16(const uint16_t* gate, const uint16_t* up, uint16_t* out, int64_t n);
void geglu_logistic_rows_bf16(const uint16_t* gate, const uint16_t* up, int64_t in_stride, uint16_t* out, int64_t out_stride, int64_t rows,
                              int64_t width);
// Its backward: grad_up = bf16(grad_out * gelu(gate)) with the forward's gelu, grad_gate = bf16((grad_out * up) * gelu'(gate)),
// gelu'(x) = s + (x s (1 - s)) * 2 beta (1 + 3 kappa x^2) with s = 1 / (1 + e) of the forward's exponent (s by a division
// rounded to nearest, the last sum and the inner sum of the slope as fmas, every other product on its own).
void geglu_logistic_backward_bf16(const uint16_t* gate, const uint16_t* up, const uint16_t* grad_out, uint16_t* grad_up, uint16_t* grad_gate,
                                  int64_t n);
void geglu_logistic_backward_rows_bf16(const uint16_t* gate, const uint16_t* up, int64_t in_stride, const uint16_t* grad_out, int64_t grad_out_stride,
                                       uint16_t* grad_up, uint16_t* grad_gate, int64_t grad_stride, int64_t rows, int64_t width);
// The backward of either form writing, in the same pass, the product the forward of that form writes from the same gate
// and up (geglu_rows_bf16 / geglu_logistic_rows_bf16), bit for bit: prod with prod_stride, the gradients as in the
// backward above (grad_up may alias up, grad_gate may alias gate). prod must not alias an input or a gradient.
void geglu_backward_with_product_rows_bf16(const uint16_t* gate, const uint16_t* up, int64_t in_stride, const uint16_t* grad_out,
                                           int64_t grad_out_stride, uint16_t* prod, int64_t prod_stride, uint16_t* grad_up, uint16_t* grad_gate,
                                           int64_t grad_stride, int64_t rows, int64_t width);
void geglu_logistic_backward_with_product_rows_bf16(const uint16_t* gate, const uint16_t* up, int64_t in_stride, const uint16_t* grad_out,
                                                    int64_t grad_out_stride, uint16_t* prod, int64_t prod_stride, uint16_t* grad_up, uint16_t* grad_gate,
                                                    int64_t grad_stride, int64_t rows, int64_t width);

// Per-row 1 / sqrt(mean(x^2) + eps) in fp32, identical to the forward.
void row_inv_rms(const uint16_t* x, float* inv, float eps, int64_t rows, int64_t dim);
// Gemma RMSNorm(1 + w): grad_x overwritten, grad_weight accumulated (in the weight's dtype for the DTensor overload).
// With `residual` (the residual stream's gradient, [rows, dim]; may alias grad_x): grad_x = bf16(bf16(dx) + residual),
// what add_bf16(residual, dx) gives after the plain call, in the same pass. The same for layer_norm_backward_bf16.
void rms_norm_backward_bf16(const uint16_t* x, const float* inv, const uint16_t* weight, const uint16_t* grad_out,
                            uint16_t* grad_x, uint16_t* grad_weight, int64_t rows, int64_t dim, bool accumulate = true,
                            const uint16_t* residual = nullptr);
void rms_norm_backward_bf16(const uint16_t* x, const float* inv, const DTensor& weight, const uint16_t* grad_out, uint16_t* grad_x,
                            const DTensor& grad_weight, int64_t rows, int64_t dim, bool accumulate = true, const uint16_t* residual = nullptr);
// AdaRMS: grad_gate [batch, dim] is the gradient of the returned gate summed over len; grad_modulation
// [batch, 3*dim] = (d scale, d shift, d gate) is overwritten (in the modulation's dtype); grad_x overwritten.
void ada_rms_norm_backward_bf16(const uint16_t* x, const float* inv, const uint16_t* modulation, const uint16_t* grad_out,
                                const uint16_t* grad_gate, uint16_t* grad_x, uint16_t* grad_modulation, int64_t batch,
                                int64_t len, int64_t dim);
void ada_rms_norm_backward_bf16(const uint16_t* x, const float* inv, const DTensor& modulation, const uint16_t* grad_out,
                                const uint16_t* grad_gate, uint16_t* grad_x, const DTensor& grad_modulation, int64_t batch, int64_t len,
                                int64_t dim);
// LayerNorm: per-row mean and 1 / sqrt(var + eps) (fp32, identical to the forward).
void row_mean_inv_std(const uint16_t* x, float* mean, float* inv, float eps, int64_t rows, int64_t dim);
void layer_norm_backward_bf16(const uint16_t* x, const float* mean, const float* inv, const uint16_t* weight,
                              const uint16_t* grad_out, uint16_t* grad_x, uint16_t* grad_weight, uint16_t* grad_bias,
                              int64_t rows, int64_t dim, bool accumulate = true, const uint16_t* residual = nullptr);
// fp32 residual streams: the norm's input, output gradient and input gradient are fp32, as are its parameters.
void rms_norm_backward_f32(const float* x, const float* inv, const float* weight, const float* grad_out, float* grad_x, float* grad_weight,
                           int64_t rows, int64_t dim, bool accumulate = true);
void layer_norm_backward_f32(const float* x, const float* mean, const float* inv, const float* weight, const float* grad_out, float* grad_x,
                             float* grad_weight, float* grad_bias, int64_t rows, int64_t dim, bool accumulate = true);

// RoPE backward; grad_in must not alias grad_out.
void rope_backward_bf16(const uint16_t* grad_out, const uint16_t* cos, const uint16_t* sin, uint16_t* grad_in, int64_t batch,
                        int64_t len, int64_t heads, int64_t head_dim);
// The same over tokens [first, first + count) of every sample of the [batch, len] layout: those tokens' bits, the
// others of grad_in left as they were (written too when the operands are not 16-byte aligned).
// rope_backward_bf16 over `count` tokens of grad_out's [batch, in_len] layout from in_first (their table rows), written
// to tokens out_first.. of grad_in's [batch, out_len] layout; the 16-byte form only, false when it does not apply.
bool rope_backward_rows_bf16(const uint16_t* grad_out, int64_t in_len, int64_t in_first, const uint16_t* cos, const uint16_t* sin, uint16_t* grad_in,
                             int64_t out_len, int64_t out_first, int64_t batch, int64_t count, int64_t heads, int64_t head_dim);
void rope_backward_tokens_bf16(const uint16_t* grad_out, const uint16_t* cos, const uint16_t* sin, uint16_t* grad_in, int64_t batch, int64_t len,
                               int64_t heads, int64_t head_dim, int64_t first, int64_t count);
// Softmax backward with the fp32 probabilities recomputed from logits exactly as in the forward;
// grad_logits = scale * p * (dp - sum(p * dp)). grad_logits may alias grad_probs.
void masked_softmax_backward_bf16(const uint16_t* logits, const uint8_t* allowed, const uint16_t* grad_probs,
                                  uint16_t* grad_logits, float scale, int64_t batch, int64_t q_len, int64_t heads,
                                  int64_t k_len, int64_t k_pitch = 0);
// The same backward recomputing the probabilities from fp32 logits (masked_softmax_f32_logits's forward); the
// gradient keeps the bf16 rounding points above.
void masked_softmax_backward_f32_logits(const float* logits, const uint8_t* allowed, const uint16_t* grad_probs, uint16_t* grad_logits,
                                        float scale, int64_t batch, int64_t q_len, int64_t heads, int64_t k_len, int64_t k_pitch);
// Those two backwards writing, in the same pass, the bf16 probabilities the forward (masked_softmax_bf16 /
// masked_softmax_f32_logits) writes from the same logits, bit for bit (its keys [0, k_len) of each row; the pitch's
// padding is not written). probs must not alias grad_probs or grad_logits.
void masked_softmax_backward_with_probs_bf16(const uint16_t* logits, const uint8_t* allowed, const uint16_t* grad_probs, uint16_t* grad_logits,
                                             uint16_t* probs, float scale, int64_t batch, int64_t q_len, int64_t heads, int64_t k_len, int64_t k_pitch = 0);
void masked_softmax_backward_with_probs_f32_logits(const float* logits, const uint8_t* allowed, const uint16_t* grad_probs, uint16_t* grad_logits,
                                                   uint16_t* probs, float scale, int64_t batch, int64_t q_len, int64_t heads, int64_t k_len,
                                                   int64_t k_pitch);
// The same backward from masked_softmax_with_probs_bf16's fp32 probabilities (identical result, no recomputation).
// grad_logits may alias grad_probs. probs_pitch as in masked_softmax_with_probs_bf16.
void masked_softmax_backward_from_probs_bf16(const float* probs, const uint8_t* allowed, const uint16_t* grad_probs, uint16_t* grad_logits,
                                             float scale, int64_t batch, int64_t q_len, int64_t heads, int64_t k_len, int64_t k_pitch = 0,
                                             int64_t probs_pitch = 0);
// out = x + bf16(y * gate): grad_y = bf16(grad_out * gate) [batch, len, dim]; grad_gate [batch, dim] = sum over len of
// bf16(grad_out * y) (each product rounded as the host's product tensor is). Both overwritten; grad_y may alias grad_out.
void gated_residual_backward_bf16(const uint16_t* grad_out, const uint16_t* y, const uint16_t* gate, uint16_t* grad_y,
                                  uint16_t* grad_gate, int64_t batch, int64_t len, int64_t dim);

// accum[c] += sum over rows of grad[r, c] (bias grads, position-embedding table grads); grad and accum bf16, or both f32.
// accumulate = false writes the sums (resp. gradients) instead of adding them to the current values.
void sum_rows_accumulate_bf16(const uint16_t* grad, uint16_t* accum, int64_t rows, int64_t cols, bool accumulate = true);
void sum_rows_accumulate(const DTensor& grad, const DTensor& accum, int64_t rows, int64_t cols, bool accumulate = true);
// table_grad[unique_ids[u]] += sum of grad rows order[offsets[u] .. offsets[u+1]) for u < unique_count[0], a device
// value, so the launch (max_unique ids) does not depend on the batch's tokens; unique_ids must be distinct.
void embedding_backward_accumulate_bf16(const uint16_t* grad, const int64_t* unique_ids, const int64_t* offsets,
                                        const int64_t* order, uint16_t* table_grad, const int64_t* unique_count, int64_t max_unique,
                                        int64_t dim);
void embedding_backward_accumulate_f32(const float* grad, const int64_t* unique_ids, const int64_t* offsets, const int64_t* order,
                                       float* table_grad, const int64_t* unique_count, int64_t max_unique, int64_t dim);
// ---- optimizer -----------------------------------------------------------------------------------
// out[t] = sum of x^2 over elements [begin[t], end[t]) of a flat buffer (fp64), one block per task (ranges start on 16-byte
// boundaries; a range is read in 16-byte vectors plus an element-wise tail).
void range_sum_squares_bf16(const uint16_t* x, const int64_t* begin, const int64_t* end, double* out, int64_t tasks);
void range_sum_squares_f32(const float* x, const int64_t* begin, const int64_t* end, double* out, int64_t tasks);
// out[r] = sum of values[first[r] .. last[r]) (fp64).
void range_sum_f64(const double* values, const int64_t* first, const int64_t* last, double* out, int64_t ranges);
// torch fused AdamW (decoupled weight decay) element update: param/grad/states read as fp32, mixed with fp64
// hyperparameters exactly as ATen's adam_math, written back to bf16. The bias corrections are given as computed in
// double; like ATen they enter the update as float. The gradient is first scaled by grad_scale with a bf16 round trip,
// identical to clip_grad_norm_'s in-place bf16 multiply.
void adamw_step_bf16(uint16_t* param, const uint16_t* grad, uint16_t* exp_avg, uint16_t* exp_avg_sq, int64_t n, float grad_scale, double lr,
                     double beta1, double beta2, double eps, double weight_decay, double bias_correction1,
                     double bias_correction2_sqrt);
// torch.optim.AdamW's default (foreach, non-fused) implementation on parameters of `dtype` (bf16 or f32) with grads and
// states in the same dtype: the sequence of list ops, each computed in fp32 and rounded to the dtype
//   grad *= grad_scale (clip_grad_norm_'s multiply, the f32 coefficient rounded to the gradient's dtype first);
//   param *= 1 - lr * wd; exp_avg = lerp(exp_avg, grad, 1 - beta1);
//   exp_avg_sq *= beta2; exp_avg_sq += (1 - beta2) * grad * grad; denom = sqrt(exp_avg_sq) / sqrt(bc2) + eps;
//   param += -(lr / bc1) * exp_avg / denom
// with the python-float hyperparameters entering each op as fp32. `step` is the step count after the increment.
void adamw_step_foreach(DType dtype, void* param, const void* grad, void* exp_avg, void* exp_avg_sq, int64_t n, float grad_scale, double lr,
                        double beta1, double beta2, double eps, double weight_decay, int64_t step);
// The weights a step leaves, from a slice's fp32 masters before and after it: halves[i] (when not null) the host's bf16
// code of after[i] (core/tensor.h f32_to_bf16: nearest, ties to even; an inf or nan its top bits); values[i] (when not
// null) the weight computed with as fp32, the code widened when `rounded`, else after[i]. Per piece of `grain`
// elements: counts[piece] the weights computed with that differ from before's (rounded the same way), sums[piece] the
// fp64 sum over those, in element order, of grad[i] * (now - was), every product, difference and sum rounded on its
// own: the bits of the host's loop over the piece (models/qwen3_5/optimizer.cpp write_back).
void weights_after_step_f32(const float* before, const float* after, const float* grad, uint16_t* halves, float* values, int64_t n, bool rounded,
                            int64_t grain, double* sums, int64_t* counts);
// A bf16 parameter run with an fp32 master copy and fp32 moments (DeepSpeed ZeRO over a bf16 model with torch's fused
// AdamW on the master): g = fp32(grad) * grad_scale, fused fp32 math on the master, param = bf16(master).
// ---- image history (MEM space-time SigLIP): the frames of a camera as a time axis -------------------------
// pe[f, d] = (sin | cos)((f - (frames - 1)) * omega_j) - e(0), omega_j = 1 / 10000^(j / (dim / 2)), computed in fp32 like
// the host's temporal_posemb_sincos and rounded to bf16; out [frames, dim].
void temporal_posemb_bf16(uint16_t* out, int64_t frames, int64_t dim);
// x[(s * frames + f) * tokens + t, :] = bf16(x + pe[f, :]) for every sequence s (the host's x + pe[None, :, None, :]).
void add_frame_table_bf16(uint16_t* x, const uint16_t* pe, int64_t sequences, int64_t frames, int64_t tokens, int64_t dim);
// Frame-major rows [s, f, t] with (h, d) columns <-> time-major [(s, t, h), f, d]: the frames of one token position and
// head as a sequence of `frames` keys, one attention batch entry per (sequence, token, head).
void frames_to_time_major_bf16(const uint16_t* in, uint16_t* out, int64_t sequences, int64_t frames, int64_t tokens, int64_t heads,
                               int64_t head_dim);
void time_major_to_frames_bf16(const uint16_t* in, uint16_t* out, int64_t sequences, int64_t frames, int64_t tokens, int64_t heads,
                               int64_t head_dim);
// allowed[b, q, k] = (k <= q) for `batch` entries of a len x len mask.
void causal_mask(uint8_t* allowed, int64_t batch, int64_t len);
// Fused causal attention over frames (temporal.cu): one warp per (sequence, token, head) entry on the frame-major rows
// [sequences * frames * tokens, heads * head_dim] of q, k, v and out, with the rounding points of the GEMM + masked softmax
// + GEMM path over the time-major layout (frames_to_time_major_bf16 + causal_mask). head_dim must be 72, frames <= 8.
void temporal_attention_forward_bf16(const uint16_t* q, const uint16_t* k, const uint16_t* v, uint16_t* out, float scale, int64_t sequences,
                                     int64_t frames, int64_t tokens, int64_t heads, int64_t head_dim);
// Its backward from q, k, v and the output gradient: d_q, d_k, d_v in the same layout (the softmax backward recomputed
// from q and k, the gradients rounded where the GEMMs rounded).
void temporal_attention_backward_bf16(const uint16_t* q, const uint16_t* k, const uint16_t* v, const uint16_t* d_out, uint16_t* d_q, uint16_t* d_k,
                                      uint16_t* d_v, float scale, int64_t sequences, int64_t frames, int64_t tokens, int64_t heads, int64_t head_dim);
// Fused attention of the SigLIP tower (vision_attention.cu): 256 tokens, heads of 72, no mask, on token-major rows
// [batch, 256, row_stride] with head h at columns h * 72 (q, k, v, out and the gradients alike), with the rounding
// points of the GEMM + masked softmax + GEMM path over the head-major layout. The forward keeps m and l per row
// (fp32 [batch * heads * 256]); the backward takes them and a row_dot scratch of the same size.
void vision_attention_forward_bf16(const uint16_t* q, const uint16_t* k, const uint16_t* v, uint16_t* out, float* row_m, float* row_l, float scale,
                                   int64_t batch, int64_t tokens, int64_t heads, int64_t head_dim, int64_t row_stride);
void vision_attention_backward_bf16(const uint16_t* q, const uint16_t* k, const uint16_t* v, const uint16_t* d_out, const float* row_m,
                                    const float* row_l, float* row_dot, uint16_t* d_q, uint16_t* d_k, uint16_t* d_v, float scale, int64_t batch,
                                    int64_t tokens, int64_t heads, int64_t head_dim, int64_t row_stride);

void adamw_step_fused_master(uint16_t* param, const uint16_t* grad, float* master, float* exp_avg, float* exp_avg_sq, int64_t n, float grad_scale,
                             double lr, double beta1, double beta2, double eps, double weight_decay, double bias_correction1,
                             double bias_correction2_sqrt);
// The same update for an fp32 parameter, which is its own master: fp32 gradient and moments, nothing rounded.
void adamw_step_fused_master_f32(float* param, const float* grad, float* exp_avg, float* exp_avg_sq, int64_t n, float grad_scale, double lr,
                                 double beta1, double beta2, double eps, double weight_decay, double bias_correction1,
                                 double bias_correction2_sqrt);

// ---- fp32 rows of a tower that computes in fp32 (rows_f32.cu) -----------------------------------------------
// Every output element comes from its own row (or image) alone, with sums in a fixed order.
// out = (x - mean) * inv * weight + bias from row_mean_inv_std_f32's statistics; out may alias x.
void layer_norm_from_stats_f32(const float* x, const float* mean, const float* inv, const float* weight, const float* bias, float* out, int64_t rows,
                               int64_t dim);
void gelu_tanh_f32(const float* in, float* out, int64_t n);  // out may alias in
void gelu_erf_f32(const float* in, float* out, int64_t n);   // the exact GELU; out may alias in
// A projection's rows qkv [images * tokens, 3 * heads * head_dim] (q, k, v, each [heads, head_dim]) to head-major
// q, k, v [images * heads, tokens, head_dim], q and k rotated on the way: x cos + rotate_half(x) sin with the tables
// [tokens, head_dim] of an image's tokens, rotate_half(x) = (-x[half:], x[:half]).
void rotary_heads_f32(const float* qkv, const float* cos_table, const float* sin_table, float* q, float* k, float* v, int64_t images, int64_t tokens,
                      int64_t heads, int64_t head_dim);
// Head-major [images * heads, tokens, head_dim] back to rows [images * tokens, heads * head_dim].
void heads_to_rows_f32(const float* in, float* out, int64_t images, int64_t tokens, int64_t heads, int64_t head_dim);
// x [rows, len] = softmax(x * scale) by row, in place.
void softmax_rows_f32(float* x, float scale, int64_t rows, int64_t len);

// ---- their backward (rows_f32_backward.cu) ------------------------------------------------------------------
// The layer norm's backward from the forward's statistics, with the reductions' partial sums in the caller's scratch
// (layer_norm_backward_scratch_floats(rows, dim) floats of the current device): grad_x written, or added to when
// add_x; grad_weight and grad_bias added to (sums over the rows in groups of 64 in order, the groups in order).
int64_t layer_norm_backward_scratch_floats(int64_t rows, int64_t dim);
void layer_norm_backward_f32(const float* x, const float* mean, const float* inv, const float* weight, const float* grad_out, float* grad_x, float* grad_weight,
                             float* grad_bias, int64_t rows, int64_t dim, bool add_x, float* scratch);
// out[c] += sum over rows of x[r, c] (a bias's gradient), in the same fixed order; scratch: column_sums_scratch_floats.
int64_t column_sums_scratch_floats(int64_t rows, int64_t cols);
void column_sums_f32(const float* x, float* out, int64_t rows, int64_t cols, float* scratch);
// grad_in = grad_out * gelu'(in), in the forward's input; grad_in may alias grad_out.
void gelu_tanh_backward_f32(const float* in, const float* grad_out, float* grad_in, int64_t n);
void gelu_erf_backward_f32(const float* in, const float* grad_out, float* grad_in, int64_t n);
// The transpose of rotary_heads_f32: the head-major adjoints of q, k (rotated) and v to the adjoint of the projection's
// rows [images * tokens, 3 * heads * head_dim].
void rotary_heads_backward_f32(const float* d_q, const float* d_k, const float* d_v, const float* cos_table, const float* sin_table, float* d_qkv, int64_t images,
                               int64_t tokens, int64_t heads, int64_t head_dim);
// Rows [images * tokens, heads * head_dim] to head-major [images * heads, tokens, head_dim] (heads_to_rows_f32's inverse).
void rows_to_heads_f32(const float* in, float* out, int64_t images, int64_t tokens, int64_t heads, int64_t head_dim);
// out[i] = sum over k of x[k * count + i], k in order: the images of a group summed.
void images_sum_f32(const float* x, float* out, int64_t images, int64_t count);

// ---- the head of an update (update_head.cu) ----------------------------------------------------------------
// out[r, v] = bf16(coef[r] * exp(z[r, v] - lse[r])): a multiple of every row's distribution (a share's columns of
// it: lse is the row's over all of them), the dense part of a policy-gradient loss's gradient at the logits.
void scaled_softmax_rows_f32_to_bf16(const float* z, const float* lse, const float* coef, uint16_t* out, int64_t rows, int64_t width);
// out[at[i]] = values[i] (distinct places): the entries of that gradient that are not the dense part alone.
void put_values_bf16(uint16_t* out, const int64_t* at, const uint16_t* values, int64_t n);

// ---- pieces of a decoder's backward in fp32 (backward_f32.cu) ----------------------------------------------
// out [rows, width] fp32 = in [rows, width] bf16, each with its own row pitch (columns of a wider array).
void cast_rows_bf16_to_f32(const uint16_t* in, int64_t in_pitch, float* out, int64_t out_pitch, int64_t rows, int64_t width);
// Rows [rows, heads * head_dim] bf16 into a head-major array [heads][tokens][head_dim] at the rows first .. first +
// rows of every head (a call's rows into a whole context's array).
void rows_to_heads_bf16(const uint16_t* in, uint16_t* out, int64_t tokens, int64_t first, int64_t rows, int64_t heads, int64_t head_dim);
// The rows first .. first + rows of a head-major fp32 array [heads][tokens][head_dim] as rows [rows, heads * head_dim].
void heads_to_rows_range_f32(const float* in, float* out, int64_t tokens, int64_t first, int64_t rows, int64_t heads, int64_t head_dim);
// x [rows, width] = softmax(x * scale) by row, causal: row i is query i % queries of a call whose first query has
// `first` keys before it, and sees the keys 0 .. first + i % queries; the entries past them are set to zero.
void softmax_rows_causal_f32(float* x, float scale, int64_t rows, int64_t queries, int64_t width, int64_t first);
// A row softmax's backward, in place: g = p (g - sum(p g)), p the softmax's output and g the adjoint of it.
void softmax_backward_rows_f32(const float* p, float* g, int64_t rows, int64_t len);
// The two above with their results also rounded to bf16 on the way out (as cast_f32_to_bf16 rounds): the same bits as
// each followed by the cast, a pass over the rows fewer. The backward's writes only the bf16 result.
void softmax_rows_causal_f32_bf16(float* x, uint16_t* out, float scale, int64_t rows, int64_t queries, int64_t width, int64_t first);
void softmax_backward_rows_f32_bf16(const float* p, const float* g, uint16_t* out, int64_t rows, int64_t len);
// mul_sigmoid_rows_bf16's backward: out = bf16(a bf16(sigmoid(gate))) -> d_a = d_out s, d_gate = d_out a s (1 - s)
// with s the forward's rounded sigmoid; d_a and d_gate fp32 [rows, width].
void mul_sigmoid_backward_bf16(const uint16_t* a, const uint16_t* gate, int64_t gate_pitch, const uint16_t* d_out, float* d_a, float* d_gate, int64_t rows,
                               int64_t width);
// The RMS norm's backward over an fp32 stream (out = x inv (1 + w), the Gemma form; inv the forward's 1 / rms), with
// the reductions' partial sums in the caller's scratch (rms_norm_backward_scratch_floats(rows, dim) floats of the
// current device) instead of the library's one scratch: what devices that run at once may call. grad_x is written;
// grad_weight takes the sum over rows of x inv g (added to when `accumulate`), the rows summed in groups of 64 in
// order, the groups in order.
int64_t rms_norm_backward_scratch_floats(int64_t rows, int64_t dim);
void rms_norm_backward_f32(const float* x, const float* inv, const float* weight, const float* grad_out, float* grad_x, float* grad_weight, int64_t rows,
                           int64_t dim, bool accumulate, float* scratch);
// The transpose of the partial rotary embedding (partial_rotary_f32_bf16), in place on an adjoint g [rows, heads,
// head_dim] fp32 with the forward's tables [rows, rot].
void partial_rotary_backward_f32(float* g, const float* cos_table, const float* sin_table, int64_t rows, int64_t heads, int64_t head_dim, int64_t rot);

// ---- the Gated DeltaNet token mixer's backward (gated_delta_backward.cu) -----------------------------------
// For a call of one session's rows, in the plain form: the rule's state after every row of the call is kept
// (64 KiB a row and value head), and the backward walks the rows in reverse reading it. A context longer than a call
// is walked call by call from its last, each call given the session's state and carried inputs as they were before
// it and the adjoints the call after it left. Adjoints are fp32; the forward's values are recomputed with its
// rounding points.
int64_t gated_delta_history_floats(int64_t rows, int64_t value_heads);
// history [value_heads][rows][128][128]: the state after each row (GatedDeltaScan's arguments), from `initial`
// [value_heads][128][128] (null: an empty state).
void gated_delta_history_bf16(const uint16_t* qkv, const uint16_t* a, const uint16_t* b, int64_t gate_pitch, const float* a_log, const float* dt_bias,
                              const float* initial, float* history, int64_t rows, int64_t key_heads, int64_t value_heads);
struct GatedDeltaBackward {
  // the forward's inputs (GatedDeltaScan), the state before the call's first row and the history of the call
  const uint16_t* qkv = nullptr;
  const uint16_t* a = nullptr;
  const uint16_t* b = nullptr;
  const uint16_t* z = nullptr;
  int64_t z_pitch = 0, gate_pitch = 0;
  const float* a_log = nullptr;
  const float* dt_bias = nullptr;
  const uint16_t* norm_weight = nullptr;
  const float* initial = nullptr;  // [value_heads][128][128]; null: an empty state
  const float* history = nullptr;
  // [value_heads][128][128] or null: in, the adjoint of the state after the call's last row (what the rows after
  // the call did with it); out, of the state before its first row
  float* adjoint = nullptr;
  const uint16_t* d_out = nullptr;  // the adjoint of the mixer's output [rows, value_heads * 128] bf16
  // scratch [rows, value_heads, 128] each: a value head's adjoints of its key head's q and k
  float* d_q = nullptr;
  float* d_k = nullptr;
  float* d_v = nullptr;      // scratch [rows, value_heads * 128]
  float* d_mixed = nullptr;  // out: the adjoint of qkv [rows, 2 * key_heads * 128 + value_heads * 128]
  float* d_z = nullptr;      // out [rows, value_heads * 128]
  float* d_b = nullptr;      // out [rows, value_heads]
  float* d_a = nullptr;      // out [rows, value_heads]
  float* d_norm = nullptr;   // out [value_heads, 128]: every head's part of the norm weight's gradient (written)
  float* d_a_log = nullptr;  // out [value_heads] (written)
  float* d_dt_bias = nullptr;
  int64_t rows = 0, key_heads = 0, value_heads = 0;
  float norm_eps = 1e-6f;
  // The form. plain: the rule written plainly, a block per value head (the reference); it takes `history` (from
  // gated_delta_history_bf16) and the scratch d_q, d_k, d_v. Otherwise the column form: the rows' parts outside the
  // recurrence, the recurrence by column of the state (the forward's state, m, d and o as its bits); it takes
  // `scratch` (gated_delta_backward_scratch_floats(rows, key_heads, value_heads) floats, the history first:
  // [value_heads][rows][128][128]) and computes the history itself; d_v is not used and dv goes into d_mixed.
  bool plain = false;
  float* scratch = nullptr;
  // the column form's variants (the same bits): the history keeps every history_every-th state (the rule carries
  // the rest forward), or the rule reads each row's inputs a row ahead (ahead; it keeps every state)
  int history_every = 1;
  bool ahead = false;
  // staged: the history's and the rule's kernels with a chunk of rows' inputs in shared memory, the rule's state
  // before each group of history_every rows (1, 2 or 4) read a group ahead (the same bits; qkv, the scratch and the
  // initial state at 16 bytes)
  bool staged = false;
  // The column form in two calls (the same launches, the same bits): phase 1 the launches that read only the
  // forward's inputs and `initial` (the rows' norms and gates, the history; into `scratch`), phase 2 the rest on the
  // scratch a phase 1 of the same arguments filled (the gated norm, the rule, the rows' sums). A call's phase 1 does
  // not wait for the adjoint: it can run on another stream while the call after it computes its phase 2. 0: both.
  int phase = 0;
};
int64_t gated_delta_backward_scratch_floats(int64_t rows, int64_t key_heads, int64_t value_heads);
void gated_delta_backward_bf16(const GatedDeltaBackward& p);
// causal_conv_silu_bf16's backward for a call of one session's rows.
struct CausalConvBackward {
  const uint16_t* x = nullptr;       // the call's inputs [rows, channels] (x_pitch values a row; 0: channels)
  int64_t x_pitch = 0;
  const uint16_t* weight = nullptr;  // [channels, width]
  const uint16_t* before = nullptr;  // the session's carried inputs before the call [channels][width - 1]; null: none
  const float* d_out = nullptr;      // the adjoint of the output [rows, channels]
  // [width - 1][channels] or null: the adjoints, before the SiLU, of the rows after the call (d_head of the call
  // that holds them)
  const float* d_after = nullptr;
  float* d_x = nullptr;              // out: the adjoint of the inputs [rows, channels] (written)
  float* d_weight = nullptr;         // out [channels, width] (added to)
  float* d_head = nullptr;           // out or null [width - 1][channels]: those adjoints of the rows from the call's first on
  int64_t rows = 0, channels = 0, width = 0;
  // the weight's gradient a thread a channel over a window of its inputs (a width of 4; the same bits), else a
  // thread a (channel, tap)
  bool window = true;
};
void causal_conv_silu_backward_bf16(const CausalConvBackward& p);

// ---- an on-policy update's own arithmetic (policy_update.cu) --------------------------------------
// Every operation rounded on its own in fp32, in the order a tensor framework evaluates the expression operation by
// operation: a host that forms the same loss there, or evaluates the stated arithmetic itself, has these bits.

// A view's pixels as the model's input: src uint8 [batch, height, width, 3], dst bf16 [batch, 3, height, width],
// ((u * (1 / 255)) * 2) - 1 in fp32, the reciprocal itself rounded to fp32 (a framework's division by a scalar on the
// device), and rounded to bf16.
void images_u8_to_bf16(const uint8_t* src, uint16_t* dst, int64_t batch, int64_t height, int64_t width);
// Rows of `width` bytes by device indices: dst[r] = src[rows[r]] and dst[rows[r]] = src[r], r < n.
void gather_rows(void* dst, const void* src, const int64_t* rows, int64_t n, int64_t width);
// Rows of `width` bytes from a store in two parts: dst[r] = rows[r] < split ? first[rows[r]] : second[rows[r] - split].
void gather_rows_split(void* dst, const void* first, const void* second, int64_t split, const int64_t* rows, int64_t n, int64_t width);
// Rows of `width` bytes, each of src's n rows `repeat` times in turn: dst[r] = src[r / repeat], r < n * repeat.
void repeat_rows(void* dst, const void* src, int64_t n, int64_t repeat, int64_t width);
// dst[b, t] (rows of `width` bytes, dst_len a sample) = valid[b, t] ? src[b, t] (src_len a sample) : zeros, for the
// first `count` tokens of every sample (valid: [batch, count])
void copy_tokens_where(void* dst, int64_t dst_len, const void* src, int64_t src_len, const uint8_t* valid, int64_t count, int64_t width, int64_t batch);
// dst row i ([n] rows dst_pitch bytes apart) = the first `width` bytes of src row rows[i] (rows src_pitch bytes apart)
void gather_row_spans(void* dst, int64_t dst_pitch, const void* src, int64_t src_pitch, const int64_t* rows, int64_t n, int64_t width);
void scatter_rows(void* dst, const void* src, const int64_t* rows, int64_t n, int64_t width);
// The Gaussian log-probability of a transition x' ~ N(a x + b v, s^2), element by element over the first `horizon`
// actions and `dims` dimensions of [all_horizon, all_dims]: out [n, horizon, dims] =
// base - ((z / 2) z), z = (x' - (a x + b v)) / s. v and x are the call's rows [n, all_horizon, all_dims]; x_next and
// coef = (a, b, s, base) per row belong to a store and are read at rows[r] (null: at r).
void flow_log_prob_elements_f32(const float* v, const float* x, const float* x_next, const float* coef, const int64_t* rows, float* out, int64_t n,
                                int64_t all_horizon, int64_t all_dims, int64_t horizon, int64_t dims);
// out[r] = the row's `width` elements added pair by pair (neighbours, then the sums' neighbours, an odd one carried to
// the next round), so a row's sum does not depend on the rows beside it. The elements are overwritten.
void pairwise_row_sums_f32(float* elements, float* out, int64_t rows, int64_t width);
// PPO's clipped surrogate per decision, loss = max(-adv ratio, -adv clamp(ratio, lo, hi)) weight with
// ratio = exp(logp - old), and the gradient of scale * sum(loss) at logp (a tie between the branches gives each half).
// old, advantage, weight belong to a store (read at rows[r], null: at r). stats [n, 3] = (loss, 1 where the clipped
// branch is the larger, old - logp).
void ppo_surrogate_f32(const float* logp, const float* old, const float* advantage, const float* weight, const int64_t* rows, float lo, float hi,
                       float scale, float* g_logp, float* stats, int64_t n);
// The gradient at v [n, all_horizon, all_dims] from the gradient at each row's log-probability (flow_log_prob_elements
// summed by pairwise_row_sums): the elements outside the scored part get zero.
void flow_log_prob_backward_f32(const float* v, const float* x, const float* x_next, const float* coef, const int64_t* rows, const float* g_logp,
                                float* cotangent, int64_t n, int64_t all_horizon, int64_t all_dims, int64_t horizon, int64_t dims);
void relu_f32(const float* x, float* y, int64_t n);                            // y may alias x
void relu_backward_f32(const float* y, const float* dy, float* dx, int64_t n);  // dx = dy where y > 0; dx may alias dy
// A value loss per decision: max(huber(returns - value), huber(returns - held)) weight, held the value kept within
// `clip` of the rollout's (old); the gradient of scale * sum(loss) at value. old, returns, weight belong to a store
// (read at rows[r], null: at r). stats [n] = the loss.
void clipped_huber_f32(const float* value, const float* old, const float* returns, const float* weight, const int64_t* rows, float clip, float delta,
                       float half_delta, float scale, float* g_value, float* stats, int64_t n);

}  // namespace flashrt_train::kernels
