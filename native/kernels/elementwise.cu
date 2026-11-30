// Elementwise kernels: copies and strided row copies, casts, sums, activations, LoRA's joins, a sampler's step.
#include "kernels/common.cuh"
#include "targets/target.h"

namespace flashrt_train::kernels {

namespace {

// ---- elementwise ---------------------------------------------------------------------------------
__global__ void k_zero_words(uint32_t* dst, int64_t n) {
  const int64_t i = FRT_INDEX();
  if (i < n) dst[i] = 0;
}

__global__ void k_zero_vec(uint4* dst, int64_t n) {
  const int64_t i = FRT_INDEX();
  if (i < n) dst[i] = make_uint4(0, 0, 0, 0);
}

__global__ void k_zero_bytes(uint8_t* dst, int64_t n) {
  const int64_t i = FRT_INDEX();
  if (i < n) dst[i] = 0;
}

// Strided row copies: pitches and width in 16-byte vectors, resp. bytes.
__global__ void k_copy_rows_vec(const uint4* src, int64_t src_pitch, uint4* dst, int64_t dst_pitch, int64_t width, int64_t n) {
  const int64_t i = FRT_INDEX();
  if (i >= n) return;
  const int64_t r = i / width, c = i % width;
  dst[r * dst_pitch + c] = src[r * src_pitch + c];
}

__global__ void k_copy_rows_bytes(const uint8_t* src, int64_t src_pitch, uint8_t* dst, int64_t dst_pitch, int64_t width, int64_t n) {
  const int64_t i = FRT_INDEX();
  if (i >= n) return;
  const int64_t r = i / width, c = i % width;
  dst[r * dst_pitch + c] = src[r * src_pitch + c];
}

__global__ void k_cast_bf16_f32(const uint16_t* in, float* out, int64_t n) {
  const int64_t i = FRT_INDEX();
  if (i < n) out[i] = bf16_load(in[i]);
}

__global__ void k_cast_f32_bf16(const float* in, uint16_t* out, int64_t n) {
  const int64_t i = FRT_INDEX();
  if (i < n) out[i] = bf16_store(in[i]);
}

__global__ void k_cast_f32_bf16_rows(const float* in, int64_t in_pitch, uint16_t* out, int64_t out_pitch, int64_t width, int64_t n) {
  const int64_t i = FRT_INDEX();
  if (i >= n) return;
  const int64_t r = i / width, c = i % width;
  out[r * out_pitch + c] = bf16_store(in[r * in_pitch + c]);
}

__global__ void k_exp_f32(const float* in, float* out, int64_t n) {
  const int64_t i = FRT_INDEX();
  if (i < n) out[i] = std::exp(in[i]);
}

__global__ void k_add(const uint16_t* a, const uint16_t* b, uint16_t* out, int64_t n) {
  const int64_t i = FRT_INDEX();
  if (i < n) out[i] = bf16_store(bf16_load(a[i]) + bf16_load(b[i]));
}

__global__ void k_add_vec(const uint16_t* a, const uint16_t* b, uint16_t* out, int64_t vectors) {
  const int64_t j = FRT_INDEX();
  if (j >= vectors) return;
  float x[8], y[8];
  Vec16<uint16_t>::load(a + j * 8, x);
  Vec16<uint16_t>::load(b + j * 8, y);
  for (int i = 0; i < 8; ++i) x[i] = bf16_load(bf16_store(x[i] + y[i]));
  Vec16<uint16_t>::store(out + j * 8, x);
}

__global__ void k_mul(const uint16_t* a, const uint16_t* b, uint16_t* out, int64_t n) {
  const int64_t i = FRT_INDEX();
  if (i < n) out[i] = bf16_store(bf16_load(a[i]) * bf16_load(b[i]));
}

__global__ void k_scale(const uint16_t* in, uint16_t* out, float scale, int64_t n) {
  const int64_t i = FRT_INDEX();
  if (i < n) out[i] = bf16_store(bf16_load(in[i]) * scale);
}

// 0.5 x (1 + tanh(sqrt(2 / pi) fma(x^3, 0.044715, x))): every rounding point written out (the contraction is the one the
// compiler made of the plain expression before), so each kernel that calls it computes the same bits.
__device__ __forceinline__ float gelu_tanh_elem(float x) {
  const float cube = __fmul_rn(__fmul_rn(x, x), x);
  const float inner = __fmul_rn(__fmaf_rn(cube, 0.044715f, x), 0.7978845608028654f);
  return __fmul_rn(__fmul_rn(x, 0.5f), __fadd_rn(1.0f, tanhf(inner)));
}

__global__ void k_gelu_tanh(const uint16_t* in, uint16_t* out, int64_t n) {
  const int64_t i = FRT_INDEX();
  if (i < n) out[i] = bf16_store(gelu_tanh_elem(bf16_load(in[i])));
}

// The same by 16-byte vectors (n % 8 == 0, aligned bases).
__global__ void k_gelu_tanh_vec(const uint16_t* in, uint16_t* out, int64_t vectors) {
  const int64_t j = FRT_INDEX();
  if (j >= vectors) return;
  float x[8];
  Vec16<uint16_t>::load(in + j * 8, x);
  for (int i = 0; i < 8; ++i) x[i] = gelu_tanh_elem(x[i]);
  Vec16<uint16_t>::store(out + j * 8, x);
}

template <typename T>
__global__ void k_silu(const T* in, T* out, int64_t n) {
  const int64_t i = FRT_INDEX();
  if (i < n) {
    const float x = load_f32(in[i]);
    out[i] = store_as<T>(x / (1.0f + std::exp(-x)));
  }
}

// k_silu then k_mul in one pass: the activation rounded, then the product rounded.
__global__ void k_silu_mul(const uint16_t* gate, const uint16_t* up, uint16_t* out, int64_t n) {
  const int64_t i = FRT_INDEX();
  if (i < n) {
    const float x = bf16_load(gate[i]);
    out[i] = bf16_store(bf16_load(bf16_store(x / (1.0f + std::exp(-x)))) * bf16_load(up[i]));
  }
}

// x + table and (a + b) + bias: the element arithmetic of the scalar and the vector kernels below, each sum rounded
// to fp32 as written, so both forms give the same bits.
__device__ __forceinline__ float broadcast_sum_element(float x, float t) { return __fadd_rn(x, t); }
__device__ __forceinline__ float rows_bias_sum_element(float a, float b, float bias) { return __fadd_rn(__fadd_rn(a, b), bias); }

template <typename T>
__global__ void k_add_broadcast_rows(const T* x, const T* table, T* out, int64_t row_elems, int64_t n) {
  const int64_t i = FRT_INDEX();
  if (i < n) out[i] = store_as<T>(broadcast_sum_element(load_f32(x[i]), load_f32(table[i % row_elems])));
}

// 16-byte vectors (8 bf16 or 4 f32 a thread; row_elems a multiple of the width, every operand aligned): one remainder a
// vector instead of one an element.
template <typename T>
__global__ void k_add_broadcast_rows_vec(const T* x, const T* table, T* out, int64_t row_elems, int64_t vectors) {
  const int64_t j = FRT_INDEX();
  if (j >= vectors) return;
  constexpr int kN = Vec16<T>::kN;
  const int64_t i = j * kN;
  float a[kN], t[kN];
  Vec16<T>::load(x + i, a);
  Vec16<T>::load(table + i % row_elems, t);
#pragma unroll
  for (int k = 0; k < kN; ++k) a[k] = broadcast_sum_element(a[k], t[k]);
  Vec16<T>::store(out + i, a);
}

// fp32 stream + bf16 term (the host's residual add of a bf16 linear output to an fp32 residual: promoted to fp32).
// out[r, :width] = a[r, :width] + b[r, :width] for rows with their own strides (bf16, fp32 add, one rounding)
__global__ void k_add_bf16_rows(const uint16_t* a, const uint16_t* b, uint16_t* out, int64_t width, int64_t a_stride, int64_t b_stride,
                                int64_t out_stride, int64_t n) {
  const int64_t i = FRT_INDEX();
  if (i >= n) return;
  const int64_t r = i / width, d = i % width;
  out[r * out_stride + d] = bf16_store(bf16_load(a[r * a_stride + d]) + bf16_load(b[r * b_stride + d]));
}

__global__ void k_add_f32(const float* a, const float* b, float* out, int64_t n) {
  const int64_t i = FRT_INDEX();
  if (i < n) out[i] = a[i] + b[i];
}

__global__ void k_add_rows_f32(float* dst, const float* rows, int64_t count, int64_t width) {
  const int64_t i = FRT_INDEX();
  if (i >= width) return;
  float sum = dst[i];
  for (int64_t r = 0; r < count; ++r) sum = sum + rows[r * width + i];
  dst[i] = sum;
}

__global__ void k_add_f32_bf16(const float* a, const uint16_t* b, float* out, int64_t n) {
  const int64_t i = FRT_INDEX();
  if (i < n) out[i] = a[i] + bf16_load(b[i]);
}

__global__ void k_add_broadcast_rows_bf16_f32(const uint16_t* x, const float* table, float* out, int64_t row_elems, int64_t n) {
  const int64_t i = FRT_INDEX();
  if (i < n) out[i] = bf16_load(x[i]) + table[i % row_elems];
}

// dst (f32) = [dst +] bf16 src: a bf16-valued gradient returning through the host's fp32 -> bf16 cast
__global__ void k_add_bf16_into_f32(const uint16_t* src, float* dst, bool accumulate, int64_t n) {
  const int64_t i = FRT_INDEX();
  if (i < n) dst[i] = (accumulate ? dst[i] : 0.0f) + bf16_load(src[i]);
}

__global__ void k_scale_f32(const float* in, float* out, float scale, int64_t n) {
  const int64_t i = FRT_INDEX();
  if (i < n) out[i] = in[i] * scale;
}

// LoRA: the fp32 low-rank output (times PEFT's scaling) joins the base output; the host adds a bf16 result to an fp32
// tensor (promoted to fp32) and rounds the sum back to bf16.
__global__ void k_add_scaled_f32_into_bf16(const float* src, float scale, uint16_t* dst, int64_t n) {
  const int64_t i = FRT_INDEX();
  if (i < n) dst[i] = bf16_store(bf16_load(dst[i]) + src[i] * scale);
}

__global__ void k_add_scaled_f32(const float* src, float scale, float* dst, int64_t n) {
  const int64_t i = FRT_INDEX();
  if (i < n) dst[i] = dst[i] + src[i] * scale;
}

__global__ void k_policy_step_f32(const float* x, const float* v, const float* eps, float dt, float sigma, float* out, int64_t n) {
  const int64_t i = FRT_INDEX();
  if (i >= n) return;
  const float mean = __fadd_rn(x[i], __fmul_rn(dt, v[i]));
  out[i] = eps ? __fadd_rn(mean, __fmul_rn(sigma, eps[i])) : mean;
}

// A sampler's step with the mean affine in the state and the velocity: out = (a x + b v) + sigma eps. The flow-SDE
// transitions of on-policy methods are of this form with per-step coefficients; the products and sums are rounded one
// by one, so a host that forms a * x + b * v in fp32 gets the mean's bits.
__global__ void k_policy_step_affine_f32(const float* x, const float* v, const float* eps, float a, float b, float sigma, float* out, int64_t n) {
  const int64_t i = FRT_INDEX();
  if (i >= n) return;
  const float mean = __fadd_rn(__fmul_rn(a, x[i]), __fmul_rn(b, v[i]));
  out[i] = eps ? __fadd_rn(mean, __fmul_rn(sigma, eps[i])) : mean;
}

// out[b, d] = the mean of x[b, t, d] over the tokens t with valid[b, t], summed in token order in fp32 (0 without any).
__global__ void k_masked_mean_tokens(const uint16_t* x, const uint8_t* valid, float* out, int64_t tokens, int64_t dim, int64_t n) {
  const int64_t i = FRT_INDEX();
  if (i >= n) return;
  const int64_t b = i / dim, d = i % dim;
  float sum = 0.0f;
  int64_t count = 0;
  for (int64_t t = 0; t < tokens; ++t) {
    if (!valid[b * tokens + t]) continue;
    sum = __fadd_rn(sum, bf16_load(x[(b * tokens + t) * dim + d]));
    ++count;
  }
  out[i] = count ? sum / static_cast<float>(count) : 0.0f;
}

// The same step with sigma read from the device (a captured sampler: the graph holds the pointer, not the value).
__global__ void k_policy_step_sigma_f32(const float* x, const float* v, const float* eps, float dt, const float* sigma, float* out, int64_t n) {
  const int64_t i = FRT_INDEX();
  if (i >= n) return;
  const float mean = __fadd_rn(x[i], __fmul_rn(dt, v[i]));
  out[i] = __fadd_rn(mean, __fmul_rn(*sigma, eps[i]));
}

// The input gradient through the host's x.to(fp32) cast of the LoRA path: rounded to bf16 there, then summed with the
// base path's bf16 gradient as autograd accumulates two bf16 gradients (in fp32, rounded once).
__global__ void k_add_rounded_f32_into_bf16(const float* src, uint16_t* dst, int64_t n) {
  const int64_t i = FRT_INDEX();
  if (i < n) dst[i] = bf16_store(bf16_load(dst[i]) + bf16_load(bf16_store(src[i])));
}

// bf16 copies of fp32 parameter ranges (element index shared by the two layouts): one block per range.
// Element ranges [begin[t], end[t]) of fp32 values rounded into their bf16 shadows: kCastChunks blocks per range, each
// striding over its range (a few large ranges would otherwise be a few blocks: the refresh after a step is memory-bound
// and needs the whole device).
inline constexpr int kCastChunks = 32;

__global__ void k_cast_ranges_f32_bf16(const float* src, uint16_t* dst, const int64_t* begin, const int64_t* end, int64_t tasks) {
  const int64_t task = blockIdx.x / kCastChunks, chunk = blockIdx.x % kCastChunks;
  if (task >= tasks) return;
  const int64_t stride = static_cast<int64_t>(blockDim.x) * kCastChunks;
  for (int64_t i = begin[task] + chunk * blockDim.x + threadIdx.x; i < end[task]; i += stride) dst[i] = bf16_store(src[i]);
}

// x + y * gate with the host's two rounding points: y * gate is a bf16 tensor before the add. A single rounding of the
// fused expression would land on the other side where y * gate sits near half an ulp of x, and on massive-activation
// channels (x in the hundreds, ulp 2-4) the increment is nearly the same for every token, so such a difference is a
// coherent shift of a whole channel, not noise.
__global__ void k_gated_residual(const uint16_t* x, const uint16_t* y, const uint16_t* gate, uint16_t* out, int64_t len,
                                 int64_t dim, int64_t n) {
  const int64_t i = FRT_INDEX();
  if (i < n) {
    const int64_t d = i % dim;
    const int64_t b = i / (len * dim);
    const float gated = bf16_load(bf16_store(bf16_load(y[i]) * bf16_load(gate[b * dim + d])));
    out[i] = bf16_store(bf16_load(x[i]) + gated);
  }
}

// (a + b) + bias[d]: the two sums in that order in fp32, one rounding to bf16.
__global__ void k_add_rows_bias(const uint16_t* a, const uint16_t* b, const uint16_t* bias, uint16_t* out, int64_t dim, int64_t n) {
  const int64_t i = FRT_INDEX();
  if (i < n) out[i] = bf16_store(rows_bias_sum_element(bf16_load(a[i]), bf16_load(b[i]), bf16_load(bias[i % dim])));
}

// 8 elements a thread (dim a multiple of 8, every operand 16-byte aligned).
__global__ void k_add_rows_bias_vec(const uint16_t* a, const uint16_t* b, const uint16_t* bias, uint16_t* out, int64_t dim, int64_t vectors) {
  const int64_t j = FRT_INDEX();
  if (j >= vectors) return;
  const int64_t i = j * 8;
  float x[8], y[8], z[8];
  Vec16<uint16_t>::load(a + i, x);
  Vec16<uint16_t>::load(b + i, y);
  Vec16<uint16_t>::load(bias + i % dim, z);
#pragma unroll
  for (int k = 0; k < 8; ++k) x[k] = rows_bias_sum_element(x[k], y[k], z[k]);
  Vec16<uint16_t>::store(out + i, x);
}

// A rounded product's bias folded into its consumers (bf16 rows [rows, dim], bias [dim]): the biased value
// bf16(y + bias) is broadcast_sum_element rounded, as add_broadcast_rows_bf16 writes it.
// x = bf16(x + bias) in place and act = bf16(gelu_tanh(x)) of that value (act null: the bias alone).
__global__ void k_bias_gelu_tanh(uint16_t* x, const uint16_t* bias, uint16_t* act, int64_t dim, int64_t n) {
  const int64_t i = FRT_INDEX();
  if (i >= n) return;
  const uint16_t biased = bf16_store(broadcast_sum_element(bf16_load(x[i]), bf16_load(bias[i % dim])));
  x[i] = biased;
  if (act) act[i] = bf16_store(gelu_tanh_elem(bf16_load(biased)));
}

__global__ void k_bias_gelu_tanh_vec(uint16_t* x, const uint16_t* bias, uint16_t* act, int64_t dim, int64_t vectors) {
  const int64_t j = FRT_INDEX();
  if (j >= vectors) return;
  const int64_t i = j * 8;
  float v[8], b[8];
  Vec16<uint16_t>::load(x + i, v);
  Vec16<uint16_t>::load(bias + i % dim, b);
#pragma unroll
  for (int k = 0; k < 8; ++k) v[k] = bf16_load(bf16_store(broadcast_sum_element(v[k], b[k])));
  Vec16<uint16_t>::store(x + i, v);  // exact: the values are bf16 already
  if (!act) return;
#pragma unroll
  for (int k = 0; k < 8; ++k) v[k] = gelu_tanh_elem(v[k]);
  Vec16<uint16_t>::store(act + i, v);
}

// dst[b, t, :] = bf16(src[b, t, :] + bias) for t < count: rows of `width` to rows with their own per-sample strides (a
// projected feature row into its place in a sequence).
__global__ void k_add_bias_rows_to(const uint16_t* src, const uint16_t* bias, uint16_t* dst, int64_t count, int64_t width, int64_t src_stride,
                                   int64_t dst_stride, int64_t n) {
  const int64_t i = FRT_INDEX();
  if (i >= n) return;
  const int64_t per = count * width, b = i / per, e = i - b * per, d = e % width;
  dst[b * dst_stride + e] = bf16_store(broadcast_sum_element(bf16_load(src[b * src_stride + e]), bf16_load(bias[d])));
}

__global__ void k_add_bias_rows_to_vec(const uint16_t* src, const uint16_t* bias, uint16_t* dst, int64_t count, int64_t width, int64_t src_stride,
                                       int64_t dst_stride, int64_t vectors) {
  const int64_t j = FRT_INDEX();
  if (j >= vectors) return;
  const int64_t per = count * width, i = j * 8, b = i / per, e = i - b * per;
  float v[8], t[8];
  Vec16<uint16_t>::load(src + b * src_stride + e, v);
  Vec16<uint16_t>::load(bias + e % width, t);
#pragma unroll
  for (int k = 0; k < 8; ++k) v[k] = broadcast_sum_element(v[k], t[k]);
  Vec16<uint16_t>::store(dst + b * dst_stride + e, v);
}

// The same with a table of `period` elements in b's place, repeated over the rows: bf16((x + table) + bias).
__global__ void k_add_table_bias(const uint16_t* x, const uint16_t* table, const uint16_t* bias, uint16_t* out, int64_t dim, int64_t period, int64_t n) {
  const int64_t i = FRT_INDEX();
  if (i < n) out[i] = bf16_store(__fadd_rn(__fadd_rn(bf16_load(x[i]), bf16_load(table[i % period])), bf16_load(bias[i % dim])));
}

// The same sum with one rounding: y * gate enters the add unrounded (the product of two bf16 values is exact in fp32,
// so the fma is the sum of the exact product and x, rounded to fp32 and then to bf16).
__global__ void k_gated_residual_fma(const uint16_t* x, const uint16_t* y, const uint16_t* gate, uint16_t* out, int64_t len, int64_t dim, int64_t n) {
  const int64_t i = FRT_INDEX();
  if (i < n) {
    const int64_t d = i % dim;
    const int64_t b = i / (len * dim);
    out[i] = bf16_store(std::fma(bf16_load(y[i]), bf16_load(gate[b * dim + d]), bf16_load(x[i])));
  }
}

}  // namespace

void copy_rows(void* dst, int64_t dst_pitch, const void* src, int64_t src_pitch, int64_t width, int64_t rows) {
  if (width <= 0 || rows <= 0) return;
  if (width % 16 == 0 && dst_pitch % 16 == 0 && src_pitch % 16 == 0 && aligned_to(dst, 16) && aligned_to(src, 16)) {
    FRT_LAUNCH(k_copy_rows_vec, rows * (width / 16), static_cast<const uint4*>(src), src_pitch / 16, static_cast<uint4*>(dst), dst_pitch / 16, width / 16);
    return;
  }
  FRT_LAUNCH(k_copy_rows_bytes, rows * width, static_cast<const uint8_t*>(src), src_pitch, static_cast<uint8_t*>(dst), dst_pitch, width);
}

struct ColumnPieces {
  uint16_t* dst[4];
  int64_t first[5];  // the pieces' first columns, and the total
};

__global__ void k_split_columns(const uint16_t* src, ColumnPieces pieces, int64_t n) {
  const int64_t i = FRT_INDEX();
  if (i >= n) return;
  const int64_t total = pieces.first[4], r = i / total, c = i % total;
  int p = 0;
  while (c >= pieces.first[p + 1]) ++p;
  pieces.dst[p][r * (pieces.first[p + 1] - pieces.first[p]) + (c - pieces.first[p])] = src[i];
}

// The same in 16-byte vectors (8 elements): the pieces' first columns and the total in vectors.
__global__ void k_split_columns_vec(const uint4* src, ColumnPieces pieces, int64_t n) {
  const int64_t i = FRT_INDEX();
  if (i >= n) return;
  const int64_t total = pieces.first[4], r = i / total, c = i % total;
  int p = 0;
  while (c >= pieces.first[p + 1]) ++p;
  reinterpret_cast<uint4*>(pieces.dst[p])[r * (pieces.first[p + 1] - pieces.first[p]) + (c - pieces.first[p])] = src[i];
}

void split_columns_bf16(const uint16_t* src, int64_t rows, uint16_t* const dst[4], const int64_t width[4]) {
  ColumnPieces pieces;
  pieces.first[0] = 0;
  bool vectors = aligned_to(src, 16);
  for (int i = 0; i < 4; ++i) {
    pieces.dst[i] = dst[i];
    pieces.first[i + 1] = pieces.first[i] + width[i];
    vectors = vectors && width[i] % 8 == 0 && (width[i] == 0 || aligned_to(dst[i], 16));
  }
  if (vectors) {
    for (int i = 1; i <= 4; ++i) pieces.first[i] /= 8;
    FRT_LAUNCH(k_split_columns_vec, rows * pieces.first[4], reinterpret_cast<const uint4*>(src), pieces);
    return;
  }
  FRT_LAUNCH(k_split_columns, rows * pieces.first[4], src, pieces);
}

__global__ void k_zero_row_tail(uint16_t* buf, int64_t k_len, int64_t k_pitch, int64_t n) {
  const int64_t i = FRT_INDEX();
  if (i >= n) return;
  const int64_t tail = k_pitch - k_len, r = i / tail, c = i % tail;
  buf[r * k_pitch + k_len + c] = 0;
}

void zero_row_tail_bf16(uint16_t* buf, int64_t rows, int64_t k_len, int64_t k_pitch) {
  if (k_pitch <= k_len) return;
  FRT_LAUNCH(k_zero_row_tail, rows * (k_pitch - k_len), buf, k_len, k_pitch);
}

void zero_bytes(void* dst, int64_t nbytes) {
  const int64_t vectors = reinterpret_cast<uintptr_t>(dst) % 16 == 0 ? nbytes / 16 : 0;
  FRT_LAUNCH(k_zero_vec, vectors, static_cast<uint4*>(dst));
  const int64_t rest = nbytes - vectors * 16, words = rest / 4;
  auto* tail = static_cast<uint8_t*>(dst) + vectors * 16;
  FRT_LAUNCH(k_zero_words, words, reinterpret_cast<uint32_t*>(tail));
  FRT_LAUNCH(k_zero_bytes, rest - words * 4, tail + words * 4);
}

void cast_bf16_to_f32(const uint16_t* in, float* out, int64_t n) { FRT_LAUNCH(k_cast_bf16_f32, n, in, out); }

void cast_f32_to_bf16(const float* in, uint16_t* out, int64_t n) { FRT_LAUNCH(k_cast_f32_bf16, n, in, out); }

void cast_f32_to_bf16_rows(const float* in, int64_t in_pitch, uint16_t* out, int64_t out_pitch, int64_t rows, int64_t width) {
  FRT_LAUNCH(k_cast_f32_bf16_rows, rows * width, in, in_pitch, out, out_pitch, width);
}

void add_bf16(const uint16_t* a, const uint16_t* b, uint16_t* out, int64_t n) {
  if (vectorizable<uint16_t>(n, a, b, out)) {
    FRT_LAUNCH(k_add_vec, n / 8, a, b, out);
  } else {
    FRT_LAUNCH(k_add, n, a, b, out);
  }
}

void mul_bf16(const uint16_t* a, const uint16_t* b, uint16_t* out, int64_t n) { FRT_LAUNCH(k_mul, n, a, b, out); }

void scale_bf16(const uint16_t* in, uint16_t* out, float scale, int64_t n) { FRT_LAUNCH(k_scale, n, in, out, scale); }

void gelu_tanh_bf16(const uint16_t* in, uint16_t* out, int64_t n) {
  if (n % 8 == 0 && aligned_to(in, 16) && aligned_to(out, 16)) {
    FRT_LAUNCH(k_gelu_tanh_vec, n / 8, in, out);
    return;
  }
  FRT_LAUNCH(k_gelu_tanh, n, in, out);
}

void silu_bf16(const uint16_t* in, uint16_t* out, int64_t n) { FRT_LAUNCH(k_silu<uint16_t>, n, in, out); }

void silu_mul_bf16(const uint16_t* gate, const uint16_t* up, uint16_t* out, int64_t n) { FRT_LAUNCH(k_silu_mul, n, gate, up, out); }

void silu_f32(const float* in, float* out, int64_t n) { FRT_LAUNCH(k_silu<float>, n, in, out); }

void add_broadcast_rows_bf16(const uint16_t* x, const uint16_t* table, uint16_t* out, int64_t rows, int64_t row_len,
                             int64_t dim) {
  if (target::kSumVectors && vectorizable<uint16_t>(row_len * dim, x, table, out)) {
    FRT_LAUNCH(k_add_broadcast_rows_vec<uint16_t>, rows * row_len * dim / 8, x, table, out, row_len * dim);
    return;
  }
  FRT_LAUNCH(k_add_broadcast_rows<uint16_t>, rows * row_len * dim, x, table, out, row_len * dim);
}

void exp_f32(const float* in, float* out, int64_t n) { FRT_LAUNCH(k_exp_f32, n, in, out); }

void add_broadcast_rows_f32(const float* x, const float* table, float* out, int64_t rows, int64_t row_len, int64_t dim) {
  if (target::kSumVectors && vectorizable<float>(row_len * dim, x, table, out)) {
    FRT_LAUNCH(k_add_broadcast_rows_vec<float>, rows * row_len * dim / 4, x, table, out, row_len * dim);
    return;
  }
  FRT_LAUNCH(k_add_broadcast_rows<float>, rows * row_len * dim, x, table, out, row_len * dim);
}

void add_broadcast_rows_bf16_f32(const uint16_t* x, const float* table, float* out, int64_t rows, int64_t row_len, int64_t dim) {
  FRT_LAUNCH(k_add_broadcast_rows_bf16_f32, rows * row_len * dim, x, table, out, row_len * dim);
}

void add_f32_bf16(const float* a, const uint16_t* b, float* out, int64_t n) { FRT_LAUNCH(k_add_f32_bf16, n, a, b, out); }

void add_bf16_rows(const uint16_t* a, const uint16_t* b, uint16_t* out, int64_t rows, int64_t width, int64_t a_stride, int64_t b_stride,
                   int64_t out_stride) {
  FRT_LAUNCH(k_add_bf16_rows, rows * width, a, b, out, width, a_stride, b_stride, out_stride);
}

void add_f32(const float* a, const float* b, float* out, int64_t n) { FRT_LAUNCH(k_add_f32, n, a, b, out); }

void add_rows_f32(float* dst, const float* rows, int64_t count, int64_t width) { FRT_LAUNCH(k_add_rows_f32, width, dst, rows, count); }

void add_bf16_into_f32(const uint16_t* src, float* dst, int64_t n, bool accumulate) { FRT_LAUNCH(k_add_bf16_into_f32, n, src, dst, accumulate); }

void scale_f32(const float* in, float* out, float scale, int64_t n) { FRT_LAUNCH(k_scale_f32, n, in, out, scale); }

void add_scaled_f32_into_bf16(const float* src, float scale, uint16_t* dst, int64_t n) { FRT_LAUNCH(k_add_scaled_f32_into_bf16, n, src, scale, dst); }

void add_scaled_f32(const float* src, float scale, float* dst, int64_t n) { FRT_LAUNCH(k_add_scaled_f32, n, src, scale, dst); }

void add_rounded_f32_into_bf16(const float* src, uint16_t* dst, int64_t n) { FRT_LAUNCH(k_add_rounded_f32_into_bf16, n, src, dst); }

void policy_step_f32(const float* x, const float* v, const float* eps, float dt, float sigma, float* out, int64_t n) {
  FRT_LAUNCH(k_policy_step_f32, n, x, v, eps, dt, sigma, out);
}

void policy_step_affine_f32(const float* x, const float* v, const float* eps, float a, float b, float sigma, float* out, int64_t n) {
  FRT_LAUNCH(k_policy_step_affine_f32, n, x, v, eps, a, b, sigma, out);
}

void masked_mean_tokens_bf16(const uint16_t* x, const uint8_t* valid, float* out, int64_t batch, int64_t tokens, int64_t dim) {
  FRT_LAUNCH(k_masked_mean_tokens, batch * dim, x, valid, out, tokens, dim);
}

void policy_step_sigma_f32(const float* x, const float* v, const float* eps, float dt, const float* sigma, float* out, int64_t n) {
  FRT_LAUNCH(k_policy_step_sigma_f32, n, x, v, eps, dt, sigma, out);
}

void cast_ranges_f32_to_bf16(const float* src, uint16_t* dst, const int64_t* begin, const int64_t* end, int64_t tasks) {
  if (tasks <= 0) return;
  const ::flashrt_train::profile::Scope scope("op:", "cast_ranges_f32_bf16", tasks);
  k_cast_ranges_f32_bf16<<<static_cast<unsigned>(tasks * kCastChunks), 256, 0, static_cast<cudaStream_t>(::flashrt_train::compute_stream())>>>(
      src, dst, begin, end, tasks);
  check_launch("cast_ranges_f32_to_bf16");
}

void gated_residual_bf16(const uint16_t* x, const uint16_t* y, const uint16_t* gate, uint16_t* out, int64_t batch,
                         int64_t len, int64_t dim) {
  FRT_LAUNCH(k_gated_residual, batch * len * dim, x, y, gate, out, len, dim);
}

void add_rows_bias_bf16(const uint16_t* a, const uint16_t* b, const uint16_t* bias, uint16_t* out, int64_t rows, int64_t dim) {
  if (target::kSumVectors && vectorizable<uint16_t>(dim, a, b, bias, out)) {
    FRT_LAUNCH(k_add_rows_bias_vec, rows * dim / 8, a, b, bias, out, dim);
    return;
  }
  FRT_LAUNCH(k_add_rows_bias, rows * dim, a, b, bias, out, dim);
}

void bias_gelu_tanh_bf16(uint16_t* x, const uint16_t* bias, uint16_t* act, int64_t rows, int64_t dim) {
  if (vectorizable<uint16_t>(dim, x, bias, act)) {
    FRT_LAUNCH(k_bias_gelu_tanh_vec, rows * dim / 8, x, bias, act, dim);
    return;
  }
  FRT_LAUNCH(k_bias_gelu_tanh, rows * dim, x, bias, act, dim);
}

void add_bias_rows_to_bf16(const uint16_t* src, const uint16_t* bias, uint16_t* dst, int64_t batch, int64_t count, int64_t width, int64_t src_stride,
                           int64_t dst_stride) {
  if (vectorizable<uint16_t>(width, src, bias, dst) && src_stride % 8 == 0 && dst_stride % 8 == 0) {
    FRT_LAUNCH(k_add_bias_rows_to_vec, batch * count * width / 8, src, bias, dst, count, width, src_stride, dst_stride);
    return;
  }
  FRT_LAUNCH(k_add_bias_rows_to, batch * count * width, src, bias, dst, count, width, src_stride, dst_stride);
}

void add_table_bias_bf16(const uint16_t* x, const uint16_t* table, const uint16_t* bias, uint16_t* out, int64_t rows, int64_t row_len, int64_t dim) {
  FRT_LAUNCH(k_add_table_bias, rows * row_len * dim, x, table, bias, out, dim, row_len * dim);
}

void gated_residual_fma_bf16(const uint16_t* x, const uint16_t* y, const uint16_t* gate, uint16_t* out, int64_t batch, int64_t len, int64_t dim) {
  FRT_LAUNCH(k_gated_residual_fma, batch * len * dim, x, y, gate, out, len, dim);
}
}  // namespace flashrt_train::kernels
