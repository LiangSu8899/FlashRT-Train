// The arithmetic of an on-policy update that is not the model's: an observation's pixels as the model's input, rows
// picked out of a store, a flow-SDE transition's log-probability and the gradient of a clipped surrogate through it,
// a value head's activation and its clipped Huber loss.
//
// Every operation here is rounded on its own in fp32 and written in the order a host's tensor framework evaluates the
// same expression operation by operation (no contraction: the intrinsics below are never fused), so a host that forms
// the loss in such a framework gets these bits, and so does a host evaluation of the stated arithmetic. Zeros keep
// the sign that order gives them.
#include "kernels/kernels.h"

#include <cuda_bf16.h>
#include <cuda_runtime_api.h>

#include <cstdint>
#include <stdexcept>
#include <string>

#include "core/cuda_buffer.h"

namespace flashrt_train {
namespace kernels {
namespace {

constexpr int kThreads = 256;

void check_launch(const char* name) {
  const cudaError err = cudaGetLastError();
  if (err != cudaSuccess) throw std::runtime_error(std::string(name) + " launch failed: " + cudaGetErrorName(err));
}

dim3 grid_for(int64_t count) {
  const int64_t blocks = (count + kThreads - 1) / kThreads;
  if (blocks <= 65535) return dim3(static_cast<unsigned>(blocks));
  return dim3(65535u, static_cast<unsigned>((blocks + 65534) / 65535));
}

cudaStream_t stream() { return static_cast<cudaStream_t>(compute_stream()); }

__device__ __forceinline__ int64_t index_of() {
  return (static_cast<int64_t>(blockIdx.y) * gridDim.x + blockIdx.x) * kThreads + threadIdx.x;
}

__device__ __forceinline__ float mul(float a, float b) { return __fmul_rn(a, b); }
__device__ __forceinline__ float add(float a, float b) { return __fadd_rn(a, b); }
__device__ __forceinline__ float sub(float a, float b) { return __fsub_rn(a, b); }
__device__ __forceinline__ float quo(float a, float b) { return __fdiv_rn(a, b); }

// ---- pixels ----

__global__ void images_u8_to_bf16_kernel(const uint8_t* src, uint16_t* dst, int64_t plane, int64_t count) {
  const int64_t i = index_of();  // over [batch, 3, plane] of the output
  if (i >= count) return;
  const int64_t pixel = i % plane, channel = (i / plane) % 3, sample = i / (3 * plane);
  const float u = static_cast<float>(src[(sample * plane + pixel) * 3 + channel]);
  dst[i] = __bfloat16_as_ushort(__float2bfloat16_rn(sub(mul(mul(u, 1.0f / 255.0f), 2.0f), 1.0f)));  // the reciprocal is a constant
}

// ---- rows of a store ----

template <typename Word>
__global__ void gather_rows_kernel(Word* dst, const Word* src, const int64_t* rows, int64_t width, int64_t count) {
  const int64_t i = index_of();
  if (i >= count) return;
  const int64_t row = i / width;
  dst[i] = src[rows[row] * width + (i - row * width)];
}

// dst[r] = (rows[r] < split ? first[rows[r]] : second[rows[r] - split]), rows of `width` words.
template <typename Word>
__global__ void gather_rows_split_kernel(Word* dst, const Word* first, const Word* second, int64_t split, const int64_t* rows, int64_t width,
                                         int64_t count) {
  const int64_t i = index_of();
  if (i >= count) return;
  const int64_t row = i / width;
  const int64_t r = rows[row];
  const Word* src = r < split ? first + r * width : second + (r - split) * width;
  dst[i] = src[i - row * width];
}

template <typename Word>
__global__ void repeat_rows_kernel(Word* dst, const Word* src, int64_t repeat, int64_t width, int64_t count) {
  const int64_t i = index_of();
  if (i >= count) return;
  const int64_t row = i / width;
  dst[i] = src[(row / repeat) * width + (i - row * width)];
}

template <typename Word>
__global__ void gather_row_spans_kernel(Word* dst, int64_t dst_pitch, const Word* src, int64_t src_pitch, const int64_t* rows, int64_t width,
                                        int64_t count) {
  const int64_t i = index_of();
  if (i >= count) return;
  const int64_t row = i / width, at = i - row * width;
  dst[row * dst_pitch + at] = src[rows[row] * src_pitch + at];
}

template <typename Word>
__global__ void copy_tokens_where_kernel(Word* dst, int64_t dst_len, const Word* src, int64_t src_len, const uint8_t* valid, int64_t tokens, int64_t width,
                                         int64_t count) {
  const int64_t i = index_of();
  if (i >= count) return;
  const int64_t row = i / width, at = i - row * width, b = row / tokens, t = row - b * tokens;
  dst[(b * dst_len + t) * width + at] = valid[row] ? src[(b * src_len + t) * width + at] : Word{};
}

template <typename Word>
__global__ void scatter_rows_kernel(Word* dst, const Word* src, const int64_t* rows, int64_t width, int64_t count) {
  const int64_t i = index_of();
  if (i >= count) return;
  const int64_t row = i / width;
  dst[rows[row] * width + (i - row * width)] = src[i];
}

struct Word16 {
  uint64_t lo, hi;
};

// ---- a flow-SDE transition's log-probability ----
// coef[row] = (a, b, s, base): the transition is x' ~ N(a x + b v, s^2) and base = (-log s) - log(2 pi) / 2.

__device__ __forceinline__ float transition_z(float v, float x, float x_next, const float* c) {
  const float mean = add(mul(c[0], x), mul(c[1], v));
  return quo(sub(x_next, mean), c[2]);
}

__global__ void flow_log_prob_elements_kernel(const float* v, const float* x, const float* x_next, const float* coef, const int64_t* rows, float* out,
                                              int64_t all_dims, int64_t stride, int64_t horizon, int64_t dims, int64_t count) {
  const int64_t i = index_of();  // over [n, horizon, dims] of the output
  if (i >= count) return;
  const int64_t d = i % dims, h = (i / dims) % horizon, row = i / (horizon * dims);
  const int64_t stored = rows ? rows[row] : row, at = h * all_dims + d;
  const float* c = coef + 4 * stored;
  const float z = transition_z(v[row * stride + at], x[row * stride + at], x_next[stored * stride + at], c);
  out[i] = sub(c[3], mul(mul(0.5f, z), z));
}

// A row's elements added pair by pair: neighbours, then the sums' neighbours, an odd one carried to the next round.
__global__ void pairwise_row_sums_kernel(float* elements, float* out, int64_t width, int64_t rows) {
  const int64_t row = index_of();
  if (row >= rows) return;
  float* e = elements + row * width;
  int64_t n = width;
  while (n > 1) {
    const int64_t pairs = n / 2;
    for (int64_t k = 0; k < pairs; ++k) e[k] = add(e[2 * k], e[2 * k + 1]);
    if (n & 1) e[pairs] = e[n - 1];
    n = pairs + (n & 1);
  }
  out[row] = e[0];
}

// The clipped surrogate of one decision and its gradient at the decision's log-probability.
//   ratio = exp(logp - old); loss = max(-adv ratio, -adv clamp(ratio, lo, hi)) weight; the sum of the losses times
//   `scale` is what the host differentiates, so the gradient of one loss at its value is scale weight.
// stats[row] = (loss, 1 where the clipped branch is the larger, old - logp).
__global__ void ppo_surrogate_kernel(const float* logp, const float* old, const float* advantage, const float* weight, const int64_t* rows, float lo,
                                     float hi, float scale, float* g_logp, float* stats, int64_t count) {
  const int64_t row = index_of();
  if (row >= count) return;
  const int64_t stored = rows ? rows[row] : row;
  const float before = old[stored], w = weight[stored], minus_adv = -advantage[stored];
  const float ratio = expf(sub(logp[row], before));
  const float held = fminf(fmaxf(ratio, lo), hi);
  const float unclipped = mul(minus_adv, ratio), clipped = mul(minus_adv, held);
  const float loss = fmaxf(unclipped, clipped);
  stats[3 * row] = mul(loss, w);
  stats[3 * row + 1] = unclipped < clipped ? 1.0f : 0.0f;
  stats[3 * row + 2] = sub(before, logp[row]);
  const float g = mul(scale, w);                 // at the decision's loss
  const float half = mul(g, 0.5f);               // a tie gives each branch half
  const float g_unclipped = unclipped == clipped ? half : (unclipped < clipped ? 0.0f : g);
  const float g_clipped = unclipped == clipped ? half : (unclipped > clipped ? 0.0f : g);
  const float through_clamp = (ratio >= lo && ratio <= hi) ? mul(g_clipped, minus_adv) : 0.0f;
  const float g_ratio = add(mul(g_unclipped, minus_adv), through_clamp);
  g_logp[row] = mul(g_ratio, ratio);
}

// d (sum of losses) / d v from d / d log-probability: the chain back through the elements' sum, the Gaussian's
// exponent and the transition's mean. Elements outside the scored part get the zero that chain leaves there.
__global__ void flow_log_prob_backward_kernel(const float* v, const float* x, const float* x_next, const float* coef, const int64_t* rows,
                                              const float* g_logp, float* cotangent, int64_t all_dims, int64_t stride, int64_t horizon, int64_t dims,
                                              int64_t count) {
  const int64_t i = index_of();  // over [n, stride]
  if (i >= count) return;
  const int64_t row = i / stride, at = i - row * stride, h = at / all_dims, d = at - h * all_dims;
  const int64_t stored = rows ? rows[row] : row;
  const float* c = coef + 4 * stored;
  const float z = transition_z(v[i], x[i], x_next[stored * stride + at], c);
  const float g_element = (h < horizon && d < dims) ? add(g_logp[row], 0.0f) : 0.0f;  // the sum's slices each add a zero
  const float g_square = -g_element;                                    // of (z / 2) z, subtracted
  const float g_z = add(mul(g_square, mul(0.5f, z)), mul(mul(g_square, z), 0.5f));
  const float g_mean = -quo(g_z, c[2]);
  cotangent[i] = mul(g_mean, c[1]);
}

// ---- a value head ----

__global__ void relu_kernel(const float* x, float* y, int64_t count) {
  const int64_t i = index_of();
  if (i < count) y[i] = fmaxf(x[i], 0.0f);
}

__global__ void relu_backward_kernel(const float* y, const float* dy, float* dx, int64_t count) {
  const int64_t i = index_of();
  if (i < count) dx[i] = y[i] > 0.0f ? dy[i] : 0.0f;
}

// huber(e) = e^2 / 2 inside |e| < delta, delta (|e| - delta / 2) outside; its backward is d/de times `g`, the terms
// added in the order a framework's autograd adds them.
__device__ __forceinline__ float huber(float e, float delta, float half_delta) {
  return fabsf(e) < delta ? mul(mul(0.5f, e), e) : mul(delta, sub(fabsf(e), half_delta));
}
__device__ __forceinline__ float huber_backward(float g, float e, float delta) {
  const bool inside = fabsf(e) < delta;
  const float g_square = inside ? g : 0.0f, g_linear = inside ? 0.0f : g;
  const float sign = e > 0.0f ? 1.0f : (e < 0.0f ? -1.0f : 0.0f);
  return add(add(mul(g_square, mul(0.5f, e)), mul(mul(g_square, e), 0.5f)), mul(mul(g_linear, delta), sign));
}

// The value loss of one decision: the Huber loss of the new value or of the new value held within `clip` of the
// rollout's, whichever is larger, times the decision's weight; stats[row] = that; g_value = scale times its derivative.
__global__ void clipped_huber_kernel(const float* value, const float* old, const float* returns, const float* weight, const int64_t* rows, float clip,
                                     float delta, float half_delta, float scale, float* g_value, float* stats, int64_t count) {
  const int64_t row = index_of();
  if (row >= count) return;
  const int64_t stored = rows ? rows[row] : row;
  const float now = value[row], before = old[stored], target = returns[stored], w = weight[stored];
  const float moved = sub(now, before);
  const float held = add(before, fminf(fmaxf(moved, -clip), clip));
  const float e_free = sub(target, now), e_held = sub(target, held);
  const float free_loss = huber(e_free, delta, half_delta), held_loss = huber(e_held, delta, half_delta);
  stats[row] = mul(fmaxf(free_loss, held_loss), w);
  const float g = mul(scale, w), half = mul(g, 0.5f);
  const float g_free = free_loss == held_loss ? half : (free_loss < held_loss ? 0.0f : g);
  const float g_held = free_loss == held_loss ? half : (free_loss > held_loss ? 0.0f : g);
  const float from_free = -huber_backward(g_free, e_free, delta);
  const float to_held = -huber_backward(g_held, e_held, delta);
  const float from_held = (moved >= -clip && moved <= clip) ? to_held : 0.0f;
  g_value[row] = add(from_free, from_held);
}

}  // namespace

void images_u8_to_bf16(const uint8_t* src, uint16_t* dst, int64_t batch, int64_t height, int64_t width) {
  const int64_t plane = height * width, count = batch * 3 * plane;
  if (count == 0) return;
  images_u8_to_bf16_kernel<<<grid_for(count), kThreads, 0, stream()>>>(src, dst, plane, count);
  check_launch("images_u8_to_bf16");
}

namespace {
bool aligned(const void* p, int64_t width, size_t unit) { return width % static_cast<int64_t>(unit) == 0 && reinterpret_cast<uintptr_t>(p) % unit == 0; }
}  // namespace

void gather_rows(void* dst, const void* src, const int64_t* rows, int64_t n, int64_t width) {
  if (n == 0 || width == 0) return;
  if (aligned(dst, width, 16) && aligned(src, width, 16)) {
    gather_rows_kernel<Word16><<<grid_for(n * (width / 16)), kThreads, 0, stream()>>>(static_cast<Word16*>(dst), static_cast<const Word16*>(src), rows,
                                                                                    width / 16, n * (width / 16));
  } else if (aligned(dst, width, 4) && aligned(src, width, 4)) {
    gather_rows_kernel<uint32_t><<<grid_for(n * (width / 4)), kThreads, 0, stream()>>>(static_cast<uint32_t*>(dst), static_cast<const uint32_t*>(src),
                                                                                      rows, width / 4, n * (width / 4));
  } else {
    gather_rows_kernel<uint8_t><<<grid_for(n * width), kThreads, 0, stream()>>>(static_cast<uint8_t*>(dst), static_cast<const uint8_t*>(src), rows, width,
                                                                               n * width);
  }
  check_launch("gather_rows");
}

void gather_rows_split(void* dst, const void* first, const void* second, int64_t split, const int64_t* rows, int64_t n, int64_t width) {
  if (n == 0 || width == 0) return;
  if (aligned(dst, width, 16) && aligned(first, width, 16) && aligned(second, width, 16)) {
    gather_rows_split_kernel<Word16><<<grid_for(n * (width / 16)), kThreads, 0, stream()>>>(
        static_cast<Word16*>(dst), static_cast<const Word16*>(first), static_cast<const Word16*>(second), split, rows, width / 16, n * (width / 16));
  } else if (aligned(dst, width, 4) && aligned(first, width, 4) && aligned(second, width, 4)) {
    gather_rows_split_kernel<uint32_t><<<grid_for(n * (width / 4)), kThreads, 0, stream()>>>(
        static_cast<uint32_t*>(dst), static_cast<const uint32_t*>(first), static_cast<const uint32_t*>(second), split, rows, width / 4, n * (width / 4));
  } else {
    gather_rows_split_kernel<uint8_t><<<grid_for(n * width), kThreads, 0, stream()>>>(
        static_cast<uint8_t*>(dst), static_cast<const uint8_t*>(first), static_cast<const uint8_t*>(second), split, rows, width, n * width);
  }
  check_launch("gather_rows_split");
}

void repeat_rows(void* dst, const void* src, int64_t n, int64_t repeat, int64_t width) {
  if (n == 0 || repeat == 0 || width == 0) return;
  const int64_t rows = n * repeat;
  if (aligned(dst, width, 16) && aligned(src, width, 16)) {
    repeat_rows_kernel<Word16><<<grid_for(rows * (width / 16)), kThreads, 0, stream()>>>(static_cast<Word16*>(dst), static_cast<const Word16*>(src), repeat,
                                                                                       width / 16, rows * (width / 16));
  } else if (aligned(dst, width, 4) && aligned(src, width, 4)) {
    repeat_rows_kernel<uint32_t><<<grid_for(rows * (width / 4)), kThreads, 0, stream()>>>(static_cast<uint32_t*>(dst), static_cast<const uint32_t*>(src),
                                                                                         repeat, width / 4, rows * (width / 4));
  } else {
    repeat_rows_kernel<uint8_t><<<grid_for(rows * width), kThreads, 0, stream()>>>(static_cast<uint8_t*>(dst), static_cast<const uint8_t*>(src), repeat, width,
                                                                                  rows * width);
  }
  check_launch("repeat_rows");
}

void gather_row_spans(void* dst, int64_t dst_pitch, const void* src, int64_t src_pitch, const int64_t* rows, int64_t n, int64_t width) {
  if (n == 0 || width == 0) return;
  for (const int64_t word : {int64_t{16}, int64_t{4}, int64_t{1}}) {
    if (!aligned(dst, width, word) || !aligned(src, width, word) || dst_pitch % word || src_pitch % word) continue;
    const int64_t count = n * (width / word);
    if (word == 16) {
      gather_row_spans_kernel<Word16><<<grid_for(count), kThreads, 0, stream()>>>(static_cast<Word16*>(dst), dst_pitch / word,
                                                                                 static_cast<const Word16*>(src), src_pitch / word, rows, width / word, count);
    } else if (word == 4) {
      gather_row_spans_kernel<uint32_t><<<grid_for(count), kThreads, 0, stream()>>>(static_cast<uint32_t*>(dst), dst_pitch / word,
                                                                                   static_cast<const uint32_t*>(src), src_pitch / word, rows, width / word, count);
    } else {
      gather_row_spans_kernel<uint8_t><<<grid_for(count), kThreads, 0, stream()>>>(static_cast<uint8_t*>(dst), dst_pitch, static_cast<const uint8_t*>(src),
                                                                                  src_pitch, rows, width, count);
    }
    break;
  }
  check_launch("gather_row_spans");
}

void copy_tokens_where(void* dst, int64_t dst_len, const void* src, int64_t src_len, const uint8_t* valid, int64_t count, int64_t width, int64_t batch) {
  if (batch == 0 || count == 0 || width == 0) return;
  if (aligned(dst, width, 16) && aligned(src, width, 16)) {
    copy_tokens_where_kernel<Word16><<<grid_for(batch * count * (width / 16)), kThreads, 0, stream()>>>(
        static_cast<Word16*>(dst), dst_len, static_cast<const Word16*>(src), src_len, valid, count, width / 16, batch * count * (width / 16));
  } else {
    copy_tokens_where_kernel<uint8_t><<<grid_for(batch * count * width), kThreads, 0, stream()>>>(static_cast<uint8_t*>(dst), dst_len,
                                                                                               static_cast<const uint8_t*>(src), src_len, valid, count, width,
                                                                                               batch * count * width);
  }
  check_launch("copy_tokens_where");
}

void scatter_rows(void* dst, const void* src, const int64_t* rows, int64_t n, int64_t width) {
  if (n == 0 || width == 0) return;
  if (aligned(dst, width, 16) && aligned(src, width, 16)) {
    scatter_rows_kernel<Word16><<<grid_for(n * (width / 16)), kThreads, 0, stream()>>>(static_cast<Word16*>(dst), static_cast<const Word16*>(src), rows,
                                                                                     width / 16, n * (width / 16));
  } else if (aligned(dst, width, 4) && aligned(src, width, 4)) {
    scatter_rows_kernel<uint32_t><<<grid_for(n * (width / 4)), kThreads, 0, stream()>>>(static_cast<uint32_t*>(dst), static_cast<const uint32_t*>(src),
                                                                                       rows, width / 4, n * (width / 4));
  } else {
    scatter_rows_kernel<uint8_t><<<grid_for(n * width), kThreads, 0, stream()>>>(static_cast<uint8_t*>(dst), static_cast<const uint8_t*>(src), rows, width,
                                                                                n * width);
  }
  check_launch("scatter_rows");
}

void flow_log_prob_elements_f32(const float* v, const float* x, const float* x_next, const float* coef, const int64_t* rows, float* out, int64_t n,
                                int64_t all_horizon, int64_t all_dims, int64_t horizon, int64_t dims) {
  const int64_t count = n * horizon * dims;
  if (count == 0) return;
  flow_log_prob_elements_kernel<<<grid_for(count), kThreads, 0, stream()>>>(v, x, x_next, coef, rows, out, all_dims, all_horizon * all_dims, horizon, dims,
                                                                           count);
  check_launch("flow_log_prob_elements_f32");
}

void pairwise_row_sums_f32(float* elements, float* out, int64_t rows, int64_t width) {
  if (rows == 0) return;
  pairwise_row_sums_kernel<<<grid_for(rows), kThreads, 0, stream()>>>(elements, out, width, rows);
  check_launch("pairwise_row_sums_f32");
}

void ppo_surrogate_f32(const float* logp, const float* old, const float* advantage, const float* weight, const int64_t* rows, float lo, float hi,
                       float scale, float* g_logp, float* stats, int64_t n) {
  if (n == 0) return;
  ppo_surrogate_kernel<<<grid_for(n), kThreads, 0, stream()>>>(logp, old, advantage, weight, rows, lo, hi, scale, g_logp, stats, n);
  check_launch("ppo_surrogate_f32");
}

void flow_log_prob_backward_f32(const float* v, const float* x, const float* x_next, const float* coef, const int64_t* rows, const float* g_logp,
                                float* cotangent, int64_t n, int64_t all_horizon, int64_t all_dims, int64_t horizon, int64_t dims) {
  const int64_t stride = all_horizon * all_dims, count = n * stride;
  if (count == 0) return;
  flow_log_prob_backward_kernel<<<grid_for(count), kThreads, 0, stream()>>>(v, x, x_next, coef, rows, g_logp, cotangent, all_dims, stride, horizon, dims,
                                                                           count);
  check_launch("flow_log_prob_backward_f32");
}

void relu_f32(const float* x, float* y, int64_t n) {
  if (n == 0) return;
  relu_kernel<<<grid_for(n), kThreads, 0, stream()>>>(x, y, n);
  check_launch("relu_f32");
}

void relu_backward_f32(const float* y, const float* dy, float* dx, int64_t n) {
  if (n == 0) return;
  relu_backward_kernel<<<grid_for(n), kThreads, 0, stream()>>>(y, dy, dx, n);
  check_launch("relu_backward_f32");
}

void clipped_huber_f32(const float* value, const float* old, const float* returns, const float* weight, const int64_t* rows, float clip, float delta,
                       float half_delta, float scale, float* g_value, float* stats, int64_t n) {
  if (n == 0) return;
  clipped_huber_kernel<<<grid_for(n), kThreads, 0, stream()>>>(value, old, returns, weight, rows, clip, delta, half_delta, scale, g_value, stats, n);
  check_launch("clipped_huber_f32");
}

}  // namespace kernels
}  // namespace flashrt_train
