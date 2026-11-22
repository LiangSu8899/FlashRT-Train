// Row-wise fp32 operations of a tower that computes in fp32 (an image tower whose host keeps it out of autocast):
// the norm from a row's statistics, the two GELUs, the rotary embedding of a projection's q and k on the way to
// head-major rows, a row softmax and the way back. Every output element comes from its own row (or image) alone and
// every sum has a fixed order.
#include "kernels/kernels.h"

#include <cuda_runtime_api.h>

#include <cmath>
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

__device__ __forceinline__ int64_t index_of() {
  return (static_cast<int64_t>(blockIdx.y) * gridDim.x + blockIdx.x) * kThreads + threadIdx.x;
}

cudaStream_t stream() { return static_cast<cudaStream_t>(compute_stream()); }

__global__ void layer_norm_kernel(const float* x, const float* mean, const float* inv, const float* weight, const float* bias, float* out, int dim,
                                  int64_t count) {
  const int64_t i = index_of();
  if (i >= count) return;
  const int64_t row = i / dim;
  const int c = static_cast<int>(i - row * dim);
  out[i] = __fadd_rn(__fmul_rn(__fmul_rn(__fsub_rn(x[i], mean[row]), inv[row]), weight[c]), bias[c]);
}

__global__ void gelu_tanh_kernel(const float* in, float* out, int64_t count) {
  const int64_t i = index_of();
  if (i >= count) return;
  const float x = in[i];
  const float inner = 0.7978845608028654f * (x + 0.044715f * (x * x * x));
  out[i] = 0.5f * x * (1.0f + tanhf(inner));
}

__global__ void gelu_erf_kernel(const float* in, float* out, int64_t count) {
  const int64_t i = index_of();
  if (i >= count) return;
  const float x = in[i];
  out[i] = 0.5f * x * (1.0f + erff(x * 0.7071067811865476f));
}

// One thread per (image, token, head, element): q and k rotated, v copied, all three to [image, head, token, element].
__global__ void rotary_heads_kernel(const float* qkv, const float* cos_table, const float* sin_table, float* q, float* k, float* v, int tokens,
                                    int heads, int head_dim, int64_t count) {
  const int64_t i = index_of();
  if (i >= count) return;
  const int width = heads * head_dim;
  const int64_t row = i / width;  // image * tokens + token
  const int at = static_cast<int>(i - row * width);
  const int head = at / head_dim, e = at - head * head_dim, half = head_dim / 2;
  const int64_t image = row / tokens;
  const int token = static_cast<int>(row - image * tokens);
  const float* src = qkv + row * 3 * width;
  const float c = cos_table[static_cast<int64_t>(token) * head_dim + e], s = sin_table[static_cast<int64_t>(token) * head_dim + e];
  const int64_t dst = ((image * heads + head) * tokens + token) * head_dim + e;
  // x cos + rotate_half(x) sin, rotate_half(x) = (-x[half:], x[:half]); the two products rounded before the sum
  const int other = e < half ? at + half : at - half;
  const float sign = e < half ? -1.0f : 1.0f;
  q[dst] = __fadd_rn(__fmul_rn(src[at], c), __fmul_rn(sign * src[other], s));
  k[dst] = __fadd_rn(__fmul_rn(src[width + at], c), __fmul_rn(sign * src[width + other], s));
  v[dst] = src[2 * width + at];
}

__global__ void heads_to_rows_kernel(const float* in, float* out, int tokens, int heads, int head_dim, int64_t count) {
  const int64_t i = index_of();
  if (i >= count) return;
  const int width = heads * head_dim;
  const int64_t row = i / width;
  const int at = static_cast<int>(i - row * width);
  const int head = at / head_dim, e = at - head * head_dim;
  const int64_t image = row / tokens;
  const int token = static_cast<int>(row - image * tokens);
  out[i] = in[((image * heads + head) * tokens + token) * head_dim + e];
}

// One block per row: every thread takes the elements t, t + 256, ... in order, the block joins the threads' maxima
// and sums by a fixed tree.
__global__ void softmax_rows_kernel(float* x, float scale, int len, int64_t rows) {
  const int64_t row = static_cast<int64_t>(blockIdx.y) * gridDim.x + blockIdx.x;
  if (row >= rows) return;
  __shared__ float part[kThreads];
  float* r = x + row * len;
  const int t = threadIdx.x;
  float m = -INFINITY;
  for (int i = t; i < len; i += kThreads) m = fmaxf(m, __fmul_rn(r[i], scale));
  part[t] = m;
  __syncthreads();
  for (int step = kThreads / 2; step > 0; step >>= 1) {
    if (t < step) part[t] = fmaxf(part[t], part[t + step]);
    __syncthreads();
  }
  m = part[0];
  __syncthreads();
  float sum = 0.0f;
  for (int i = t; i < len; i += kThreads) {
    const float e = expf(__fsub_rn(__fmul_rn(r[i], scale), m));
    r[i] = e;
    sum = __fadd_rn(sum, e);
  }
  part[t] = sum;
  __syncthreads();
  for (int step = kThreads / 2; step > 0; step >>= 1) {
    if (t < step) part[t] = __fadd_rn(part[t], part[t + step]);
    __syncthreads();
  }
  const float total = part[0];
  for (int i = t; i < len; i += kThreads) r[i] = __fdiv_rn(r[i], total);
}

}  // namespace

void layer_norm_from_stats_f32(const float* x, const float* mean, const float* inv, const float* weight, const float* bias, float* out, int64_t rows,
                               int64_t dim) {
  const int64_t count = rows * dim;
  if (count == 0) return;
  layer_norm_kernel<<<grid_for(count), kThreads, 0, stream()>>>(x, mean, inv, weight, bias, out, static_cast<int>(dim), count);
  check_launch("layer_norm_from_stats_f32");
}

void gelu_tanh_f32(const float* in, float* out, int64_t n) {
  if (n == 0) return;
  gelu_tanh_kernel<<<grid_for(n), kThreads, 0, stream()>>>(in, out, n);
  check_launch("gelu_tanh_f32");
}

void gelu_erf_f32(const float* in, float* out, int64_t n) {
  if (n == 0) return;
  gelu_erf_kernel<<<grid_for(n), kThreads, 0, stream()>>>(in, out, n);
  check_launch("gelu_erf_f32");
}

void rotary_heads_f32(const float* qkv, const float* cos_table, const float* sin_table, float* q, float* k, float* v, int64_t images, int64_t tokens,
                      int64_t heads, int64_t head_dim) {
  if (head_dim % 2 != 0) throw std::runtime_error("rotary_heads_f32: an odd head dimension");
  const int64_t count = images * tokens * heads * head_dim;
  if (count == 0) return;
  rotary_heads_kernel<<<grid_for(count), kThreads, 0, stream()>>>(qkv, cos_table, sin_table, q, k, v, static_cast<int>(tokens), static_cast<int>(heads),
                                                                 static_cast<int>(head_dim), count);
  check_launch("rotary_heads_f32");
}

void heads_to_rows_f32(const float* in, float* out, int64_t images, int64_t tokens, int64_t heads, int64_t head_dim) {
  const int64_t count = images * tokens * heads * head_dim;
  if (count == 0) return;
  heads_to_rows_kernel<<<grid_for(count), kThreads, 0, stream()>>>(in, out, static_cast<int>(tokens), static_cast<int>(heads), static_cast<int>(head_dim),
                                                                  count);
  check_launch("heads_to_rows_f32");
}

void softmax_rows_f32(float* x, float scale, int64_t rows, int64_t len) {
  if (rows == 0 || len == 0) return;
  const dim3 grid = rows <= 65535 ? dim3(static_cast<unsigned>(rows)) : dim3(65535u, static_cast<unsigned>((rows + 65534) / 65535));
  softmax_rows_kernel<<<grid, kThreads, 0, stream()>>>(x, scale, static_cast<int>(len), rows);
  check_launch("softmax_rows_f32");
}

}  // namespace kernels
}  // namespace flashrt_train
