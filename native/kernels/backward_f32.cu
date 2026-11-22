// Pieces of a decoder's backward in fp32: casts with pitches, head-major layouts, a causal row softmax and its
// backward, and the backward of the row kernels of an attention layer (the gate, the partial rotary embedding).
// Elementwise or by row, with sums in a fixed order.
#include "kernels/kernels.h"

#include <cuda_bf16.h>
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

dim3 rows_grid(int64_t rows) { return rows <= 65535 ? dim3(static_cast<unsigned>(rows)) : dim3(65535u, static_cast<unsigned>((rows + 65534) / 65535)); }

__device__ __forceinline__ int64_t index_of() {
  return (static_cast<int64_t>(blockIdx.y) * gridDim.x + blockIdx.x) * kThreads + threadIdx.x;
}

__device__ __forceinline__ float load_bf16(uint16_t v) { return __bfloat162float(__ushort_as_bfloat16(v)); }
__device__ __forceinline__ uint16_t store_bf16(float f) { return __bfloat16_as_ushort(__float2bfloat16_rn(f)); }

cudaStream_t stream() { return static_cast<cudaStream_t>(compute_stream()); }

__global__ void cast_rows_kernel(const uint16_t* in, int64_t in_pitch, float* out, int64_t out_pitch, int64_t width, int64_t count) {
  const int64_t i = index_of();
  if (i >= count) return;
  const int64_t row = i / width, col = i - row * width;
  out[row * out_pitch + col] = load_bf16(in[row * in_pitch + col]);
}

// One thread per element: rows [rows, heads * head_dim] to out[(head * tokens + first + row) * head_dim + e].
__global__ void rows_to_heads_kernel(const uint16_t* in, uint16_t* out, int64_t tokens, int64_t first, int heads, int head_dim, int64_t count) {
  const int64_t i = index_of();
  if (i >= count) return;
  const int width = heads * head_dim;
  const int64_t row = i / width;
  const int at = static_cast<int>(i - row * width);
  const int head = at / head_dim, e = at - head * head_dim;
  out[(head * tokens + first + row) * head_dim + e] = in[i];
}

__global__ void heads_to_rows_range_kernel(const float* in, float* out, int64_t tokens, int64_t first, int heads, int head_dim, int64_t count) {
  const int64_t i = index_of();
  if (i >= count) return;
  const int width = heads * head_dim;
  const int64_t row = i / width;
  const int at = static_cast<int>(i - row * width);
  const int head = at / head_dim, e = at - head * head_dim;
  out[i] = in[(head * tokens + first + row) * head_dim + e];
}

// One block per row: row i is query i % queries of the call, which sees the keys 0 .. first + i % queries of its
// `width`; the entries past them are set to zero.
__global__ void softmax_causal_kernel(float* x, float scale, int queries, int width, int first, int64_t rows) {
  const int64_t row = static_cast<int64_t>(blockIdx.y) * gridDim.x + blockIdx.x;
  if (row >= rows) return;
  __shared__ float part[kThreads];
  float* r = x + row * width;
  const int len = min(width, first + static_cast<int>(row % queries) + 1);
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
  for (int i = t; i < width; i += kThreads) {
    const float e = i < len ? expf(__fsub_rn(__fmul_rn(r[i], scale), m)) : 0.0f;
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
  for (int i = t; i < width; i += kThreads) r[i] = __fdiv_rn(r[i], total);
}

// softmax_causal_kernel, the result also rounded to bf16 into `out` on its way out (cast_f32_to_bf16's rounding): the
// same bits as the two kernels one after the other, one pass over the row fewer.
__global__ void softmax_causal_bf16_kernel(float* x, uint16_t* out, float scale, int queries, int width, int first, int64_t rows) {
  const int64_t row = static_cast<int64_t>(blockIdx.y) * gridDim.x + blockIdx.x;
  if (row >= rows) return;
  __shared__ float part[kThreads];
  float* r = x + row * width;
  uint16_t* o = out + row * width;
  const int len = min(width, first + static_cast<int>(row % queries) + 1);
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
  for (int i = t; i < width; i += kThreads) {
    const float e = i < len ? expf(__fsub_rn(__fmul_rn(r[i], scale), m)) : 0.0f;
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
  for (int i = t; i < width; i += kThreads) {
    const float v = __fdiv_rn(r[i], total);
    r[i] = v;
    o[i] = store_bf16(v);
  }
}

// softmax_backward_kernel with its result rounded to bf16 into `out` instead of written over g.
__global__ void softmax_backward_bf16_kernel(const float* p, const float* g, uint16_t* out, int len, int64_t rows) {
  const int64_t row = static_cast<int64_t>(blockIdx.y) * gridDim.x + blockIdx.x;
  if (row >= rows) return;
  __shared__ float part[kThreads];
  const float* pr = p + row * len;
  const float* gr = g + row * len;
  uint16_t* o = out + row * len;
  const int t = threadIdx.x;
  float sum = 0.0f;
  for (int i = t; i < len; i += kThreads) sum = __fadd_rn(sum, __fmul_rn(pr[i], gr[i]));
  part[t] = sum;
  __syncthreads();
  for (int step = kThreads / 2; step > 0; step >>= 1) {
    if (t < step) part[t] = __fadd_rn(part[t], part[t + step]);
    __syncthreads();
  }
  const float total = part[0];
  for (int i = t; i < len; i += kThreads) o[i] = store_bf16(pr[i] * (gr[i] - total));
}

// One block per row: g = p (g - sum(p g)).
__global__ void softmax_backward_kernel(const float* p, float* g, int len, int64_t rows) {
  const int64_t row = static_cast<int64_t>(blockIdx.y) * gridDim.x + blockIdx.x;
  if (row >= rows) return;
  __shared__ float part[kThreads];
  const float* pr = p + row * len;
  float* gr = g + row * len;
  const int t = threadIdx.x;
  float sum = 0.0f;
  for (int i = t; i < len; i += kThreads) sum = __fadd_rn(sum, __fmul_rn(pr[i], gr[i]));
  part[t] = sum;
  __syncthreads();
  for (int step = kThreads / 2; step > 0; step >>= 1) {
    if (t < step) part[t] = __fadd_rn(part[t], part[t + step]);
    __syncthreads();
  }
  const float total = part[0];
  for (int i = t; i < len; i += kThreads) gr[i] = pr[i] * (gr[i] - total);
}

__global__ void mul_sigmoid_backward_kernel(const uint16_t* a, const uint16_t* gate, int64_t gate_pitch, const uint16_t* d_out, float* d_a, float* d_gate,
                                            int64_t width, int64_t count) {
  const int64_t i = index_of();
  if (i >= count) return;
  const int64_t row = i / width, col = i - row * width;
  const float z = load_bf16(gate[row * gate_pitch + col]);
  const float s = load_bf16(store_bf16(1.0f / (1.0f + expf(-z))));  // the forward's sigmoid, rounded as it is there
  const float d = load_bf16(d_out[i]);
  d_a[i] = d * s;
  d_gate[i] = d * load_bf16(a[i]) * s * (1.0f - s);
}

// One thread per (row, head, pair) of the rotated elements: the transpose of the rotation, in place.
__global__ void rotary_backward_kernel(float* g, const float* cos_table, const float* sin_table, int heads, int head_dim, int rot, int64_t count) {
  const int64_t i = index_of();
  if (i >= count) return;
  const int half = rot / 2;
  const int64_t rh = i / half;  // row * heads + head
  const int pair = static_cast<int>(i - rh * half);
  const int64_t row = rh / heads;
  float* x = g + rh * head_dim;
  const float* c = cos_table + row * rot;
  const float* s = sin_table + row * rot;
  // forward: y_lo = x_lo c_lo - x_hi s_lo, y_hi = x_hi c_hi + x_lo s_hi
  const float lo = x[pair], hi = x[pair + half];
  x[pair] = lo * c[pair] + hi * s[pair + half];
  x[pair + half] = hi * c[pair + half] - lo * s[pair];
}

// The RMS norm out = x inv (1 + w) (inv = 1 / sqrt(mean x^2 + eps), given), backward. One block per row: the row's
// sum of x (1 + w) g in a fixed tree, then gx = inv (1 + w) g - x inv^3 sum / dim.
__global__ void rms_backward_dx_kernel(const float* x, const float* inv, const float* weight, const float* g, float* gx, int dim, int64_t rows) {
  const int64_t row = static_cast<int64_t>(blockIdx.y) * gridDim.x + blockIdx.x;
  if (row >= rows) return;
  __shared__ float part[kThreads];
  const float* xr = x + row * dim;
  const float* gr = g + row * dim;
  const int t = threadIdx.x;
  float sum = 0.0f;
  for (int i = t; i < dim; i += kThreads) sum = __fmaf_rn(xr[i] * (1.0f + weight[i]), gr[i], sum);
  part[t] = sum;
  __syncthreads();
  for (int step = kThreads / 2; step > 0; step >>= 1) {
    if (t < step) part[t] += part[t + step];
    __syncthreads();
  }
  const float r = inv[row], k = r * r * r * part[0] / static_cast<float>(dim);
  float* out = gx + row * dim;
  for (int i = t; i < dim; i += kThreads) out[i] = r * (1.0f + weight[i]) * gr[i] - xr[i] * k;
}

// The weight's gradient, sum over rows of x inv g: a block per (group of rows, columns); each thread sums its column
// over the group's rows in order, the groups' sums go to `partial` [groups][dim].
constexpr int kNormGroup = 64;
__global__ void rms_backward_dw_partial_kernel(const float* x, const float* inv, const float* g, float* partial, int dim, int64_t rows) {
  const int c = blockIdx.x * kThreads + threadIdx.x;
  const int64_t group = blockIdx.y;
  if (c >= dim) return;
  const int64_t first = group * kNormGroup, last = min(rows, first + kNormGroup);
  float sum = 0.0f;
  for (int64_t r = first; r < last; ++r) sum = __fmaf_rn(x[r * dim + c] * inv[r], g[r * dim + c], sum);
  partial[group * dim + c] = sum;
}

__global__ void rms_backward_dw_combine_kernel(const float* partial, float* dw, int dim, int64_t groups, bool accumulate) {
  const int c = blockIdx.x * kThreads + threadIdx.x;
  if (c >= dim) return;
  float sum = 0.0f;
  for (int64_t k = 0; k < groups; ++k) sum += partial[k * dim + c];
  dw[c] = accumulate ? dw[c] + sum : sum;
}

}  // namespace

void cast_rows_bf16_to_f32(const uint16_t* in, int64_t in_pitch, float* out, int64_t out_pitch, int64_t rows, int64_t width) {
  const int64_t count = rows * width;
  if (count == 0) return;
  cast_rows_kernel<<<grid_for(count), kThreads, 0, stream()>>>(in, in_pitch, out, out_pitch, width, count);
  check_launch("cast_rows_bf16_to_f32");
}

void rows_to_heads_bf16(const uint16_t* in, uint16_t* out, int64_t tokens, int64_t first, int64_t rows, int64_t heads, int64_t head_dim) {
  const int64_t count = rows * heads * head_dim;
  if (count == 0) return;
  rows_to_heads_kernel<<<grid_for(count), kThreads, 0, stream()>>>(in, out, tokens, first, static_cast<int>(heads), static_cast<int>(head_dim), count);
  check_launch("rows_to_heads_bf16");
}

void heads_to_rows_range_f32(const float* in, float* out, int64_t tokens, int64_t first, int64_t rows, int64_t heads, int64_t head_dim) {
  const int64_t count = rows * heads * head_dim;
  if (count == 0) return;
  heads_to_rows_range_kernel<<<grid_for(count), kThreads, 0, stream()>>>(in, out, tokens, first, static_cast<int>(heads), static_cast<int>(head_dim), count);
  check_launch("heads_to_rows_range_f32");
}

void softmax_rows_causal_f32(float* x, float scale, int64_t rows, int64_t queries, int64_t width, int64_t first) {
  if (rows == 0 || width == 0) return;
  softmax_causal_kernel<<<rows_grid(rows), kThreads, 0, stream()>>>(x, scale, static_cast<int>(queries), static_cast<int>(width), static_cast<int>(first), rows);
  check_launch("softmax_rows_causal_f32");
}

void softmax_rows_causal_f32_bf16(float* x, uint16_t* out, float scale, int64_t rows, int64_t queries, int64_t width, int64_t first) {
  if (rows == 0 || width == 0) return;
  softmax_causal_bf16_kernel<<<rows_grid(rows), kThreads, 0, stream()>>>(x, out, scale, static_cast<int>(queries), static_cast<int>(width), static_cast<int>(first), rows);
  check_launch("softmax_rows_causal_f32_bf16");
}

void softmax_backward_rows_f32_bf16(const float* p, const float* g, uint16_t* out, int64_t rows, int64_t len) {
  if (rows == 0 || len == 0) return;
  softmax_backward_bf16_kernel<<<rows_grid(rows), kThreads, 0, stream()>>>(p, g, out, static_cast<int>(len), rows);
  check_launch("softmax_backward_rows_f32_bf16");
}

void softmax_backward_rows_f32(const float* p, float* g, int64_t rows, int64_t len) {
  if (rows == 0 || len == 0) return;
  softmax_backward_kernel<<<rows_grid(rows), kThreads, 0, stream()>>>(p, g, static_cast<int>(len), rows);
  check_launch("softmax_backward_rows_f32");
}

void mul_sigmoid_backward_bf16(const uint16_t* a, const uint16_t* gate, int64_t gate_pitch, const uint16_t* d_out, float* d_a, float* d_gate, int64_t rows,
                               int64_t width) {
  const int64_t count = rows * width;
  if (count == 0) return;
  mul_sigmoid_backward_kernel<<<grid_for(count), kThreads, 0, stream()>>>(a, gate, gate_pitch == 0 ? width : gate_pitch, d_out, d_a, d_gate, width, count);
  check_launch("mul_sigmoid_backward_bf16");
}

void partial_rotary_backward_f32(float* g, const float* cos_table, const float* sin_table, int64_t rows, int64_t heads, int64_t head_dim, int64_t rot) {
  const int64_t count = rows * heads * (rot / 2);
  if (count == 0) return;
  rotary_backward_kernel<<<grid_for(count), kThreads, 0, stream()>>>(g, cos_table, sin_table, static_cast<int>(heads), static_cast<int>(head_dim), static_cast<int>(rot),
                                                                    count);
  check_launch("partial_rotary_backward_f32");
}

int64_t rms_norm_backward_scratch_floats(int64_t rows, int64_t dim) { return ((rows + kNormGroup - 1) / kNormGroup) * dim; }

void rms_norm_backward_f32(const float* x, const float* inv, const float* weight, const float* grad_out, float* grad_x, float* grad_weight, int64_t rows,
                           int64_t dim, bool accumulate, float* scratch) {
  if (rows == 0) return;
  rms_backward_dx_kernel<<<rows_grid(rows), kThreads, 0, stream()>>>(x, inv, weight, grad_out, grad_x, static_cast<int>(dim), rows);
  check_launch("rms_norm_backward_f32 (rows)");
  const int64_t groups = (rows + kNormGroup - 1) / kNormGroup;
  const dim3 grid(static_cast<unsigned>((dim + kThreads - 1) / kThreads), static_cast<unsigned>(groups));
  rms_backward_dw_partial_kernel<<<grid, kThreads, 0, stream()>>>(x, inv, grad_out, scratch, static_cast<int>(dim), rows);
  check_launch("rms_norm_backward_f32 (weight, partial)");
  rms_backward_dw_combine_kernel<<<static_cast<unsigned>((dim + kThreads - 1) / kThreads), kThreads, 0, stream()>>>(scratch, grad_weight, static_cast<int>(dim), groups,
                                                                                                                 accumulate);
  check_launch("rms_norm_backward_f32 (weight)");
}

}  // namespace kernels
}  // namespace flashrt_train
