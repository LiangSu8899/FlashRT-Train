// The backward of the fp32 row kernels of a tower that computes in fp32 (rows_f32.cu): the layer norm from its
// statistics, the two GELUs, the rotary split of a fused qkv projection into head-major q, k, v, the head-major
// layout, and the sums a backward takes over rows (a bias's gradient) and over images. Elementwise or by row, with
// every sum in a fixed order: the same bits on every run.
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
constexpr int kRowGroup = 64;  // rows a column sum takes in order before the groups are joined in order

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

cudaStream_t stream() { return static_cast<cudaStream_t>(compute_stream()); }

// The layer norm out = (x - mean) inv w + b, backward to its input. One block per row: with xh = (x - mean) inv (the
// forward's rounding) and gw = g w, the row's sums of gw and gw xh by a fixed tree, then
// gx = inv (gw - sum(gw) / dim - xh sum(gw xh) / dim), written or added.
__global__ void layer_backward_dx_kernel(const float* x, const float* mean, const float* inv, const float* weight, const float* g, float* gx, int dim,
                                         int64_t rows, bool add) {
  const int64_t row = static_cast<int64_t>(blockIdx.y) * gridDim.x + blockIdx.x;
  if (row >= rows) return;
  __shared__ float part_g[kThreads], part_gx[kThreads];
  const float* xr = x + row * dim;
  const float* gr = g + row * dim;
  const float m = mean[row], r = inv[row];
  const int t = threadIdx.x;
  float s1 = 0.0f, s2 = 0.0f;
  for (int i = t; i < dim; i += kThreads) {
    const float xh = __fmul_rn(__fsub_rn(xr[i], m), r);
    const float gw = __fmul_rn(gr[i], weight[i]);
    s1 = __fadd_rn(s1, gw);
    s2 = __fmaf_rn(gw, xh, s2);
  }
  part_g[t] = s1;
  part_gx[t] = s2;
  __syncthreads();
  for (int step = kThreads / 2; step > 0; step >>= 1) {
    if (t < step) {
      part_g[t] = __fadd_rn(part_g[t], part_g[t + step]);
      part_gx[t] = __fadd_rn(part_gx[t], part_gx[t + step]);
    }
    __syncthreads();
  }
  const float a = part_g[0] / static_cast<float>(dim), b = part_gx[0] / static_cast<float>(dim);
  float* out = gx + row * dim;
  for (int i = t; i < dim; i += kThreads) {
    const float xh = __fmul_rn(__fsub_rn(xr[i], m), r);
    const float v = r * (__fmul_rn(gr[i], weight[i]) - a - xh * b);
    out[i] = add ? out[i] + v : v;
  }
}

// The weight's and the bias's gradients, sums over rows of g xh and of g: a block per (group of rows, columns), each
// thread summing its column over the group's rows in order into partial [2][groups][dim].
__global__ void layer_backward_dw_partial_kernel(const float* x, const float* mean, const float* inv, const float* g, float* partial, int dim, int64_t rows,
                                                 int64_t groups) {
  const int c = blockIdx.x * kThreads + threadIdx.x;
  const int64_t group = blockIdx.y;
  if (c >= dim) return;
  const int64_t first = group * kRowGroup, last = min(rows, first + kRowGroup);
  float sw = 0.0f, sb = 0.0f;
  for (int64_t row = first; row < last; ++row) {
    const float gv = g[row * dim + c];
    sw = __fmaf_rn(gv, __fmul_rn(__fsub_rn(x[row * dim + c], mean[row]), inv[row]), sw);
    sb = __fadd_rn(sb, gv);
  }
  partial[group * dim + c] = sw;
  partial[(groups + group) * dim + c] = sb;
}

__global__ void layer_backward_dw_combine_kernel(const float* partial, float* dw, float* db, int dim, int64_t groups) {
  const int c = blockIdx.x * kThreads + threadIdx.x;
  if (c >= dim) return;
  float sw = 0.0f, sb = 0.0f;
  for (int64_t k = 0; k < groups; ++k) {
    sw = __fadd_rn(sw, partial[k * dim + c]);
    sb = __fadd_rn(sb, partial[(groups + k) * dim + c]);
  }
  dw[c] = __fadd_rn(dw[c], sw);
  db[c] = __fadd_rn(db[c], sb);
}

__global__ void column_partial_kernel(const float* x, float* partial, int64_t cols, int64_t rows) {
  const int64_t c = static_cast<int64_t>(blockIdx.x) * kThreads + threadIdx.x;
  const int64_t group = blockIdx.y;
  if (c >= cols) return;
  const int64_t first = group * kRowGroup, last = min(rows, first + kRowGroup);
  float s = 0.0f;
  for (int64_t row = first; row < last; ++row) s = __fadd_rn(s, x[row * cols + c]);
  partial[group * cols + c] = s;
}

__global__ void column_combine_kernel(const float* partial, float* out, int64_t cols, int64_t groups) {
  const int64_t c = static_cast<int64_t>(blockIdx.x) * kThreads + threadIdx.x;
  if (c >= cols) return;
  float s = 0.0f;
  for (int64_t k = 0; k < groups; ++k) s = __fadd_rn(s, partial[k * cols + c]);
  out[c] = __fadd_rn(out[c], s);
}

// d/dx of 0.5 x (1 + tanh(u)), u = sqrt(2 / pi) (x + 0.044715 x^3)
__global__ void gelu_tanh_backward_kernel(const float* in, const float* grad_out, float* grad_in, int64_t count) {
  const int64_t i = index_of();
  if (i >= count) return;
  const float x = in[i];
  const float th = tanhf(0.7978845608028654f * (x + 0.044715f * (x * x * x)));
  const float du = 0.7978845608028654f * (1.0f + 3.0f * 0.044715f * x * x);
  grad_in[i] = grad_out[i] * (0.5f * (1.0f + th) + 0.5f * x * (1.0f - th * th) * du);
}

// d/dx of 0.5 x (1 + erf(x / sqrt 2)) = Phi(x) + x phi(x)
__global__ void gelu_erf_backward_kernel(const float* in, const float* grad_out, float* grad_in, int64_t count) {
  const int64_t i = index_of();
  if (i >= count) return;
  const float x = in[i];
  const float cdf = 0.5f * (1.0f + erff(x * 0.7071067811865476f));
  const float pdf = 0.3989422804014327f * expf(-0.5f * x * x);
  grad_in[i] = grad_out[i] * (cdf + x * pdf);
}

// The transpose of rotary_heads_kernel: one thread per (row, element) of the q, k and v parts of the adjoint of the
// fused projection [rows, 3 * heads * head_dim]. The forward gives y[e] = x[e] c[e] + sign(e) x[o(e)] s[e] with
// o(e) = e +- half, sign -1 for the first half; so dx[f] = dy[f] c[f] + sign(o(f)) dy[o(f)] s[o(f)].
__global__ void rotary_heads_backward_kernel(const float* d_q, const float* d_k, const float* d_v, const float* cos_table, const float* sin_table, float* d_qkv,
                                             int tokens, int heads, int head_dim, int64_t count) {
  const int64_t i = index_of();
  if (i >= count) return;
  const int width = heads * head_dim;
  const int64_t row = i / width;
  const int at = static_cast<int>(i - row * width);
  const int head = at / head_dim, f = at - head * head_dim, half = head_dim / 2;
  const int64_t image = row / tokens;
  const int token = static_cast<int>(row - image * tokens);
  const int64_t base = ((image * heads + head) * tokens + token) * head_dim;
  const int o = f < half ? f + half : f - half;
  const float sign = f < half ? 1.0f : -1.0f;  // sign(o(f))
  const float* c = cos_table + static_cast<int64_t>(token) * head_dim;
  const float* s = sin_table + static_cast<int64_t>(token) * head_dim;
  float* out = d_qkv + row * 3 * width;
  out[at] = d_q[base + f] * c[f] + sign * d_q[base + o] * s[o];
  out[width + at] = d_k[base + f] * c[f] + sign * d_k[base + o] * s[o];
  out[2 * width + at] = d_v[base + f];
}

__global__ void rows_to_heads_kernel(const float* in, float* out, int tokens, int heads, int head_dim, int64_t count) {
  const int64_t i = index_of();
  if (i >= count) return;
  const int width = heads * head_dim;
  const int64_t row = i / width;
  const int at = static_cast<int>(i - row * width);
  const int head = at / head_dim, e = at - head * head_dim;
  const int64_t image = row / tokens;
  const int token = static_cast<int>(row - image * tokens);
  out[((image * heads + head) * tokens + token) * head_dim + e] = in[i];
}

__global__ void images_sum_kernel(const float* x, float* out, int64_t images, int64_t count) {
  const int64_t i = index_of();
  if (i >= count) return;
  float s = 0.0f;
  for (int64_t k = 0; k < images; ++k) s = __fadd_rn(s, x[k * count + i]);
  out[i] = s;
}

}  // namespace

int64_t layer_norm_backward_scratch_floats(int64_t rows, int64_t dim) { return 2 * ((rows + kRowGroup - 1) / kRowGroup) * dim; }

void layer_norm_backward_f32(const float* x, const float* mean, const float* inv, const float* weight, const float* grad_out, float* grad_x, float* grad_weight,
                             float* grad_bias, int64_t rows, int64_t dim, bool add_x, float* scratch) {
  if (rows == 0) return;
  layer_backward_dx_kernel<<<rows_grid(rows), kThreads, 0, stream()>>>(x, mean, inv, weight, grad_out, grad_x, static_cast<int>(dim), rows, add_x);
  check_launch("layer_norm_backward_f32 (rows)");
  const int64_t groups = (rows + kRowGroup - 1) / kRowGroup;
  const dim3 grid(static_cast<unsigned>((dim + kThreads - 1) / kThreads), static_cast<unsigned>(groups));
  layer_backward_dw_partial_kernel<<<grid, kThreads, 0, stream()>>>(x, mean, inv, grad_out, scratch, static_cast<int>(dim), rows, groups);
  check_launch("layer_norm_backward_f32 (weight, partial)");
  layer_backward_dw_combine_kernel<<<static_cast<unsigned>((dim + kThreads - 1) / kThreads), kThreads, 0, stream()>>>(scratch, grad_weight, grad_bias, static_cast<int>(dim),
                                                                                                                    groups);
  check_launch("layer_norm_backward_f32 (weight)");
}

int64_t column_sums_scratch_floats(int64_t rows, int64_t cols) { return ((rows + kRowGroup - 1) / kRowGroup) * cols; }

void column_sums_f32(const float* x, float* out, int64_t rows, int64_t cols, float* scratch) {
  if (rows == 0 || cols == 0) return;
  const int64_t groups = (rows + kRowGroup - 1) / kRowGroup;
  const dim3 grid(static_cast<unsigned>((cols + kThreads - 1) / kThreads), static_cast<unsigned>(groups));
  column_partial_kernel<<<grid, kThreads, 0, stream()>>>(x, scratch, cols, rows);
  check_launch("column_sums_f32 (partial)");
  column_combine_kernel<<<static_cast<unsigned>((cols + kThreads - 1) / kThreads), kThreads, 0, stream()>>>(scratch, out, cols, groups);
  check_launch("column_sums_f32");
}

void gelu_tanh_backward_f32(const float* in, const float* grad_out, float* grad_in, int64_t n) {
  if (n == 0) return;
  gelu_tanh_backward_kernel<<<grid_for(n), kThreads, 0, stream()>>>(in, grad_out, grad_in, n);
  check_launch("gelu_tanh_backward_f32");
}

void gelu_erf_backward_f32(const float* in, const float* grad_out, float* grad_in, int64_t n) {
  if (n == 0) return;
  gelu_erf_backward_kernel<<<grid_for(n), kThreads, 0, stream()>>>(in, grad_out, grad_in, n);
  check_launch("gelu_erf_backward_f32");
}

void rotary_heads_backward_f32(const float* d_q, const float* d_k, const float* d_v, const float* cos_table, const float* sin_table, float* d_qkv, int64_t images,
                               int64_t tokens, int64_t heads, int64_t head_dim) {
  const int64_t count = images * tokens * heads * head_dim;
  if (count == 0) return;
  rotary_heads_backward_kernel<<<grid_for(count), kThreads, 0, stream()>>>(d_q, d_k, d_v, cos_table, sin_table, d_qkv, static_cast<int>(tokens), static_cast<int>(heads),
                                                                          static_cast<int>(head_dim), count);
  check_launch("rotary_heads_backward_f32");
}

void rows_to_heads_f32(const float* in, float* out, int64_t images, int64_t tokens, int64_t heads, int64_t head_dim) {
  const int64_t count = images * tokens * heads * head_dim;
  if (count == 0) return;
  rows_to_heads_kernel<<<grid_for(count), kThreads, 0, stream()>>>(in, out, static_cast<int>(tokens), static_cast<int>(heads), static_cast<int>(head_dim), count);
  check_launch("rows_to_heads_f32");
}

void images_sum_f32(const float* x, float* out, int64_t images, int64_t count) {
  if (count == 0) return;
  images_sum_kernel<<<grid_for(count), kThreads, 0, stream()>>>(x, out, images, count);
  check_launch("images_sum_f32");
}

}  // namespace kernels
}  // namespace flashrt_train
