// The backward of a Gated DeltaNet token mixer (gated_delta.cu) for a call of one session's rows: the causal
// convolution, and the gated delta rule back through time with the gated norm of its output. A context longer than a
// call is walked call by call from its last: a call takes the session's state and carried inputs as they were before
// it (kept by the forward) and the adjoints the call after it left (the state's, the convolution's), and leaves its own.
//
// The plain form: the rule's forward is run again over the call's rows keeping the state after every row (history,
// [value heads][rows][128][128] fp32), and the backward walks the rows in reverse reading it: 64 KiB a row and head,
// so a call is a few hundred rows.
//
// The forward's values are recomputed with its rounding points (gated_delta.cu's header); the adjoints are fp32 and
// take every rounding as the identity. Per (value head h, key head h / ratio), row t, with A the adjoint of the state:
//   y = bf16(bf16(w n) silu(z)), n = bf16(c r), r = rsqrt(mean c^2 + eps), c = bf16(o)
//   o = S_t^T q'        ->  dq' = S_t do,  A += q' do^T
//   S_t = S~ + k' d^T   ->  dk' = A d,     dd = A^T k'
//   d = (v - m) beta    ->  dv = dd beta,  dm = -dd beta,  dbeta = dd . (v - m)
//   m = S~^T k'         ->  dk' += S~ dm,  A += k' dm^T
//   S~ = e S_{t-1}      ->  de = <A, S_{t-1}>,  A <- e A
//   e = exp(g), g = -exp(A_log) softplus(a + dt_bias);  beta = sigmoid(b);  q' = q rsqrt(|q|^2 + 1e-6) / sqrt(128),
//   k' likewise without the scale.
#include "kernels/kernels.h"

#include <cuda_bf16.h>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>

#include "core/cuda_buffer.h"

namespace flashrt_train {
namespace kernels {
namespace {

constexpr int kDim = 128;
constexpr int kThreads = 256;
constexpr float kL2Eps = 1e-6f;
constexpr float kSoftplusThreshold = 20.0f;

__device__ __forceinline__ float load_bf16(uint16_t v) { return __bfloat162float(__ushort_as_bfloat16(v)); }
__device__ __forceinline__ uint16_t store_bf16(float f) { return __bfloat16_as_ushort(__float2bfloat16_rn(f)); }
__device__ __forceinline__ float round_bf16(float f) { return load_bf16(store_bf16(f)); }
__device__ __forceinline__ float sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ __forceinline__ float silu(float x) { return x / (1.0f + expf(-x)); }
__device__ __forceinline__ float silu_slope(float x) {
  const float s = sigmoid(x);
  return s * (1.0f + x * (1.0f - s));
}
__device__ __forceinline__ float combine8(const float* p) {
  return __fadd_rn(__fadd_rn(__fadd_rn(p[0], p[1]), __fadd_rn(p[2], p[3])), __fadd_rn(__fadd_rn(p[4], p[5]), __fadd_rn(p[6], p[7])));
}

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
  return (static_cast<int64_t>(blockIdx.y) * gridDim.x + blockIdx.x) * blockDim.x + threadIdx.x;
}

// bf16(sum_j w[c, j] x[u - (width - 1) + j]) of row u: the convolution before its SiLU. The inputs before row 0 are
// the session's carried ones (before [channels][width - 1], the oldest first), or zero.
__device__ __forceinline__ float conv_at(const uint16_t* x, int64_t pitch, const uint16_t* weight, const uint16_t* before, int c, int width, int u) {
  float acc = 0.0f;
  for (int j = 0; j < width; ++j) {
    const int at = u - (width - 1) + j;
    float v = 0.0f;
    if (at >= 0) {
      v = load_bf16(x[static_cast<int64_t>(at) * pitch + c]);
    } else if (before != nullptr) {
      v = load_bf16(before[static_cast<int64_t>(c) * (width - 1) + (width - 1) + at]);
    }
    acc = __fmaf_rn(load_bf16(weight[static_cast<int64_t>(c) * width + j]), v, acc);
  }
  return round_bf16(acc);
}

// The adjoint of the convolution's output before the SiLU, of row u: a row of the call, or one of the rows after it
// (d_after [width - 1][channels], from the backward of the call that holds them).
__device__ __forceinline__ float pre_adjoint(const uint16_t* x, int64_t pitch, const uint16_t* weight, const uint16_t* before, const float* d_out, const float* d_after,
                                             int rows, int channels, int width, int c, int u) {
  if (u < rows) return d_out[static_cast<int64_t>(u) * channels + c] * silu_slope(conv_at(x, pitch, weight, before, c, width, u));
  return d_after != nullptr ? d_after[static_cast<int64_t>(u - rows) * channels + c] : 0.0f;
}

// One thread per (row, channel): the input's adjoint, from the rows that read it.
__global__ void conv_backward_rows_kernel(const uint16_t* x, int64_t pitch, const uint16_t* weight, const uint16_t* before, const float* d_out, const float* d_after,
                                          float* d_x, int rows, int channels, int width, int64_t count) {
  const int64_t i = index_of();
  if (i >= count) return;
  const int t = static_cast<int>(i / channels), c = static_cast<int>(i - static_cast<int64_t>(t) * channels);
  float acc = 0.0f;
  for (int j = 0; j < width; ++j) {
    const int u = t + (width - 1 - j);
    acc += load_bf16(weight[static_cast<int64_t>(c) * width + j]) * pre_adjoint(x, pitch, weight, before, d_out, d_after, rows, channels, width, c, u);
  }
  d_x[i] = acc;
}

// One thread per (channel, tap): the weight's gradient from the call's rows, in order.
__global__ void conv_backward_weight_kernel(const uint16_t* x, int64_t pitch, const uint16_t* weight, const uint16_t* before, const float* d_out, float* d_w, int rows,
                                            int channels, int width, int64_t count) {
  const int64_t i = index_of();
  if (i >= count) return;
  const int c = static_cast<int>(i / width), j = static_cast<int>(i - static_cast<int64_t>(c) * width);
  float acc = 0.0f;
  for (int t = 0; t < rows; ++t) {
    const int at = t - (width - 1) + j;
    float v = 0.0f;
    if (at >= 0) {
      v = load_bf16(x[static_cast<int64_t>(at) * pitch + c]);
    } else if (before != nullptr) {
      v = load_bf16(before[static_cast<int64_t>(c) * (width - 1) + (width - 1) + at]);
    } else {
      continue;
    }
    acc += d_out[static_cast<int64_t>(t) * channels + c] * silu_slope(conv_at(x, pitch, weight, before, c, width, t)) * v;
  }
  d_w[i] += acc;
}

// conv_backward_weight_kernel for a width of kWidth: a thread a channel, its taps' sums together, the inputs a window
// of the last kWidth rows (each read once; the convolution of a row from the window as conv_at sums it). Each tap's
// sum takes the same terms in the same order: the same bits.
template <int kWidth>
__global__ void conv_backward_weight_window_kernel(const uint16_t* x, int64_t pitch, const uint16_t* weight, const uint16_t* before, const float* d_out, float* d_w,
                                                   int rows, int channels) {
  const int c = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (c >= channels) return;
  float w[kWidth], window[kWidth], acc[kWidth];
  bool have[kWidth];  // the window's input exists (a row of the call or a carried input; else the tap takes no term)
#pragma unroll
  for (int j = 0; j < kWidth; ++j) {
    w[j] = load_bf16(weight[static_cast<int64_t>(c) * kWidth + j]);
    acc[j] = 0.0f;
  }
#pragma unroll
  for (int j = 0; j < kWidth - 1; ++j) {  // the inputs before row 0
    have[j] = before != nullptr;
    window[j] = before != nullptr ? load_bf16(before[static_cast<int64_t>(c) * (kWidth - 1) + j]) : 0.0f;
  }
  have[kWidth - 1] = true;
  for (int t = 0; t < rows; ++t) {
    window[kWidth - 1] = load_bf16(x[static_cast<int64_t>(t) * pitch + c]);
    float conv = 0.0f;
#pragma unroll
    for (int j = 0; j < kWidth; ++j) conv = __fmaf_rn(w[j], window[j], conv);
    const float g = __fmul_rn(d_out[static_cast<int64_t>(t) * channels + c], silu_slope(round_bf16(conv)));
#pragma unroll
    for (int j = 0; j < kWidth; ++j)
      if (have[j]) acc[j] = __fmaf_rn(g, window[j], acc[j]);  // (conv_backward_weight_kernel's sum, contracted as it is)
#pragma unroll
    for (int j = 0; j < kWidth - 1; ++j) {
      window[j] = window[j + 1];
      have[j] = have[j + 1];
    }
  }
#pragma unroll
  for (int j = 0; j < kWidth; ++j) d_w[static_cast<int64_t>(c) * kWidth + j] += acc[j];
}

// One thread per (row, channel) of the first width - 1 rows from the call's first on: their pre-activation adjoints,
// what the call before this one reads as its d_after.
__global__ void conv_backward_head_kernel(const uint16_t* x, int64_t pitch, const uint16_t* weight, const uint16_t* before, const float* d_out, const float* d_after,
                                          float* d_head, int rows, int channels, int width, int64_t count) {
  const int64_t i = index_of();
  if (i >= count) return;
  const int u = static_cast<int>(i / channels), c = static_cast<int>(i - static_cast<int64_t>(u) * channels);
  d_head[i] = pre_adjoint(x, pitch, weight, before, d_out, d_after, rows, channels, width, c, u);
}

// The rule again from an empty state, the state after every row kept: one block per value head, thread v the state's
// column v (scan_plain_kernel's operations).
__global__ void history_kernel(const uint16_t* qkv, const uint16_t* a, const uint16_t* b, const float* a_log, const float* dt_bias, const float* initial,
                               float* history, int rows, int key_heads, int value_heads, int gate_pitch) {
  extern __shared__ float smem[];
  float* S = smem;
  float* qs = smem + kDim * kDim;
  float* ks = qs + kDim;
  float* scalars = ks + kDim;
  const int h = blockIdx.x, v = threadIdx.x, kh = h / (value_heads / key_heads);
  const int key_dim = key_heads * kDim, channels = 2 * key_dim + value_heads * kDim;
  for (int k = 0; k < kDim; ++k) S[k * kDim + v] = initial != nullptr ? initial[(static_cast<int64_t>(h) * kDim + k) * kDim + v] : 0.0f;
  const float neg_rate = -expf(a_log[h]), bias = dt_bias[h];
  __syncthreads();
  for (int t = 0; t < rows; ++t) {
    const uint16_t* x = qkv + static_cast<int64_t>(t) * channels;
    qs[v] = load_bf16(x[kh * kDim + v]);
    ks[v] = load_bf16(x[key_dim + kh * kDim + v]);
    const float value = load_bf16(x[2 * key_dim + h * kDim + v]);
    __syncthreads();
    if (v == 0) {
      float pk[8] = {};
      for (int k = 0; k < kDim; ++k) pk[k & 7] = __fadd_rn(pk[k & 7], round_bf16(ks[k] * ks[k]));
      scalars[1] = round_bf16(rsqrtf(round_bf16(round_bf16(combine8(pk)) + kL2Eps)));
    }
    __syncthreads();
    const float kv = round_bf16(ks[v] * scalars[1]);
    __syncthreads();
    ks[v] = kv;
    const float beta = round_bf16(sigmoid(load_bf16(b[static_cast<int64_t>(t) * gate_pitch + h])));
    const float pre = load_bf16(a[static_cast<int64_t>(t) * gate_pitch + h]) + bias;
    const float decay = expf(neg_rate * (pre > kSoftplusThreshold ? pre : log1pf(expf(pre))));
    __syncthreads();
    float pm[8] = {};
    for (int k = 0; k < kDim; ++k) {
      const float e = S[k * kDim + v] * decay;
      S[k * kDim + v] = e;
      pm[k & 7] = __fmaf_rn(e, ks[k], pm[k & 7]);
    }
    const float delta = (value - combine8(pm)) * beta;
    float* out = history + (static_cast<int64_t>(h) * rows + t) * kDim * kDim;
    for (int k = 0; k < kDim; ++k) {
      const float e = __fmaf_rn(ks[k], delta, S[k * kDim + v]);
      S[k * kDim + v] = e;
      out[k * kDim + v] = e;
    }
    __syncthreads();
  }
}

// The backward through time: one block per value head, 128 threads; a thread is the state's column v where a sum
// runs over the keys and its row k where one runs over the values.
__global__ void rule_backward_kernel(const uint16_t* qkv, const uint16_t* a, const uint16_t* b, const uint16_t* z, int z_pitch, int gate_pitch, const float* a_log,
                                     const float* dt_bias, const uint16_t* norm_weight, const float* history, const float* initial, float* adjoint, const uint16_t* d_out,
                                     float* d_q, float* d_k, float* d_v, float* d_z, float* d_b, float* d_a, float* d_norm, float* d_a_log, float* d_dt_bias,
                                     int rows, int key_heads, int value_heads, float norm_eps) {
  extern __shared__ float smem[];
  float* A = smem;               // the state's adjoint, A[k * kDim + v]
  float* qs = A + kDim * kDim;   // q', then k'
  float* ks = qs + kDim;
  float* qr = ks + kDim;         // the raw q and k
  float* kr = qr + kDim;
  float* diff = kr + kDim;       // v - m
  float* del = diff + kDim;      // d
  float* cs = del + kDim;        // c, then a thread's part of de
  float* w1 = cs + kDim;         // the adjoints passed between the steps
  float* w2 = w1 + kDim;
  float* red = w2 + kDim;        // the row's scalars
  const int h = blockIdx.x, i = threadIdx.x, kh = h / (value_heads / key_heads);
  const int key_dim = key_heads * kDim, value_dim = value_heads * kDim, channels = 2 * key_dim + value_dim;
  float* carried = adjoint != nullptr ? adjoint + static_cast<int64_t>(h) * kDim * kDim : nullptr;  // in: of the state after the last row
  for (int k = 0; k < kDim; ++k) A[k * kDim + i] = carried != nullptr ? carried[k * kDim + i] : 0.0f;
  const float w = load_bf16(norm_weight[i]);
  const float neg_rate = -expf(a_log[h]), bias = dt_bias[h], scale = rsqrtf(static_cast<float>(kDim));
  float dw = 0.0f, d_rate = 0.0f, d_bias = 0.0f;
  __syncthreads();
  for (int t = rows - 1; t >= 0; --t) {
    const uint16_t* x = qkv + static_cast<int64_t>(t) * channels;
    const float q_raw = load_bf16(x[kh * kDim + i]), k_raw = load_bf16(x[key_dim + kh * kDim + i]);
    const float value = load_bf16(x[2 * key_dim + h * kDim + i]);
    qr[i] = q_raw;
    kr[i] = k_raw;
    __syncthreads();
    if (i == 0) {
      float pq[8] = {}, pk[8] = {};
      for (int k = 0; k < kDim; ++k) {
        pq[k & 7] = __fadd_rn(pq[k & 7], round_bf16(qr[k] * qr[k]));
        pk[k & 7] = __fadd_rn(pk[k & 7], round_bf16(kr[k] * kr[k]));
      }
      red[0] = round_bf16(rsqrtf(round_bf16(round_bf16(combine8(pq)) + kL2Eps)));
      red[1] = round_bf16(rsqrtf(round_bf16(round_bf16(combine8(pk)) + kL2Eps)));
    }
    __syncthreads();
    const float rq = red[0], rk = red[1];
    qs[i] = round_bf16(q_raw * rq) * scale;
    ks[i] = round_bf16(k_raw * rk);
    const float beta = round_bf16(sigmoid(load_bf16(b[static_cast<int64_t>(t) * gate_pitch + h])));
    const float pre = load_bf16(a[static_cast<int64_t>(t) * gate_pitch + h]) + bias;
    const float g = neg_rate * (pre > kSoftplusThreshold ? pre : log1pf(expf(pre)));
    const float decay = expf(g);
    __syncthreads();
    const float* now = history + (static_cast<int64_t>(h) * rows + t) * kDim * kDim;
    const float* before = t > 0 ? now - kDim * kDim : (initial != nullptr ? initial + static_cast<int64_t>(h) * kDim * kDim : nullptr);
    // the row's values of column i: m, d, o, c, with the forward's sums (element k in sum k mod 8, ascending)
    float pm[8] = {}, po[8] = {};
    for (int k = 0; k < kDim; ++k) {
      if (before != nullptr) pm[k & 7] = __fmaf_rn(__fmul_rn(before[k * kDim + i], decay), ks[k], pm[k & 7]);
      po[k & 7] = __fmaf_rn(now[k * kDim + i], qs[k], po[k & 7]);
    }
    const float m = combine8(pm), o = combine8(po);
    const float c = round_bf16(o);
    diff[i] = value - m;
    del[i] = (value - m) * beta;
    cs[i] = c;
    __syncthreads();
    if (i == 0) {
      float ps[8] = {};
      for (int k = 0; k < kDim; ++k) ps[k & 7] = __fmaf_rn(cs[k], cs[k], ps[k & 7]);
      red[2] = rsqrtf(combine8(ps) / static_cast<float>(kDim) + norm_eps);
    }
    __syncthreads();
    const float r = red[2];
    const float n = round_bf16(c * r), wn = round_bf16(w * n);
    const int64_t at = static_cast<int64_t>(t) * value_dim + h * kDim + i;
    const float dy = load_bf16(d_out[at]);
    const float zz = load_bf16(z[static_cast<int64_t>(t) * z_pitch + h * kDim + i]);
    d_z[at] = dy * wn * silu_slope(zz);
    const float d_wn = dy * silu(zz);
    dw += d_wn * n;
    const float dn = d_wn * w;
    w1[i] = dn;
    __syncthreads();
    if (i == 0) {
      float sum = 0.0f;
      for (int k = 0; k < kDim; ++k) sum = __fmaf_rn(cs[k], w1[k], sum);
      red[3] = sum / static_cast<float>(kDim);
    }
    __syncthreads();
    const float d_o = r * dn - c * r * r * r * red[3];
    __syncthreads();
    w1[i] = d_o;
    __syncthreads();
    // o = S_t^T q': thread i as the key i for dq', as the column i for the state's adjoint
    float dqp = 0.0f;
    for (int v = 0; v < kDim; ++v) dqp = __fmaf_rn(now[i * kDim + v], w1[v], dqp);
    for (int k = 0; k < kDim; ++k) A[k * kDim + i] = __fmaf_rn(qs[k], d_o, A[k * kDim + i]);
    __syncthreads();
    // S_t = S~ + k' d^T
    float dkp = 0.0f, dd = 0.0f;
    for (int v = 0; v < kDim; ++v) dkp = __fmaf_rn(A[i * kDim + v], del[v], dkp);
    for (int k = 0; k < kDim; ++k) dd = __fmaf_rn(A[k * kDim + i], ks[k], dd);
    d_v[static_cast<int64_t>(t) * value_dim + h * kDim + i] = dd * beta;
    const float dm = -dd * beta;
    __syncthreads();
    w2[i] = dm;
    w1[i] = dd * diff[i];  // the terms of dbeta
    __syncthreads();
    // m = S~^T k' and S~ = e S_{t-1}
    float part = 0.0f;
    for (int v = 0; v < kDim; ++v)
      if (before != nullptr) dkp = __fmaf_rn(before[i * kDim + v] * decay, w2[v], dkp);
    for (int k = 0; k < kDim; ++k) {
      const float adjoint = __fmaf_rn(ks[k], dm, A[k * kDim + i]);
      if (before != nullptr) part = __fmaf_rn(adjoint, before[k * kDim + i], part);
      A[k * kDim + i] = adjoint * decay;
    }
    __syncthreads();
    cs[i] = part;
    diff[i] = dqp;  // the arrays are free: the adjoints of q' and k'
    del[i] = dkp;
    __syncthreads();
    if (i == 0) {
      float d_beta = 0.0f, d_decay = 0.0f, sq = 0.0f, sk = 0.0f;
      for (int k = 0; k < kDim; ++k) {
        d_beta += w1[k];
        d_decay += cs[k];
        sq = __fmaf_rn(qr[k], diff[k], sq);
        sk = __fmaf_rn(kr[k], del[k], sk);
      }
      red[4] = sq;
      red[5] = sk;
      const float dg = d_decay * decay;
      const float d_pre = dg * neg_rate * (pre > kSoftplusThreshold ? 1.0f : sigmoid(pre));
      d_a[static_cast<int64_t>(t) * value_heads + h] = d_pre;
      d_b[static_cast<int64_t>(t) * value_heads + h] = d_beta * beta * (1.0f - beta);
      d_bias += d_pre;
      d_rate += dg * g;
    }
    __syncthreads();
    const int64_t head_at = (static_cast<int64_t>(t) * value_heads + h) * kDim + i;
    d_q[head_at] = scale * (rq * dqp - q_raw * rq * rq * rq * red[4]);
    d_k[head_at] = rk * dkp - k_raw * rk * rk * rk * red[5];
    __syncthreads();
  }
  if (carried != nullptr) {  // out: of the state before the first row
    for (int k = 0; k < kDim; ++k) carried[k * kDim + i] = A[k * kDim + i];
  }
  d_norm[h * kDim + i] = dw;
  if (i == 0) {
    d_a_log[h] = d_rate;
    d_dt_bias[h] = d_bias;
  }
}

// d_mixed [rows, 2 key_dim + value_dim]: a key head's q and k adjoints are its value heads', in head order.
__global__ void gather_kernel(const float* d_q, const float* d_k, const float* d_v, float* d_mixed, int key_heads, int value_heads, int64_t count) {
  const int64_t i = index_of();
  if (i >= count) return;
  const int key_dim = key_heads * kDim, channels = 2 * key_dim + value_heads * kDim, ratio = value_heads / key_heads;
  const int64_t t = i / channels;
  const int c = static_cast<int>(i - t * channels);
  if (c >= 2 * key_dim) {
    d_mixed[i] = d_v[t * value_heads * kDim + (c - 2 * key_dim)];
    return;
  }
  const float* src = c < key_dim ? d_q : d_k;
  const int cc = c < key_dim ? c : c - key_dim;
  const int kh = cc / kDim, e = cc - kh * kDim;
  float sum = 0.0f;
  for (int j = 0; j < ratio; ++j) sum += src[(t * value_heads + kh * ratio + j) * kDim + e];
  d_mixed[i] = sum;
}

// ---- the column form ------------------------------------------------------------------------------------------
// What does not depend on the state is computed for every row at once, outside the recurrence: the rows' q' and k'
// (by key head), their beta and decay, and, from the forward's outputs, the gated norm's backward (do). The
// recurrence itself runs by column of the state, as the forward's scan_columns_kernel does (a column over four
// threads, thread j holding the elements k = 4 i + j; the same operations in the same order, so the state, m, d and
// o are the forward's bits): forward over the call's rows keeping the state after every row, then backward with the
// state's adjoint in registers. A column's adjoint needs nothing of the other columns; what the rows' q' and k' take
// from all the columns of a head is summed over a warp's eight columns there and written per warp, then the sixteen
// warps' sums are added in order by row.
constexpr int kSplit = 4;               // threads of a column
constexpr int kOwn = kDim / kSplit;     // a thread's elements of a column
constexpr int kBlockColumns = 32;       // columns of a block: four warps of eight
constexpr int kGroups = kDim / kBlockColumns;
constexpr int kWarpsPerHead = kDim / 8;  // the partial sums over columns a row and head has

__device__ __forceinline__ float combine_column(float low, float high, int lane0) {
  float p[8];
#pragma unroll
  for (int m = 0; m < kSplit; ++m) {
    p[m] = __shfl_sync(0xffffffffu, low, lane0 + m);
    p[kSplit + m] = __shfl_sync(0xffffffffu, high, lane0 + m);
  }
  return combine8(p);
}

// a row's q' and k' of a key head, as scan_columns_kernel computes them; and the norms' scales
__global__ void norm_rows_kernel(const uint16_t* qkv, float* qn, float* kn, float* rq, float* rk, int key_heads, int channels) {
  __shared__ float sq[kDim], sk[kDim], lanes[16], scal[2];
  const int t = blockIdx.x, kh = blockIdx.y, i = threadIdx.x;
  const int key_dim = key_heads * kDim;
  const uint16_t* x = qkv + static_cast<int64_t>(t) * channels;
  const float q = load_bf16(x[kh * kDim + i]), k = load_bf16(x[key_dim + kh * kDim + i]);
  sq[i] = round_bf16(q * q);
  sk[i] = round_bf16(k * k);
  __syncthreads();
  if (i < 8) {
    float sum_q = 0.0f, sum_k = 0.0f;
    for (int n = 0; n < kDim / 8; ++n) {
      sum_q = __fadd_rn(sum_q, sq[i + 8 * n]);
      sum_k = __fadd_rn(sum_k, sk[i + 8 * n]);
    }
    lanes[i] = sum_q;
    lanes[8 + i] = sum_k;
  }
  __syncthreads();
  if (i == 0) {
    scal[0] = round_bf16(rsqrtf(round_bf16(round_bf16(combine8(lanes)) + kL2Eps)));
    scal[1] = round_bf16(rsqrtf(round_bf16(round_bf16(combine8(lanes + 8)) + kL2Eps)));
    rq[static_cast<int64_t>(t) * key_heads + kh] = scal[0];
    rk[static_cast<int64_t>(t) * key_heads + kh] = scal[1];
  }
  __syncthreads();
  const int64_t at = (static_cast<int64_t>(t) * key_heads + kh) * kDim + i;
  qn[at] = round_bf16(q * scal[0]) * rsqrtf(static_cast<float>(kDim));
  kn[at] = round_bf16(k * scal[1]);
}

__global__ void gates_rows_kernel(const uint16_t* a, const uint16_t* b, int gate_pitch, const float* a_log, const float* dt_bias, float* beta, float* decay, int value_heads,
                                  int64_t count) {
  const int64_t i = index_of();
  if (i >= count) return;
  const int64_t t = i / value_heads;
  const int h = static_cast<int>(i - t * value_heads);
  const float pre = load_bf16(a[t * gate_pitch + h]) + dt_bias[h];
  beta[i] = round_bf16(1.0f / (1.0f + expf(-load_bf16(b[t * gate_pitch + h]))));
  decay[i] = expf(-expf(a_log[h]) * (pre > kSoftplusThreshold ? pre : log1pf(expf(pre))));
}

// The rule forward over the call's rows from `initial`, a block per (value head, 32 columns): the state after every
// row into history [value_heads][rows][128][128], and per row and column the memory m, the delta d and the output o
// ([rows][value_heads][128] each).
__global__ void __launch_bounds__(kBlockColumns * kSplit) history_columns_kernel(const uint16_t* qkv, const float* qn, const float* kn, const float* beta,
                                                                                   const float* decay, const float* initial, float* history, float* m_out,
                                                                                   float* d_out, float* o_out, int rows, int key_heads, int value_heads, int every) {
  const int h = blockIdx.x, tid = threadIdx.x;
  const int v = blockIdx.y * kBlockColumns + tid / kSplit, j = tid % kSplit;
  const int lane0 = (tid & 31) & ~(kSplit - 1);
  const int kh = h / (value_heads / key_heads);
  const int key_dim = key_heads * kDim, channels = 2 * key_dim + value_heads * kDim;
  float e[kOwn];
#pragma unroll
  for (int i = 0; i < kOwn; ++i) e[i] = initial != nullptr ? initial[(static_cast<int64_t>(h) * kDim + kSplit * i + j) * kDim + v] : 0.0f;
  for (int t = 0; t < rows; ++t) {
    const float* kr = kn + (static_cast<int64_t>(t) * key_heads + kh) * kDim;
    const float* qr = qn + (static_cast<int64_t>(t) * key_heads + kh) * kDim;
    const int64_t hv = static_cast<int64_t>(t) * value_heads + h;
    const float bt = beta[hv], dc = decay[hv];
    const float value = load_bf16(qkv[static_cast<int64_t>(t) * channels + 2 * key_dim + h * kDim + v]);
    float low = 0.0f, high = 0.0f;
#pragma unroll
    for (int i = 0; i < kOwn; i += 2) {
      e[i] = __fmul_rn(e[i], dc);
      e[i + 1] = __fmul_rn(e[i + 1], dc);
      low = __fmaf_rn(e[i], kr[kSplit * i + j], low);
      high = __fmaf_rn(e[i + 1], kr[kSplit * (i + 1) + j], high);
    }
    const float memory = combine_column(low, high, lane0);
    const float delta = (value - memory) * bt;
    low = 0.0f;
    high = 0.0f;
#pragma unroll
    for (int i = 0; i < kOwn; i += 2) {
      e[i] = __fmaf_rn(kr[kSplit * i + j], delta, e[i]);
      e[i + 1] = __fmaf_rn(kr[kSplit * (i + 1) + j], delta, e[i + 1]);
      low = __fmaf_rn(e[i], qr[kSplit * i + j], low);
      high = __fmaf_rn(e[i + 1], qr[kSplit * (i + 1) + j], high);
    }
    const float o = combine_column(low, high, lane0);
    if ((t + 1) % every == 0) {  // the state after the row, every `every` rows: slot (t + 1) / every - 1
      float* out = history + ((static_cast<int64_t>(h) * rows + (t + 1) / every - 1) * kDim) * kDim;
#pragma unroll
      for (int i = 0; i < kOwn; ++i) out[(kSplit * i + j) * kDim + v] = e[i];
    }
    if (j == 0) {
      m_out[hv * kDim + v] = memory;
      d_out[hv * kDim + v] = delta;
      o_out[hv * kDim + v] = o;
    }
  }
}

// The gated norm's backward, a block per (row, value head): from the forward's output o and the adjoint of y,
// do = the adjoint of o, dz, and the norm weight's part of the row.
__global__ void gate_norm_backward_kernel(const float* o_in, const uint16_t* z, int z_pitch, const uint16_t* norm_weight, const uint16_t* d_y, float* d_o, float* d_z,
                                          float* dw_rows, int value_heads, float norm_eps) {
  __shared__ float cs[kDim], lanes[8], red[2], prod[kDim];
  const int t = blockIdx.x, h = blockIdx.y, v = threadIdx.x;
  const int value_dim = value_heads * kDim;
  const int64_t hv = (static_cast<int64_t>(t) * value_heads + h) * kDim + v;
  const float c = round_bf16(o_in[hv]);
  cs[v] = c;
  __syncthreads();
  if (v < 8) {
    float sum = 0.0f;
    for (int n = 0; n < kDim / 8; ++n) sum = __fmaf_rn(cs[v + 8 * n], cs[v + 8 * n], sum);
    lanes[v] = sum;
  }
  __syncthreads();
  if (v == 0) red[0] = rsqrtf(combine8(lanes) / static_cast<float>(kDim) + norm_eps);
  __syncthreads();
  const float r = red[0];
  const float n = round_bf16(c * r), w = load_bf16(norm_weight[v]), wn = round_bf16(w * n);
  const int64_t at = static_cast<int64_t>(t) * value_dim + h * kDim + v;
  const float zz = load_bf16(z[static_cast<int64_t>(t) * z_pitch + h * kDim + v]);
  const float dy = load_bf16(d_y[at]);
  d_z[at] = dy * wn * silu_slope(zz);
  const float d_wn = dy * silu(zz);
  dw_rows[hv] = d_wn * n;
  const float dn = d_wn * w;
  prod[v] = c * dn;
  __syncthreads();
  for (int step = kDim / 2; step > 0; step >>= 1) {
    if (v < step) prod[v] += prod[v + step];
    __syncthreads();
  }
  d_o[hv] = r * dn - c * r * r * r * (prod[0] / static_cast<float>(kDim));
}

// Sums over a warp's eight columns of 32 values a thread (the thread's elements of its column), scattered: after it
// a lane holds the sums of 4 of the 32, the elements base .. base + 3, base = 16 b0 + 8 b1 + 4 b2 with b the bits of
// the lane's column in the warp. Pairs of columns first, then pairs of pairs: a fixed order.
__device__ __forceinline__ void reduce_scatter8(const float (&x)[kOwn], float (&out)[4], int column) {
  float a16[16], a8[8];
  const bool b0 = column & 1, b1 = column & 2, b2 = column & 4;
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    const float send = b0 ? x[i] : x[16 + i], keep = b0 ? x[16 + i] : x[i];
    a16[i] = keep + __shfl_xor_sync(0xffffffffu, send, 4);
  }
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const float send = b1 ? a16[i] : a16[8 + i], keep = b1 ? a16[8 + i] : a16[i];
    a8[i] = keep + __shfl_xor_sync(0xffffffffu, send, 8);
  }
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float send = b2 ? a8[i] : a8[4 + i], keep = b2 ? a8[4 + i] : a8[i];
    out[i] = keep + __shfl_xor_sync(0xffffffffu, send, 16);
  }
}

// The recurrence backward, a block per (value head, 32 columns), the rows from the last: the state's adjoint of the
// thread's elements in registers. Per row and column: dv (into d_mixed), the column's parts of dbeta and of de; per
// row and warp: the sums over its columns of what q' and k' take (dq', dk'), [rows][value_heads][16][128].
__global__ void __launch_bounds__(kBlockColumns * kSplit) rule_columns_backward_kernel(
    const uint16_t* qkv, const float* qn, const float* kn, const float* beta, const float* decay, const float* initial, const float* history, const float* m_in,
    const float* d_in, const float* d_o, float* adjoint, float* d_mixed, float* dq_part, float* dk_part, float* dbeta_cols, float* de_cols, int rows, int key_heads,
    int value_heads, int every) {
  const int h = blockIdx.x, tid = threadIdx.x;
  const int column = tid / kSplit, v = blockIdx.y * kBlockColumns + column, j = tid % kSplit;
  const int lane0 = (tid & 31) & ~(kSplit - 1);
  const int warp = blockIdx.y * (kBlockColumns / 8) + tid / 32;  // of the head's sixteen
  const int in_warp = column % 8;
  const int kh = h / (value_heads / key_heads);
  const int key_dim = key_heads * kDim, channels = 2 * key_dim + value_heads * kDim;
  float* carried = adjoint != nullptr ? adjoint + static_cast<int64_t>(h) * kDim * kDim : nullptr;
  float A[kOwn];
#pragma unroll
  for (int i = 0; i < kOwn; ++i) A[i] = carried != nullptr ? carried[(kSplit * i + j) * kDim + v] : 0.0f;
  const int base = 16 * (in_warp & 1) + 8 * ((in_warp >> 1) & 1) + 4 * ((in_warp >> 2) & 1);
  for (int t = rows - 1; t >= 0; --t) {
    const float* kr = kn + (static_cast<int64_t>(t) * key_heads + kh) * kDim;
    const float* qr = qn + (static_cast<int64_t>(t) * key_heads + kh) * kDim;
    const int64_t hv = static_cast<int64_t>(t) * value_heads + h;
    const float bt = beta[hv], dc = decay[hv];
    const float m = m_in[hv * kDim + v], d = d_in[hv * kDim + v], dout = d_o[hv * kDim + v];
    const float value = load_bf16(qkv[static_cast<int64_t>(t) * channels + 2 * key_dim + h * kDim + v]);
    // the state before the row: the kept state before the row's group of `every` rows, carried over the group's rows
    // before this one with the forward's update and its stored deltas (S_r = k_r d_r + S_{r-1} e_r: the same bits)
    const int group = t / every;
    const float* prev = group > 0 ? history + ((static_cast<int64_t>(h) * rows + group - 1) * kDim) * kDim
                                  : (initial != nullptr ? initial + static_cast<int64_t>(h) * kDim * kDim : nullptr);
    float sp[kOwn], x[kOwn];
#pragma unroll
    for (int i = 0; i < kOwn; ++i) sp[i] = prev != nullptr ? prev[(kSplit * i + j) * kDim + v] : 0.0f;
    for (int r = group * every; r < t; ++r) {
      const float* kq = kn + (static_cast<int64_t>(r) * key_heads + kh) * kDim;
      const int64_t rv = static_cast<int64_t>(r) * value_heads + h;
      const float dr = d_in[rv * kDim + v], er = decay[rv];
#pragma unroll
      for (int i = 0; i < kOwn; ++i) sp[i] = __fmaf_rn(kq[kSplit * i + j], dr, __fmul_rn(sp[i], er));
    }
    float dd_low = 0.0f, dd_high = 0.0f;
#pragma unroll
    for (int i = 0; i < kOwn; ++i) {
      const float kk = kr[kSplit * i + j];
      const float st = __fmaf_rn(kk, d, __fmul_rn(sp[i], dc));  // the state after the row, as the forward made it
      A[i] = __fmaf_rn(qr[kSplit * i + j], dout, A[i]);          // o = S^T q'
      x[i] = st * dout;
      if (i % 2 == 0) {
        dd_low = __fmaf_rn(A[i], kk, dd_low);
      } else {
        dd_high = __fmaf_rn(A[i], kk, dd_high);
      }
    }
    float part[4];
    reduce_scatter8(x, part, in_warp);
    float* dq_row = dq_part + (hv * kWarpsPerHead + warp) * kDim;
#pragma unroll
    for (int n = 0; n < 4; ++n) dq_row[kSplit * (base + n) + j] = part[n];
    const float dd = combine_column(dd_low, dd_high, lane0);  // S_t = S~ + k' d^T: dd = A^T k'
    const float dm = -dd * bt;
    float de_low = 0.0f, de_high = 0.0f;
#pragma unroll
    for (int i = 0; i < kOwn; ++i) {
      const float kk = kr[kSplit * i + j];
      const float tilde = __fmul_rn(sp[i], dc);
      x[i] = __fmaf_rn(tilde, dm, A[i] * d);  // dk' = A d + S~ dm
      A[i] = __fmaf_rn(kk, dm, A[i]);         // dS~ = A + k' dm^T
      if (i % 2 == 0) {
        de_low = __fmaf_rn(A[i], sp[i], de_low);
      } else {
        de_high = __fmaf_rn(A[i], sp[i], de_high);
      }
      A[i] = A[i] * dc;                       // S~ = e S_{t-1}
    }
    reduce_scatter8(x, part, in_warp);
    float* dk_row = dk_part + (hv * kWarpsPerHead + warp) * kDim;
#pragma unroll
    for (int n = 0; n < 4; ++n) dk_row[kSplit * (base + n) + j] = part[n];
    const float de = combine_column(de_low, de_high, lane0);
    if (j == 0) {
      d_mixed[static_cast<int64_t>(t) * channels + 2 * key_dim + h * kDim + v] = dd * bt;
      dbeta_cols[hv * kDim + v] = dd * (value - m);
      de_cols[hv * kDim + v] = de;
    }
  }
  if (carried != nullptr) {
#pragma unroll
    for (int i = 0; i < kOwn; ++i) carried[(kSplit * i + j) * kDim + v] = A[i];
  }
}

// rule_columns_backward_kernel with what a row reads from memory that its arithmetic does not decide (the state
// before it from the history, its scalars) read one row ahead, into registers while the row before is computed: the
// same operations in the same order, the same bits; the latency of the history's reads off the row's path.
__global__ void __launch_bounds__(kBlockColumns * kSplit) rule_columns_backward_ahead_kernel(
    const uint16_t* qkv, const float* qn, const float* kn, const float* beta, const float* decay, const float* initial, const float* history, const float* m_in,
    const float* d_in, const float* d_o, float* adjoint, float* d_mixed, float* dq_part, float* dk_part, float* dbeta_cols, float* de_cols, int rows, int key_heads,
    int value_heads) {
  const int h = blockIdx.x, tid = threadIdx.x;
  const int column = tid / kSplit, v = blockIdx.y * kBlockColumns + column, j = tid % kSplit;
  const int lane0 = (tid & 31) & ~(kSplit - 1);
  const int warp = blockIdx.y * (kBlockColumns / 8) + tid / 32;
  const int in_warp = column % 8;
  const int kh = h / (value_heads / key_heads);
  const int key_dim = key_heads * kDim, channels = 2 * key_dim + value_heads * kDim;
  float* carried = adjoint != nullptr ? adjoint + static_cast<int64_t>(h) * kDim * kDim : nullptr;
  float A[kOwn];
#pragma unroll
  for (int i = 0; i < kOwn; ++i) A[i] = carried != nullptr ? carried[(kSplit * i + j) * kDim + v] : 0.0f;
  const int base = 16 * (in_warp & 1) + 8 * ((in_warp >> 1) & 1) + 4 * ((in_warp >> 2) & 1);
  // a row's reads: the state before it (the thread's elements of the column) and its scalars
  float sp[kOwn], sp_next[kOwn];
  float bt = 0.0f, dc = 0.0f, m = 0.0f, d = 0.0f, dout = 0.0f, value = 0.0f;
  float bt_n = 0.0f, dc_n = 0.0f, m_n = 0.0f, d_n = 0.0f, dout_n = 0.0f, value_n = 0.0f;
  auto read = [&](int t, float (&state)[kOwn], float& b_, float& c_, float& m_, float& d_, float& o_, float& v_) {
    const int64_t hv = static_cast<int64_t>(t) * value_heads + h;
    b_ = beta[hv];
    c_ = decay[hv];
    m_ = m_in[hv * kDim + v];
    d_ = d_in[hv * kDim + v];
    o_ = d_o[hv * kDim + v];
    v_ = load_bf16(qkv[static_cast<int64_t>(t) * channels + 2 * key_dim + h * kDim + v]);
    const float* prev = t > 0 ? history + ((static_cast<int64_t>(h) * rows + t - 1) * kDim) * kDim
                              : (initial != nullptr ? initial + static_cast<int64_t>(h) * kDim * kDim : nullptr);
#pragma unroll
    for (int i = 0; i < kOwn; ++i) state[i] = prev != nullptr ? prev[(kSplit * i + j) * kDim + v] : 0.0f;
  };
  if (rows > 0) read(rows - 1, sp, bt, dc, m, d, dout, value);
  for (int t = rows - 1; t >= 0; --t) {
    if (t > 0) read(t - 1, sp_next, bt_n, dc_n, m_n, d_n, dout_n, value_n);
    const float* kr = kn + (static_cast<int64_t>(t) * key_heads + kh) * kDim;
    const float* qr = qn + (static_cast<int64_t>(t) * key_heads + kh) * kDim;
    const int64_t hv = static_cast<int64_t>(t) * value_heads + h;
    float x[kOwn];
    float dd_low = 0.0f, dd_high = 0.0f;
#pragma unroll
    for (int i = 0; i < kOwn; ++i) {
      const float kk = kr[kSplit * i + j];
      const float st = __fmaf_rn(kk, d, __fmul_rn(sp[i], dc));
      A[i] = __fmaf_rn(qr[kSplit * i + j], dout, A[i]);
      x[i] = st * dout;
      if (i % 2 == 0) {
        dd_low = __fmaf_rn(A[i], kk, dd_low);
      } else {
        dd_high = __fmaf_rn(A[i], kk, dd_high);
      }
    }
    float part[4];
    reduce_scatter8(x, part, in_warp);
    float* dq_row = dq_part + (hv * kWarpsPerHead + warp) * kDim;
#pragma unroll
    for (int n = 0; n < 4; ++n) dq_row[kSplit * (base + n) + j] = part[n];
    const float dd = combine_column(dd_low, dd_high, lane0);
    const float dm = -dd * bt;
    float de_low = 0.0f, de_high = 0.0f;
#pragma unroll
    for (int i = 0; i < kOwn; ++i) {
      const float kk = kr[kSplit * i + j];
      const float tilde = __fmul_rn(sp[i], dc);
      x[i] = __fmaf_rn(tilde, dm, A[i] * d);
      A[i] = __fmaf_rn(kk, dm, A[i]);
      if (i % 2 == 0) {
        de_low = __fmaf_rn(A[i], sp[i], de_low);
      } else {
        de_high = __fmaf_rn(A[i], sp[i], de_high);
      }
      A[i] = A[i] * dc;
    }
    reduce_scatter8(x, part, in_warp);
    float* dk_row = dk_part + (hv * kWarpsPerHead + warp) * kDim;
#pragma unroll
    for (int n = 0; n < 4; ++n) dk_row[kSplit * (base + n) + j] = part[n];
    const float de = combine_column(de_low, de_high, lane0);
    if (j == 0) {
      d_mixed[static_cast<int64_t>(t) * channels + 2 * key_dim + h * kDim + v] = dd * bt;
      dbeta_cols[hv * kDim + v] = dd * (value - m);
      de_cols[hv * kDim + v] = de;
    }
#pragma unroll
    for (int i = 0; i < kOwn; ++i) sp[i] = sp_next[i];
    bt = bt_n, dc = dc_n, m = m_n, d = d_n, dout = dout_n, value = value_n;
  }
  if (carried != nullptr) {
#pragma unroll
    for (int i = 0; i < kOwn; ++i) carried[(kSplit * i + j) * kDim + v] = A[i];
  }
}

// ---- the staged forms of the history and the rule (GatedDeltaBackward::staged) -----------------------------------
// The two kernels above are bound by the latency of a row's reads (its q', k', scalars and state come from global
// memory after the row before is done, a warp a scheduler). Here a block reads a chunk of rows' inputs into shared
// memory with cp.async while it computes the chunk before (k' and q' of the key head, beta and decay of the value
// head, the block's columns' values; the rule also m, d and do), and the rule reads the state before a group of
// history_every rows into shared memory while it computes the group before. Every operation and its order are the
// kernels' above: the same bits.
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
__device__ __forceinline__ void cp_async_16(void* s, const void* g) { asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(smem_u32(s)), "l"(g)); }
__device__ __forceinline__ void cp_async_4(void* s, const void* g) { asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(smem_u32(s)), "l"(g)); }
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::); }
__device__ __forceinline__ void cp_async_wait_all() { asm volatile("cp.async.wait_group 0;\n" ::); }

constexpr int kStateStride = kBlockColumns + 8;  // a staged state's row [k][kStateStride]: a warp's reads in distinct banks

// A chunk of rows in shared memory: k' and q' [rows][128], beta and decay [rows], and per row the block's columns'
// values (bf16; the rule's form also m, d and do).
template <int kRows, bool kRule, int kBC = kBlockColumns>  // kBC: the block's columns
struct Chunk {
  static constexpr int kK = 0, kQ = kRows * kDim, kBeta = 2 * kRows * kDim, kDecay = kBeta + kRows, kValues = kDecay + kRows;
  static constexpr int kM = kValues + kRows * kBC / 2, kD = kM + kRows * kBC, kO = kD + kRows * kBC;
  static constexpr int kFloats = kRule ? kO + kRows * kBlockColumns : kM;
  // rows t0 .. t0 + n - 1 into s (cp.async; the caller commits)
  __device__ __forceinline__ static void load(float* s, int t0, int n, const uint16_t* qkv, const float* qn, const float* kn, const float* beta, const float* decay,
                                              const float* m_in, const float* d_in, const float* d_o, int h, int kh, int col0, int key_heads, int value_heads) {
    const int tid = threadIdx.x, threads = kBlockColumns * kSplit;
    const int key_dim = key_heads * kDim, channels = 2 * key_dim + value_heads * kDim;
    for (int p = tid; p < n * (kDim / 4); p += threads) {
      const int r = p / (kDim / 4), piece = p % (kDim / 4);
      const int64_t at = (static_cast<int64_t>(t0 + r) * key_heads + kh) * kDim + piece * 4;
      cp_async_16(s + kK + r * kDim + piece * 4, kn + at);
      cp_async_16(s + kQ + r * kDim + piece * 4, qn + at);
    }
    for (int r = tid; r < n; r += threads) {
      cp_async_4(s + kBeta + r, beta + static_cast<int64_t>(t0 + r) * value_heads + h);
      cp_async_4(s + kDecay + r, decay + static_cast<int64_t>(t0 + r) * value_heads + h);
    }
    for (int p = tid; p < n * (kBC / 8); p += threads) {  // 8 values a piece
      const int r = p / (kBC / 8), piece = p % (kBC / 8);
      cp_async_16(s + kValues + r * (kBC / 2) + piece * 4, qkv + static_cast<int64_t>(t0 + r) * channels + 2 * key_dim + h * kDim + col0 + piece * 8);
    }
    if (kRule) {
      for (int p = tid; p < n * (kBlockColumns / 4); p += threads) {
        const int r = p / (kBlockColumns / 4), piece = p % (kBlockColumns / 4);
        const int64_t at = (static_cast<int64_t>(t0 + r) * value_heads + h) * kDim + col0 + piece * 4;
        cp_async_16(s + kM + r * kBlockColumns + piece * 4, m_in + at);
        cp_async_16(s + kD + r * kBlockColumns + piece * 4, d_in + at);
        cp_async_16(s + kO + r * kBlockColumns + piece * 4, d_o + at);
      }
    }
  }
  __device__ __forceinline__ static float value(const float* s, int r, int column) {
    return load_bf16(reinterpret_cast<const uint16_t*>(s + kValues + r * (kBC / 2))[column]);
  }
};
constexpr int kHistoryRows = 16;  // the history's chunk

// history_columns_kernel with its rows' inputs staged (two chunks of kHistoryRows rows in static shared memory)
__global__ void __launch_bounds__(kBlockColumns * kSplit) history_staged_kernel(const uint16_t* qkv, const float* qn, const float* kn, const float* beta,
                                                                                  const float* decay, const float* initial, float* history, float* m_out,
                                                                                  float* d_out, float* o_out, int rows, int key_heads, int value_heads, int every) {
  using C = Chunk<kHistoryRows, false>;
  __shared__ __align__(16) float staged[2 * C::kFloats];
  const int h = blockIdx.x, tid = threadIdx.x;
  const int column = tid / kSplit, col0 = blockIdx.y * kBlockColumns, v = col0 + column, j = tid % kSplit;
  const int lane0 = (tid & 31) & ~(kSplit - 1);
  const int kh = h / (value_heads / key_heads);
  float e[kOwn];
#pragma unroll
  for (int i = 0; i < kOwn; ++i) e[i] = initial != nullptr ? initial[(static_cast<int64_t>(h) * kDim + kSplit * i + j) * kDim + v] : 0.0f;
  const int chunks = (rows + kHistoryRows - 1) / kHistoryRows;
  C::load(staged, 0, min(kHistoryRows, rows), qkv, qn, kn, beta, decay, nullptr, nullptr, nullptr, h, kh, col0, key_heads, value_heads);
  cp_async_commit();
  for (int c = 0; c < chunks; ++c) {
    const float* s = staged + (c & 1) * C::kFloats;
    cp_async_wait_all();
    __syncthreads();  // chunk c in every thread's view; every thread done with chunk c - 1 (the other buffer)
    const int t0 = c * kHistoryRows, n = min(kHistoryRows, rows - t0);
    if (c + 1 < chunks)
      C::load(staged + ((c + 1) & 1) * C::kFloats, t0 + kHistoryRows, min(kHistoryRows, rows - t0 - kHistoryRows), qkv, qn, kn, beta, decay, nullptr, nullptr, nullptr, h,
              kh, col0, key_heads, value_heads);
    cp_async_commit();
    for (int r = 0; r < n; ++r) {
      const int t = t0 + r;
      const float* kr = s + C::kK + r * kDim;
      const float* qr = s + C::kQ + r * kDim;
      const int64_t hv = static_cast<int64_t>(t) * value_heads + h;
      const float bt = s[C::kBeta + r], dc = s[C::kDecay + r];
      const float value = C::value(s, r, column);
      float low = 0.0f, high = 0.0f;
#pragma unroll
      for (int i = 0; i < kOwn; i += 2) {
        e[i] = __fmul_rn(e[i], dc);
        e[i + 1] = __fmul_rn(e[i + 1], dc);
        low = __fmaf_rn(e[i], kr[kSplit * i + j], low);
        high = __fmaf_rn(e[i + 1], kr[kSplit * (i + 1) + j], high);
      }
      const float memory = combine_column(low, high, lane0);
      const float delta = (value - memory) * bt;
      low = 0.0f;
      high = 0.0f;
#pragma unroll
      for (int i = 0; i < kOwn; i += 2) {
        e[i] = __fmaf_rn(kr[kSplit * i + j], delta, e[i]);
        e[i + 1] = __fmaf_rn(kr[kSplit * (i + 1) + j], delta, e[i + 1]);
        low = __fmaf_rn(e[i], qr[kSplit * i + j], low);
        high = __fmaf_rn(e[i + 1], qr[kSplit * (i + 1) + j], high);
      }
      const float o = combine_column(low, high, lane0);
      if ((t + 1) % every == 0) {
        float* out = history + ((static_cast<int64_t>(h) * rows + (t + 1) / every - 1) * kDim) * kDim;
#pragma unroll
        for (int i = 0; i < kOwn; ++i) out[(kSplit * i + j) * kDim + v] = e[i];
      }
      if (j == 0) {
        m_out[hv * kDim + v] = memory;
        d_out[hv * kDim + v] = delta;
        o_out[hv * kDim + v] = o;
      }
    }
  }
}

// history_staged_kernel with a column over eight threads (thread j: the elements k = 8 i + j and the sum j alone, the
// forward's scan_columns_kernel<., ., 8>) and kEightColumns columns a block (eight blocks a head): the same eight sums of
// a column in the same order, so the same bits, with a head's columns over twice the multiprocessors and half a
// thread's work a row (the kernel is bound by its floating-point issue: a block a multiprocessor, a warp a scheduler)
constexpr int kEightColumns = 16, kEightThreads = 8, kEightOwn = kDim / kEightThreads;
__device__ __forceinline__ float combine_column8(float sum, int lane0) {
  float p[8];
#pragma unroll
  for (int m = 0; m < 8; ++m) p[m] = __shfl_sync(0xffffffffu, sum, lane0 + m);
  return combine8(p);
}
static_assert(kEightColumns * kEightThreads == kBlockColumns * kSplit, "the chunk's loads take the threads the four-thread form has");

__global__ void __launch_bounds__(kEightColumns * kEightThreads) history_eight_kernel(const uint16_t* qkv, const float* qn, const float* kn, const float* beta,
                                                                                       const float* decay, const float* initial, float* history, float* m_out,
                                                                                       float* d_out, float* o_out, int rows, int key_heads, int value_heads, int every) {
  using C = Chunk<kHistoryRows, false, kEightColumns>;
  __shared__ __align__(16) float staged[2 * C::kFloats];
  const int h = blockIdx.x, tid = threadIdx.x;
  const int column = tid / kEightThreads, col0 = blockIdx.y * kEightColumns, v = col0 + column, j = tid % kEightThreads;
  const int lane0 = (tid & 31) & ~(kEightThreads - 1);
  const int kh = h / (value_heads / key_heads);
  float e[kEightOwn];
#pragma unroll
  for (int i = 0; i < kEightOwn; ++i) e[i] = initial != nullptr ? initial[(static_cast<int64_t>(h) * kDim + kEightThreads * i + j) * kDim + v] : 0.0f;
  const int chunks = (rows + kHistoryRows - 1) / kHistoryRows;
  C::load(staged, 0, min(kHistoryRows, rows), qkv, qn, kn, beta, decay, nullptr, nullptr, nullptr, h, kh, col0, key_heads, value_heads);
  cp_async_commit();
  for (int c = 0; c < chunks; ++c) {
    const float* s = staged + (c & 1) * C::kFloats;
    cp_async_wait_all();
    __syncthreads();  // chunk c in every thread's view; every thread done with chunk c - 1 (the other buffer)
    const int t0 = c * kHistoryRows, n = min(kHistoryRows, rows - t0);
    if (c + 1 < chunks)
      C::load(staged + ((c + 1) & 1) * C::kFloats, t0 + kHistoryRows, min(kHistoryRows, rows - t0 - kHistoryRows), qkv, qn, kn, beta, decay, nullptr, nullptr, nullptr, h,
              kh, col0, key_heads, value_heads);
    cp_async_commit();
    for (int r = 0; r < n; ++r) {
      const int t = t0 + r;
      const float* kr = s + C::kK + r * kDim;
      const float* qr = s + C::kQ + r * kDim;
      const int64_t hv = static_cast<int64_t>(t) * value_heads + h;
      const float bt = s[C::kBeta + r], dc = s[C::kDecay + r];
      const float value = C::value(s, r, column);
      float sum = 0.0f;
#pragma unroll
      for (int i = 0; i < kEightOwn; ++i) {
        e[i] = __fmul_rn(e[i], dc);
        sum = __fmaf_rn(e[i], kr[kEightThreads * i + j], sum);
      }
      const float memory = combine_column8(sum, lane0);
      const float delta = (value - memory) * bt;
      sum = 0.0f;
#pragma unroll
      for (int i = 0; i < kEightOwn; ++i) {
        e[i] = __fmaf_rn(kr[kEightThreads * i + j], delta, e[i]);
        sum = __fmaf_rn(e[i], qr[kEightThreads * i + j], sum);
      }
      const float o = combine_column8(sum, lane0);
      if ((t + 1) % every == 0) {
        float* out = history + ((static_cast<int64_t>(h) * rows + (t + 1) / every - 1) * kDim) * kDim;
#pragma unroll
        for (int i = 0; i < kEightOwn; ++i) out[(kEightThreads * i + j) * kDim + v] = e[i];
      }
      if (j == 0) {
        m_out[hv * kDim + v] = memory;
        d_out[hv * kDim + v] = delta;
        o_out[hv * kDim + v] = o;
      }
    }
  }
}

template <int kRows>
constexpr size_t rule_staged_bytes() {
  return (2 * static_cast<size_t>(Chunk<kRows, true>::kFloats) + 2 * static_cast<size_t>(kDim) * kStateStride) * 4;
}

// rule_columns_backward_kernel with its rows' inputs staged (two chunks of kRows rows) and the state before each group
// of kEvery rows (the history's slots; kRows a multiple of kEvery) read into shared memory a group ahead.
template <int kRows, int kEvery>
__global__ void __launch_bounds__(kBlockColumns * kSplit) rule_staged_kernel(
    const uint16_t* qkv, const float* qn, const float* kn, const float* beta, const float* decay, const float* initial, const float* history, const float* m_in,
    const float* d_in, const float* d_o, float* adjoint, float* d_mixed, float* dq_part, float* dk_part, float* dbeta_cols, float* de_cols, int rows, int key_heads,
    int value_heads) {
  static_assert(kRows % kEvery == 0, "a group within a chunk");
  using C = Chunk<kRows, true>;
  extern __shared__ __align__(16) float smem_f[];
  // the buffers by parity (arithmetic, not an array of pointers: an array indexed at run time lives on the stack)
  auto chunk_at = [&](int x) { return smem_f + (x & 1) * C::kFloats; };
  auto state_at = [&](int x) { return smem_f + 2 * C::kFloats + (x & 1) * kDim * kStateStride; };
  const int h = blockIdx.x, tid = threadIdx.x;
  const int column = tid / kSplit, col0 = blockIdx.y * kBlockColumns, v = col0 + column, j = tid % kSplit;
  const int lane0 = (tid & 31) & ~(kSplit - 1);
  const int warp = blockIdx.y * (kBlockColumns / 8) + tid / 32;  // of the head's sixteen
  const int in_warp = column % 8;
  const int kh = h / (value_heads / key_heads);
  const int key_dim = key_heads * kDim, channels = 2 * key_dim + value_heads * kDim;
  float* carried = adjoint != nullptr ? adjoint + static_cast<int64_t>(h) * kDim * kDim : nullptr;
  // the state before group g: the history's slot g - 1, the initial state for the first group (zeros if none)
  auto load_state = [&](int g, float* s) {
    const float* src = g > 0 ? history + (static_cast<int64_t>(h) * rows + g - 1) * kDim * kDim : (initial != nullptr ? initial + static_cast<int64_t>(h) * kDim * kDim : nullptr);
    for (int p = tid; p < kDim * (kBlockColumns / 4); p += kBlockColumns * kSplit) {
      const int k = p / (kBlockColumns / 4), piece = p % (kBlockColumns / 4);
      if (src != nullptr) {
        cp_async_16(s + k * kStateStride + piece * 4, src + k * kDim + col0 + piece * 4);
      } else {
        *reinterpret_cast<float4*>(s + k * kStateStride + piece * 4) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      }
    }
  };
  float A[kOwn];
#pragma unroll
  for (int i = 0; i < kOwn; ++i) A[i] = carried != nullptr ? carried[(kSplit * i + j) * kDim + v] : 0.0f;
  const int base = 16 * (in_warp & 1) + 8 * ((in_warp >> 1) & 1) + 4 * ((in_warp >> 2) & 1);
  const int chunks = (rows + kRows - 1) / kRows, groups = (rows + kEvery - 1) / kEvery;
  C::load(chunk_at(chunks - 1), (chunks - 1) * kRows, rows - (chunks - 1) * kRows, qkv, qn, kn, beta, decay, m_in, d_in, d_o, h, kh, col0, key_heads, value_heads);
  load_state(groups - 1, state_at(groups - 1));
  cp_async_commit();
  for (int g = groups - 1; g >= 0; --g) {
    cp_async_wait_all();
    __syncthreads();  // group g's state and chunk in every thread's view; every thread done with group g + 1's buffers
    const int c = g * kEvery / kRows, t0 = c * kRows;
    const bool chunk_begins = (g + 1) * kEvery >= rows || ((g + 1) * kEvery) % kRows == 0;  // the chunk's first group walked
    if (g > 0) load_state(g - 1, state_at(g - 1));
    if (chunk_begins && c > 0) C::load(chunk_at(c - 1), t0 - kRows, kRows, qkv, qn, kn, beta, decay, m_in, d_in, d_o, h, kh, col0, key_heads, value_heads);
    cp_async_commit();
    const float* s = chunk_at(c);
    const float* before = state_at(g);
    float s0[kOwn];
#pragma unroll
    for (int i = 0; i < kOwn; ++i) s0[i] = before[(kSplit * i + j) * kStateStride + column];
    for (int t = min(rows, (g + 1) * kEvery) - 1; t >= g * kEvery; --t) {
      const int r = t - t0;
      const float* kr = s + C::kK + r * kDim;
      const float* qr = s + C::kQ + r * kDim;
      const int64_t hv = static_cast<int64_t>(t) * value_heads + h;
      const float bt = s[C::kBeta + r], dc = s[C::kDecay + r];
      const float m = s[C::kM + r * kBlockColumns + column], d = s[C::kD + r * kBlockColumns + column], dout = s[C::kO + r * kBlockColumns + column];
      const float value = C::value(s, r, column);
      // the state before the row: the group's state carried over the group's rows before this one (as the rule above)
      float sp[kOwn], x[kOwn];
#pragma unroll
      for (int i = 0; i < kOwn; ++i) sp[i] = s0[i];
      for (int q = g * kEvery; q < t; ++q) {
        const float* kq = s + C::kK + (q - t0) * kDim;
        const float dr = s[C::kD + (q - t0) * kBlockColumns + column], er = s[C::kDecay + (q - t0)];
#pragma unroll
        for (int i = 0; i < kOwn; ++i) sp[i] = __fmaf_rn(kq[kSplit * i + j], dr, __fmul_rn(sp[i], er));
      }
      float dd_low = 0.0f, dd_high = 0.0f;
#pragma unroll
      for (int i = 0; i < kOwn; ++i) {
        const float kk = kr[kSplit * i + j];
        const float st = __fmaf_rn(kk, d, __fmul_rn(sp[i], dc));
        A[i] = __fmaf_rn(qr[kSplit * i + j], dout, A[i]);
        x[i] = st * dout;
        if (i % 2 == 0) {
          dd_low = __fmaf_rn(A[i], kk, dd_low);
        } else {
          dd_high = __fmaf_rn(A[i], kk, dd_high);
        }
      }
      float part[4];
      reduce_scatter8(x, part, in_warp);
      float* dq_row = dq_part + (hv * kWarpsPerHead + warp) * kDim;
#pragma unroll
      for (int n = 0; n < 4; ++n) dq_row[kSplit * (base + n) + j] = part[n];
      const float dd = combine_column(dd_low, dd_high, lane0);
      const float dm = -dd * bt;
      float de_low = 0.0f, de_high = 0.0f;
#pragma unroll
      for (int i = 0; i < kOwn; ++i) {
        const float kk = kr[kSplit * i + j];
        const float tilde = __fmul_rn(sp[i], dc);
        x[i] = __fmaf_rn(tilde, dm, A[i] * d);
        A[i] = __fmaf_rn(kk, dm, A[i]);
        if (i % 2 == 0) {
          de_low = __fmaf_rn(A[i], sp[i], de_low);
        } else {
          de_high = __fmaf_rn(A[i], sp[i], de_high);
        }
        A[i] = A[i] * dc;
      }
      reduce_scatter8(x, part, in_warp);
      float* dk_row = dk_part + (hv * kWarpsPerHead + warp) * kDim;
#pragma unroll
      for (int n = 0; n < 4; ++n) dk_row[kSplit * (base + n) + j] = part[n];
      const float de = combine_column(de_low, de_high, lane0);
      if (j == 0) {
        d_mixed[static_cast<int64_t>(t) * channels + 2 * key_dim + h * kDim + v] = dd * bt;
        dbeta_cols[hv * kDim + v] = dd * (value - m);
        de_cols[hv * kDim + v] = de;
      }
    }
  }
  if (carried != nullptr) {
#pragma unroll
    for (int i = 0; i < kOwn; ++i) carried[(kSplit * i + j) * kDim + v] = A[i];
  }
}

// A block per (row, key head): the warps' sums of dq' and dk' added in order for each of the key head's value heads,
// the norms' backward per value head, the value heads' adjoints of q and k added in order into d_mixed; and per
// (row, value head) the adjoints of b and a, and the rows' parts of the gradients of A_log and dt_bias.
__global__ void finish_rows_kernel(const uint16_t* qkv, const float* rq, const float* rk, const float* dq_part, const float* dk_part, const float* dbeta_cols,
                                   const float* de_cols, const uint16_t* a, const float* beta, const float* decay, int gate_pitch, const float* a_log, const float* dt_bias,
                                   float* d_mixed, float* d_b, float* d_a, float* rate_rows, float* bias_rows, int key_heads, int value_heads) {
  __shared__ float red[4][kDim];
  const int t = blockIdx.x, kh = blockIdx.y, k = threadIdx.x;
  const int ratio = value_heads / key_heads, key_dim = key_heads * kDim, channels = 2 * key_dim + value_heads * kDim;
  const uint16_t* x = qkv + static_cast<int64_t>(t) * channels;
  const float q_raw = load_bf16(x[kh * kDim + k]), k_raw = load_bf16(x[key_dim + kh * kDim + k]);
  const float sq = rq[static_cast<int64_t>(t) * key_heads + kh], sk = rk[static_cast<int64_t>(t) * key_heads + kh];
  const float scale = rsqrtf(static_cast<float>(kDim));
  float dq_total = 0.0f, dk_total = 0.0f;
  for (int r = 0; r < ratio; ++r) {
    const int h = kh * ratio + r;
    const int64_t hv = static_cast<int64_t>(t) * value_heads + h;
    float dqp = 0.0f, dkp = 0.0f;
    for (int w = 0; w < kWarpsPerHead; ++w) {
      dqp += dq_part[(hv * kWarpsPerHead + w) * kDim + k];
      dkp += dk_part[(hv * kWarpsPerHead + w) * kDim + k];
    }
    red[0][k] = q_raw * dqp;
    red[1][k] = k_raw * dkp;
    red[2][k] = dbeta_cols[hv * kDim + k];
    red[3][k] = de_cols[hv * kDim + k];
    __syncthreads();
    for (int step = kDim / 2; step > 0; step >>= 1) {
      if (k < step) {
#pragma unroll
        for (int n = 0; n < 4; ++n) red[n][k] += red[n][k + step];
      }
      __syncthreads();
    }
    dq_total += scale * (sq * dqp - q_raw * sq * sq * sq * red[0][0]);
    dk_total += sk * dkp - k_raw * sk * sk * sk * red[1][0];
    if (k == 0) {
      const float bt = beta[hv], dc = decay[hv];
      const float pre = load_bf16(a[static_cast<int64_t>(t) * gate_pitch + h]) + dt_bias[h];
      const float neg_rate = -expf(a_log[h]);
      const float g = neg_rate * (pre > kSoftplusThreshold ? pre : log1pf(expf(pre)));
      const float dg = red[3][0] * dc;
      const float d_pre = dg * neg_rate * (pre > kSoftplusThreshold ? 1.0f : sigmoid(pre));
      d_b[hv] = red[2][0] * bt * (1.0f - bt);
      d_a[hv] = d_pre;
      bias_rows[hv] = d_pre;
      rate_rows[hv] = dg * g;
    }
    __syncthreads();
  }
  d_mixed[static_cast<int64_t>(t) * channels + kh * kDim + k] = dq_total;
  d_mixed[static_cast<int64_t>(t) * channels + key_dim + kh * kDim + k] = dk_total;
}

// The rows' parts summed in row order: d_norm [value_heads][128], d_a_log and d_dt_bias [value_heads].
__global__ void rows_sum_kernel(const float* dw_rows, const float* rate_rows, const float* bias_rows, float* d_norm, float* d_a_log, float* d_dt_bias, int rows,
                                int value_heads) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < value_heads * kDim) {
    float sum = 0.0f;
    for (int t = 0; t < rows; ++t) sum += dw_rows[static_cast<int64_t>(t) * value_heads * kDim + i];
    d_norm[i] = sum;
  }
  if (i < value_heads) {
    float rate = 0.0f, bias = 0.0f;
    for (int t = 0; t < rows; ++t) {
      rate += rate_rows[static_cast<int64_t>(t) * value_heads + i];
      bias += bias_rows[static_cast<int64_t>(t) * value_heads + i];
    }
    d_a_log[i] = rate;
    d_dt_bias[i] = bias;
  }
}

cudaStream_t stream() { return static_cast<cudaStream_t>(compute_stream()); }

template <typename Kernel>
void allow_shared(Kernel kernel, size_t bytes, const char* name) {
  const cudaError err = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(bytes));
  if (err != cudaSuccess) throw std::runtime_error(std::string(name) + ": the kernel's shared memory is refused");
}

}  // namespace

int64_t gated_delta_history_floats(int64_t rows, int64_t value_heads) { return value_heads * rows * kDim * kDim; }

void gated_delta_history_bf16(const uint16_t* qkv, const uint16_t* a, const uint16_t* b, int64_t gate_pitch, const float* a_log, const float* dt_bias,
                              const float* initial, float* history, int64_t rows, int64_t key_heads, int64_t value_heads) {
  if (rows == 0) return;
  const size_t smem = static_cast<size_t>(kDim * kDim + 2 * kDim + 16) * 4;
  allow_shared(history_kernel, smem, "gated_delta_history_bf16");
  history_kernel<<<static_cast<unsigned>(value_heads), kDim, smem, stream()>>>(qkv, a, b, a_log, dt_bias, initial, history, static_cast<int>(rows),
                                                                             static_cast<int>(key_heads), static_cast<int>(value_heads),
                                                                             static_cast<int>(gate_pitch == 0 ? value_heads : gate_pitch));
  check_launch("gated_delta_history_bf16");
}

namespace {
int64_t aligned(int64_t floats) { return (floats + 3) / 4 * 4; }  // every array of the scratch at 16 bytes (the staged forms' cp.async)
}  // namespace

int64_t gated_delta_backward_scratch_floats(int64_t rows, int64_t key_heads, int64_t value_heads) {
  const int64_t per_head = aligned(rows * value_heads * kDim);
  return aligned(value_heads * rows * kDim * kDim)                                 // the history
         + 2 * aligned(rows * key_heads * kDim) + 2 * aligned(rows * key_heads)    // q', k', their norms' scales
         + 2 * aligned(rows * value_heads)                                         // beta, decay
         + 6 * per_head                                                            // m, d, o, do, the columns' dbeta and de
         + 2 * aligned(rows * value_heads * kDim * kWarpsPerHead)                  // the warps' dq', dk'
         + per_head + 2 * aligned(rows * value_heads);                             // the rows' parts of the norm weight's, A_log's, dt_bias's gradients
}

namespace {

void backward_plain(const GatedDeltaBackward& p) {
  const int64_t key_dim = p.key_heads * kDim, value_dim = p.value_heads * kDim, channels = 2 * key_dim + value_dim;
  const size_t smem = static_cast<size_t>(kDim * kDim + 9 * kDim + 16) * 4;
  allow_shared(rule_backward_kernel, smem, "gated_delta_backward_bf16");
  rule_backward_kernel<<<static_cast<unsigned>(p.value_heads), kDim, smem, stream()>>>(
      p.qkv, p.a, p.b, p.z, static_cast<int>(p.z_pitch == 0 ? value_dim : p.z_pitch), static_cast<int>(p.gate_pitch == 0 ? p.value_heads : p.gate_pitch), p.a_log,
      p.dt_bias, p.norm_weight, p.history, p.initial, p.adjoint, p.d_out, p.d_q, p.d_k, p.d_v, p.d_z, p.d_b, p.d_a, p.d_norm, p.d_a_log, p.d_dt_bias,
      static_cast<int>(p.rows), static_cast<int>(p.key_heads), static_cast<int>(p.value_heads), p.norm_eps);
  check_launch("gated_delta_backward_bf16");
  const int64_t count = p.rows * channels;
  gather_kernel<<<grid_for(count), kThreads, 0, stream()>>>(p.d_q, p.d_k, p.d_v, p.d_mixed, static_cast<int>(p.key_heads), static_cast<int>(p.value_heads), count);
  check_launch("gated_delta_backward_bf16 (gather)");
}

// FRT_TRAIN_LM_DELTA_TIMING=1: every launch of the column form timed with events (the host waits after each call),
// the means printed at exit by kernel. For a bench on one device: on a profiler-less machine, what each kernel takes.
struct ColumnTimes {
  static constexpr int kKernels = 7;
  const char* names[kKernels] = {"norms", "gates", "history", "gated norm", "rule", "finish", "rows sum"};
  bool on = [] {
    const char* how = std::getenv("FRT_TRAIN_LM_DELTA_TIMING");
    return how != nullptr && std::string(how) == "1";
  }();
  cudaEvent_t ev[kKernels + 1] = {};
  double ms[kKernels] = {};
  int64_t calls = 0;
  void mark(int i) {
    if (!on) return;
    if (ev[i] == nullptr) cudaEventCreate(&ev[i]);
    cudaEventRecord(ev[i], stream());
  }
  void done() {
    if (!on) return;
    cudaEventSynchronize(ev[kKernels]);
    for (int i = 0; i < kKernels; ++i) {
      float t = 0.0f;
      cudaEventElapsedTime(&t, ev[i], ev[i + 1]);
      ms[i] += t;
    }
    ++calls;
  }
  ~ColumnTimes() {
    if (!on || calls == 0) return;
    std::fprintf(stderr, "gated delta backward, the column form, ms a call over %lld calls:", static_cast<long long>(calls));
    double total = 0.0;
    for (int i = 0; i < kKernels; ++i) {
      std::fprintf(stderr, " %s %.3f", names[i], ms[i] / static_cast<double>(calls));
      total += ms[i];
    }
    std::fprintf(stderr, "; all %.3f\n", total / static_cast<double>(calls));
  }
};
ColumnTimes& column_times() {
  static ColumnTimes t;
  return t;
}

// The staged rule's launch: chunks of FRT_TRAIN_LM_DELTA_STAGED_ROWS rows (8, the default, or 16), groups of
// `every` rows (1, 2 or 4).
template <int kRows, int kEvery>
void rule_staged_with(const GatedDeltaBackward& p, dim3 columns, const float* qn, const float* kn, const float* beta, const float* decay, const float* history,
                      const float* m, const float* d, const float* d_o, float* dq_part, float* dk_part, float* dbeta_cols, float* de_cols) {
  constexpr size_t bytes = rule_staged_bytes<kRows>();
  static unsigned devices = 0;  // (the attribute is a device's: set once on each)
  int device = 0;
  cudaGetDevice(&device);
  if (device >= 32 || !(devices >> device & 1u)) {
    allow_shared(rule_staged_kernel<kRows, kEvery>, bytes, "gated_delta_backward_bf16 (the staged rule)");
    if (device < 32) devices |= 1u << device;
  }
  rule_staged_kernel<kRows, kEvery><<<columns, kBlockColumns * kSplit, bytes, stream()>>>(p.qkv, qn, kn, beta, decay, p.initial, history, m, d, d_o, p.adjoint, p.d_mixed,
                                                                                       dq_part, dk_part, dbeta_cols, de_cols, static_cast<int>(p.rows),
                                                                                       static_cast<int>(p.key_heads), static_cast<int>(p.value_heads));
}
int staged_rows() {
  static const int rows = [] {
    const char* how = std::getenv("FRT_TRAIN_LM_DELTA_STAGED_ROWS");
    const int r = how != nullptr ? std::atoi(how) : 8;
    if (r != 8 && r != 16) throw std::runtime_error("FRT_TRAIN_LM_DELTA_STAGED_ROWS: 8 or 16");
    return r;
  }();
  return rows;
}
void rule_staged(const GatedDeltaBackward& p, dim3 columns, int every, const float* qn, const float* kn, const float* beta, const float* decay, const float* history,
                 const float* m, const float* d, const float* d_o, float* dq_part, float* dk_part, float* dbeta_cols, float* de_cols) {
  auto aligned16 = [](const void* at) { return reinterpret_cast<uintptr_t>(at) % 16 == 0; };
  if (!aligned16(p.qkv) || !aligned16(p.scratch) || (p.initial != nullptr && !aligned16(p.initial)))
    throw std::runtime_error("gated_delta_backward_bf16: the staged form takes qkv, the scratch and the initial state at 16 bytes");
  const bool wide = staged_rows() == 16;
#define FRT_RULE_STAGED(R, E) rule_staged_with<R, E>(p, columns, qn, kn, beta, decay, history, m, d, d_o, dq_part, dk_part, dbeta_cols, de_cols)
  if (every == 1) {
    wide ? FRT_RULE_STAGED(16, 1) : FRT_RULE_STAGED(8, 1);
  } else if (every == 2) {
    wide ? FRT_RULE_STAGED(16, 2) : FRT_RULE_STAGED(8, 2);
  } else if (every == 4) {
    wide ? FRT_RULE_STAGED(16, 4) : FRT_RULE_STAGED(8, 4);
  } else {
    throw std::runtime_error("gated_delta_backward_bf16: the staged form keeps every 1, 2 or 4 rows' state");
  }
#undef FRT_RULE_STAGED
}

void backward_columns(const GatedDeltaBackward& p) {
  const int rows = static_cast<int>(p.rows), KH = static_cast<int>(p.key_heads), VH = static_cast<int>(p.value_heads);
  const int key_dim = KH * kDim, value_dim = VH * kDim, channels = 2 * key_dim + value_dim;
  const int z_pitch = static_cast<int>(p.z_pitch == 0 ? value_dim : p.z_pitch), gate_pitch = static_cast<int>(p.gate_pitch == 0 ? VH : p.gate_pitch);
  if (VH % KH != 0) throw std::runtime_error("gated_delta_backward_bf16: value heads that are not a multiple of the key heads");
  float* f = p.scratch;
  auto take = [&f](int64_t floats) {  // (the layout gated_delta_backward_scratch_floats counts)
    float* at = f;
    f += aligned(floats);
    return at;
  };
  const int64_t per_head = p.rows * VH * kDim;
  float* history = take(static_cast<int64_t>(VH) * rows * kDim * kDim);
  float* qn = take(p.rows * KH * kDim);
  float* kn = take(p.rows * KH * kDim);
  float* rq = take(p.rows * KH);
  float* rk = take(p.rows * KH);
  float* beta = take(p.rows * VH);
  float* decay = take(p.rows * VH);
  float* m = take(per_head);
  float* d = take(per_head);
  float* o = take(per_head);
  float* d_o = take(per_head);
  float* dbeta_cols = take(per_head);
  float* de_cols = take(per_head);
  float* dq_part = take(per_head * kWarpsPerHead);
  float* dk_part = take(per_head * kWarpsPerHead);
  float* dw_rows = take(per_head);
  float* rate_rows = take(p.rows * VH);
  float* bias_rows = take(p.rows * VH);
  ColumnTimes& timing = column_times();  // (a call of both phases only)
  const bool timed = p.phase == 0;
  const dim3 columns(static_cast<unsigned>(VH), static_cast<unsigned>(kGroups));
  const int kept_every = p.ahead ? 1 : std::max(1, p.history_every);  // the ahead form reads every row's
  if (p.phase != 2) {
    if (timed) timing.mark(0);
    norm_rows_kernel<<<dim3(static_cast<unsigned>(rows), static_cast<unsigned>(KH)), kDim, 0, stream()>>>(p.qkv, qn, kn, rq, rk, KH, channels);
    check_launch("gated_delta_backward_bf16 (norms)");
    if (timed) timing.mark(1);
    gates_rows_kernel<<<grid_for(p.rows * VH), kThreads, 0, stream()>>>(p.a, p.b, gate_pitch, p.a_log, p.dt_bias, beta, decay, VH, p.rows * VH);
    check_launch("gated_delta_backward_bf16 (gates)");
    if (timed) timing.mark(2);
    // the staged history with a column over eight threads (FRT_TRAIN_LM_HISTORY_EIGHT=0: over four; the same bits; on
    // the A800 a call of 256 rows of a four-share layer 0.686 -> 0.643 ms)
    static const bool eight = [] {
      const char* how = std::getenv("FRT_TRAIN_LM_HISTORY_EIGHT");
      return how == nullptr || std::string(how) != "0";
    }();
    if (p.staged && eight) {
      history_eight_kernel<<<dim3(static_cast<unsigned>(VH), static_cast<unsigned>(kDim / kEightColumns)), kEightColumns * kEightThreads, 0, stream()>>>(
          p.qkv, qn, kn, beta, decay, p.initial, history, m, d, o, rows, KH, VH, kept_every);
    } else if (p.staged) {
      history_staged_kernel<<<columns, kBlockColumns * kSplit, 0, stream()>>>(p.qkv, qn, kn, beta, decay, p.initial, history, m, d, o, rows, KH, VH, kept_every);
    } else {
      history_columns_kernel<<<columns, kBlockColumns * kSplit, 0, stream()>>>(p.qkv, qn, kn, beta, decay, p.initial, history, m, d, o, rows, KH, VH, kept_every);
    }
    check_launch("gated_delta_backward_bf16 (history)");
  }
  if (p.phase == 1) return;
  if (timed) timing.mark(3);
  gate_norm_backward_kernel<<<dim3(static_cast<unsigned>(rows), static_cast<unsigned>(VH)), kDim, 0, stream()>>>(o, p.z, z_pitch, p.norm_weight, p.d_out, d_o, p.d_z,
                                                                                                                dw_rows, VH, p.norm_eps);
  check_launch("gated_delta_backward_bf16 (gated norm)");
  if (timed) timing.mark(4);
  if (p.staged) {
    rule_staged(p, columns, kept_every, qn, kn, beta, decay, history, m, d, d_o, dq_part, dk_part, dbeta_cols, de_cols);
  } else if (p.ahead) {
    rule_columns_backward_ahead_kernel<<<columns, kBlockColumns * kSplit, 0, stream()>>>(p.qkv, qn, kn, beta, decay, p.initial, history, m, d, d_o, p.adjoint,
                                                                                       p.d_mixed, dq_part, dk_part, dbeta_cols, de_cols, rows, KH, VH);
  } else {
    rule_columns_backward_kernel<<<columns, kBlockColumns * kSplit, 0, stream()>>>(p.qkv, qn, kn, beta, decay, p.initial, history, m, d, d_o, p.adjoint, p.d_mixed,
                                                                                   dq_part, dk_part, dbeta_cols, de_cols, rows, KH, VH, kept_every);
  }
  check_launch("gated_delta_backward_bf16 (rule)");
  if (timed) timing.mark(5);
  finish_rows_kernel<<<dim3(static_cast<unsigned>(rows), static_cast<unsigned>(KH)), kDim, 0, stream()>>>(
      p.qkv, rq, rk, dq_part, dk_part, dbeta_cols, de_cols, p.a, beta, decay, gate_pitch, p.a_log, p.dt_bias, p.d_mixed, p.d_b, p.d_a, rate_rows, bias_rows, KH, VH);
  check_launch("gated_delta_backward_bf16 (finish)");
  if (timed) timing.mark(6);
  rows_sum_kernel<<<(VH * kDim + kThreads - 1) / kThreads, kThreads, 0, stream()>>>(dw_rows, rate_rows, bias_rows, p.d_norm, p.d_a_log, p.d_dt_bias, rows, VH);
  check_launch("gated_delta_backward_bf16 (rows)");
  if (timed) {
    timing.mark(7);
    timing.done();
  }
}

}  // namespace

void gated_delta_backward_bf16(const GatedDeltaBackward& p) {
  if (p.rows == 0) return;
  if (p.phase < 0 || p.phase > 2) throw std::runtime_error("gated_delta_backward_bf16: phase 0, 1 or 2");
  if (p.plain) {
    if (p.phase != 0) throw std::runtime_error("gated_delta_backward_bf16: the plain form is one call");
    if (p.history == nullptr || p.d_q == nullptr || p.d_k == nullptr || p.d_v == nullptr) throw std::runtime_error("gated_delta_backward_bf16: the plain form takes a history and its scratch");
    backward_plain(p);
  } else {
    if (p.scratch == nullptr) throw std::runtime_error("gated_delta_backward_bf16: no scratch");
    backward_columns(p);
  }
}

void causal_conv_silu_backward_bf16(const CausalConvBackward& p) {
  if (p.rows == 0) return;
  const int64_t pitch = p.x_pitch == 0 ? p.channels : p.x_pitch;
  const int rows = static_cast<int>(p.rows), channels = static_cast<int>(p.channels), width = static_cast<int>(p.width);
  conv_backward_rows_kernel<<<grid_for(p.rows * p.channels), kThreads, 0, stream()>>>(p.x, pitch, p.weight, p.before, p.d_out, p.d_after, p.d_x, rows, channels, width,
                                                                                    p.rows * p.channels);
  check_launch("causal_conv_silu_backward_bf16 (rows)");
  if (p.window && width == 4) {
    constexpr int kWindowThreads = 64;  // (a share's 5120 channels over 80 blocks)
    conv_backward_weight_window_kernel<4><<<static_cast<unsigned>((p.channels + kWindowThreads - 1) / kWindowThreads), kWindowThreads, 0, stream()>>>(
        p.x, pitch, p.weight, p.before, p.d_out, p.d_weight, rows, channels);
  } else {
    conv_backward_weight_kernel<<<grid_for(p.channels * p.width), kThreads, 0, stream()>>>(p.x, pitch, p.weight, p.before, p.d_out, p.d_weight, rows, channels, width,
                                                                                          p.channels * p.width);
  }
  check_launch("causal_conv_silu_backward_bf16 (weight)");
  if (p.d_head != nullptr) {
    const int64_t count = (p.width - 1) * p.channels;
    conv_backward_head_kernel<<<grid_for(count), kThreads, 0, stream()>>>(p.x, pitch, p.weight, p.before, p.d_out, p.d_after, p.d_head, rows, channels, width, count);
    check_launch("causal_conv_silu_backward_bf16 (head)");
  }
}

}  // namespace kernels
}  // namespace flashrt_train
