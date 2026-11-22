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

#include <cstdint>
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
    // the row's values of column i: m, d, o, c
    float m = 0.0f, o = 0.0f;
    for (int k = 0; k < kDim; ++k) {
      if (before != nullptr) m = __fmaf_rn(before[k * kDim + i] * decay, ks[k], m);
      o = __fmaf_rn(now[k * kDim + i], qs[k], o);
    }
    const float c = round_bf16(o);
    diff[i] = value - m;
    del[i] = (value - m) * beta;
    cs[i] = c;
    __syncthreads();
    if (i == 0) {
      float sum = 0.0f;
      for (int k = 0; k < kDim; ++k) sum = __fmaf_rn(cs[k], cs[k], sum);
      red[2] = rsqrtf(sum / static_cast<float>(kDim) + norm_eps);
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

void gated_delta_backward_bf16(const GatedDeltaBackward& p) {
  if (p.rows == 0) return;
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

void causal_conv_silu_backward_bf16(const CausalConvBackward& p) {
  if (p.rows == 0) return;
  const int64_t pitch = p.x_pitch == 0 ? p.channels : p.x_pitch;
  const int rows = static_cast<int>(p.rows), channels = static_cast<int>(p.channels), width = static_cast<int>(p.width);
  conv_backward_rows_kernel<<<grid_for(p.rows * p.channels), kThreads, 0, stream()>>>(p.x, pitch, p.weight, p.before, p.d_out, p.d_after, p.d_x, rows, channels, width,
                                                                                    p.rows * p.channels);
  check_launch("causal_conv_silu_backward_bf16 (rows)");
  conv_backward_weight_kernel<<<grid_for(p.channels * p.width), kThreads, 0, stream()>>>(p.x, pitch, p.weight, p.before, p.d_out, p.d_weight, rows, channels, width,
                                                                                        p.channels * p.width);
  check_launch("causal_conv_silu_backward_bf16 (weight)");
  if (p.d_head != nullptr) {
    const int64_t count = (p.width - 1) * p.channels;
    conv_backward_head_kernel<<<grid_for(count), kThreads, 0, stream()>>>(p.x, pitch, p.weight, p.before, p.d_out, p.d_after, p.d_head, rows, channels, width, count);
    check_launch("causal_conv_silu_backward_bf16 (head)");
  }
}

}  // namespace kernels
}  // namespace flashrt_train
