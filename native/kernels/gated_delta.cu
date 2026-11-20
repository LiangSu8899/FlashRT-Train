// The token mixer of a Gated DeltaNet layer, for the rows of several sessions at once: a causal depthwise convolution
// with its carried inputs, and the gated delta rule token by token with the gated norm of its output.
//
// One form for everything. A session's rows may be a decode step (one token), the verify step of speculative decoding
// (a few tokens), or a turn's prefill (hundreds): the recurrence is run token by token in every case, so what a token
// gets depends on the session's state before the call and on the session's rows up to the token, and on nothing else.
// Not on how the rows were cut into calls, not on the other sessions of the launch. The chunked form of the rule (a
// prefill computed chunk by chunk through a triangular solve) is the same function in exact arithmetic and another one
// in fp32; it is not used here.
//
// `commit`: a call writes a session's state as it is after the session's first commit[s] rows and gives outputs for
// all of its rows. commit = rows: a decode step or a prefill. commit = 0: a verify step that leaves the state alone;
// the tokens that turn out accepted are given again at the head of the session's next call, with commit set to their
// count (the state after them is written, the outputs of the rows after them are the next step's).
//
// Arithmetic of the rule per (session, value head h; key head h / (value heads / key heads)), fp32, k and v indices
// in ascending order in every sum, a * b + c contracted nowhere (explicit fma where written):
//   q, k   bf16 rows of the convolution's output, normalized with the reference's rounding points (it normalizes in
//          the rows' own dtype): n = bf16(bf16(sum_k bf16(q[k]^2)) + 1e-6), q' = bf16(q * bf16(rsqrt(n))) *
//          head_dim^-0.5, k' likewise without the scale
//   beta   bf16(sigmoid(b));   g = -exp(A_log) * softplus(a + dt_bias), softplus the identity above 20;   e = exp(g)
//   S     <- S * e                              (S [key dim, value dim], the state)
//   m[v]   = sum_k S[k][v] k'[k]
//   d[v]   = (v[v] - m[v]) * beta
//   S     <- S + k' d^T
//   o[v]   = sum_k S[k][v] q'[k]
// then the gated norm over the value head's 128 outputs, with the reference's rounding points:
//   c = bf16(o);  n = bf16(c * rsqrt(mean c^2 + eps));  y = bf16(bf16(w * n) * silu(z))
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

constexpr int kDim = 128;        // key and value head dimension
constexpr int kConvThreads = 256;
constexpr float kL2Eps = 1e-6f;
constexpr float kSoftplusThreshold = 20.0f;

__device__ __forceinline__ float load_bf16(uint16_t v) { return __bfloat162float(__ushort_as_bfloat16(v)); }
__device__ __forceinline__ uint16_t store_bf16(float f) { return __bfloat16_as_ushort(__float2bfloat16_rn(f)); }
__device__ __forceinline__ float silu(float x) { return x / (1.0f + expf(-x)); }

void check_launch(const char* name) {
  const cudaError err = cudaGetLastError();
  if (err != cudaSuccess) throw std::runtime_error(std::string(name) + " launch failed: " + cudaGetErrorName(err));
}

// out[row, c] = bf16(silu(bf16(sum_j w[c, j] x[t - (width - 1) + j]))), x before the session's first row from its
// carried inputs. One thread per (row, channel).
__global__ void conv_rows_kernel(const uint16_t* x, const uint16_t* weight, const uint16_t* carried, const int32_t* slot,
                                 const int32_t* row_session, const int32_t* row_begin, uint16_t* out, int channels, int width,
                                 int64_t count) {
  const int64_t i = (static_cast<int64_t>(blockIdx.y) * gridDim.x + blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= count) return;
  const int64_t row = i / channels;
  const int c = static_cast<int>(i - row * channels);
  const int s = row_session[row];
  const int t = static_cast<int>(row) - row_begin[s];
  const uint16_t* carry = carried + (static_cast<int64_t>(slot[s]) * channels + c) * (width - 1);
  float acc = 0.0f;
  for (int j = 0; j < width; ++j) {
    const int at = t - (width - 1) + j;  // the session's row, or a carried input when negative
    const float v = at >= 0 ? load_bf16(x[(static_cast<int64_t>(row_begin[s]) + at) * channels + c]) : load_bf16(carry[width - 1 + at]);
    acc = __fmaf_rn(load_bf16(weight[static_cast<int64_t>(c) * width + j]), v, acc);
  }
  out[i] = store_bf16(silu(load_bf16(store_bf16(acc))));
}

// carried[slot, c, :] <- the last width - 1 of (carried[slot, c, :], x[first commit rows of the session, c]). One thread
// per (session, channel): it reads its whole old entry before writing.
__global__ void conv_carry_kernel(const uint16_t* x, uint16_t* carried, const int32_t* slot, const int32_t* row_begin,
                                  const int32_t* commit, int channels, int width, int64_t count) {
  const int64_t i = (static_cast<int64_t>(blockIdx.y) * gridDim.x + blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= count) return;
  const int s = static_cast<int>(i / channels);
  const int c = static_cast<int>(i - static_cast<int64_t>(s) * channels);
  const int n = commit[s];
  if (n <= 0) return;
  uint16_t* carry = carried + (static_cast<int64_t>(slot[s]) * channels + c) * (width - 1);
  uint16_t next[8];
  for (int j = 0; j < width - 1; ++j) {
    const int at = n - (width - 1) + j;  // index into the committed rows, or into the old entry when negative
    next[j] = at >= 0 ? x[(static_cast<int64_t>(row_begin[s]) + at) * channels + c] : carry[width - 1 + at];
  }
  for (int j = 0; j < width - 1; ++j) carry[j] = next[j];
}

// The rule written plainly, one element at a time: the reference of scan_kernel below, which computes the same
// values in the same order (tests/native/test_gated_delta compares them code for code). One block per (value head,
// session), thread v owning column v of the state. Shared memory: the state [128 keys][128 values] fp32, the
// token's q' and k' and the head's outputs.
__global__ void scan_plain_kernel(const uint16_t* qkv, const uint16_t* a, const uint16_t* b, const uint16_t* z, const float* a_log,
                            const float* dt_bias, const uint16_t* norm_weight, float* state, const int32_t* slot,
                            const int32_t* row_begin, const int32_t* commit, uint16_t* out, int key_heads, int value_heads,
                            float norm_eps) {
  extern __shared__ float smem[];
  float* S = smem;                       // [kDim][kDim], S[k * kDim + v]
  float* qs = smem + kDim * kDim;        // q', then the head's outputs for the norm
  float* ks = qs + kDim;
  float* scalars = ks + kDim;            // [0] 1/|q| * scale, [1] 1/|k|, [2] rsqrt(mean c^2 + eps)

  const int h = blockIdx.x;
  const int s = blockIdx.y;
  const int v = threadIdx.x;
  const int kh = h / (value_heads / key_heads);
  const int first = row_begin[s], rows = row_begin[s + 1] - first, keep = commit[s];
  if (rows <= 0) return;
  const int key_dim = key_heads * kDim, value_dim = value_heads * kDim;
  const int channels = 2 * key_dim + value_dim;
  float* global = state + ((static_cast<int64_t>(slot[s]) * value_heads + h) * kDim) * kDim;

  for (int k = 0; k < kDim; ++k) S[k * kDim + v] = global[k * kDim + v];
  const float w = load_bf16(norm_weight[v]);
  const float neg_rate = -expf(a_log[h]);
  const float bias = dt_bias[h];
  const float scale = rsqrtf(static_cast<float>(kDim));
  __syncthreads();

  for (int t = 0; t < rows; ++t) {
    const int64_t row = first + t;
    const uint16_t* x = qkv + row * channels;
    qs[v] = load_bf16(x[kh * kDim + v]);
    ks[v] = load_bf16(x[key_dim + kh * kDim + v]);
    const float value = load_bf16(x[2 * key_dim + h * kDim + v]);
    __syncthreads();
    if (v == 0) {
      float nq = 0.0f, nk = 0.0f;
      for (int k = 0; k < kDim; ++k) {
        nq += load_bf16(store_bf16(qs[k] * qs[k]));
        nk += load_bf16(store_bf16(ks[k] * ks[k]));
      }
      scalars[0] = load_bf16(store_bf16(rsqrtf(load_bf16(store_bf16(load_bf16(store_bf16(nq)) + kL2Eps)))));
      scalars[1] = load_bf16(store_bf16(rsqrtf(load_bf16(store_bf16(load_bf16(store_bf16(nk)) + kL2Eps)))));
    }
    __syncthreads();
    const float qv = load_bf16(store_bf16(qs[v] * scalars[0])) * scale, kv = load_bf16(store_bf16(ks[v] * scalars[1]));
    __syncthreads();
    qs[v] = qv;
    ks[v] = kv;
    const float beta = load_bf16(store_bf16(1.0f / (1.0f + expf(-load_bf16(b[row * value_heads + h])))));
    const float pre = load_bf16(a[row * value_heads + h]) + bias;
    const float decay = expf(neg_rate * (pre > kSoftplusThreshold ? pre : log1pf(expf(pre))));
    __syncthreads();

    float memory = 0.0f;
    for (int k = 0; k < kDim; ++k) {
      const float e = S[k * kDim + v] * decay;
      S[k * kDim + v] = e;
      memory = __fmaf_rn(e, ks[k], memory);
    }
    const float delta = (value - memory) * beta;
    float o = 0.0f;
    for (int k = 0; k < kDim; ++k) {
      const float e = __fmaf_rn(ks[k], delta, S[k * kDim + v]);
      S[k * kDim + v] = e;
      o = __fmaf_rn(e, qs[k], o);
    }
    const float c = load_bf16(store_bf16(o));
    __syncthreads();  // every thread is done with q'
    qs[v] = c;
    __syncthreads();
    if (v == 0) {
      float sum = 0.0f;
      for (int k = 0; k < kDim; ++k) sum = __fmaf_rn(qs[k], qs[k], sum);
      scalars[2] = rsqrtf(sum / static_cast<float>(kDim) + norm_eps);
    }
    __syncthreads();
    const float n = load_bf16(store_bf16(c * scalars[2]));
    const float gated = load_bf16(store_bf16(w * n)) * silu(load_bf16(z[row * value_dim + h * kDim + v]));
    out[row * value_dim + h * kDim + v] = store_bf16(gated);
    if (t + 1 == keep) {
      for (int k = 0; k < kDim; ++k) global[k * kDim + v] = S[k * kDim + v];
    }
    __syncthreads();
  }
}

// scan_plain_kernel with its reads issued ahead of the arithmetic. A thread's column is 128 state values that every
// row scales, reads against k', updates and reads against q': written element by element, each read waits for the
// store before it (the compiler cannot tell the state from the vectors it is read against) and the row costs 256
// read latencies. Here a run of kRun elements is read into registers first, by loads none of which waits for another,
// then computed in element order, then stored: the same values, the same order of every sum.
constexpr int kRun = 16;

__global__ void scan_kernel(const uint16_t* qkv, const uint16_t* a, const uint16_t* b, const uint16_t* z, const float* a_log,
                            const float* dt_bias, const uint16_t* norm_weight, float* state, const int32_t* slot,
                            const int32_t* row_begin, const int32_t* commit, uint16_t* out, int key_heads, int value_heads,
                            float norm_eps) {
  extern __shared__ float smem[];
  float* S = smem;                       // [kDim][kDim], S[k * kDim + v]
  float* qs = smem + kDim * kDim;        // q', then the head's outputs for the norm
  float* ks = qs + kDim;
  float* scalars = ks + kDim;            // [0] 1/|q| * scale, [1] 1/|k|, [2] rsqrt(mean c^2 + eps)

  const int h = blockIdx.x;
  const int s = blockIdx.y;
  const int v = threadIdx.x;
  const int kh = h / (value_heads / key_heads);
  const int first = row_begin[s], rows = row_begin[s + 1] - first, keep = commit[s];
  if (rows <= 0) return;
  const int key_dim = key_heads * kDim, value_dim = value_heads * kDim;
  const int channels = 2 * key_dim + value_dim;
  float* global = state + ((static_cast<int64_t>(slot[s]) * value_heads + h) * kDim) * kDim;

  for (int k0 = 0; k0 < kDim; k0 += kRun) {
    float run[kRun];
#pragma unroll
    for (int i = 0; i < kRun; ++i) run[i] = global[(k0 + i) * kDim + v];
#pragma unroll
    for (int i = 0; i < kRun; ++i) S[(k0 + i) * kDim + v] = run[i];
  }
  const float w = load_bf16(norm_weight[v]);
  const float neg_rate = -expf(a_log[h]);
  const float bias = dt_bias[h];
  const float scale = rsqrtf(static_cast<float>(kDim));
  __syncthreads();

  for (int t = 0; t < rows; ++t) {
    const int64_t row = first + t;
    const uint16_t* x = qkv + row * channels;
    qs[v] = load_bf16(x[kh * kDim + v]);
    ks[v] = load_bf16(x[key_dim + kh * kDim + v]);
    const float value = load_bf16(x[2 * key_dim + h * kDim + v]);
    const float beta = load_bf16(store_bf16(1.0f / (1.0f + expf(-load_bf16(b[row * value_heads + h])))));
    const float pre = load_bf16(a[row * value_heads + h]) + bias;
    const float decay = expf(neg_rate * (pre > kSoftplusThreshold ? pre : log1pf(expf(pre))));
    const float gate = silu(load_bf16(z[row * value_dim + h * kDim + v]));
    __syncthreads();
    if (v == 0) {
      float nq = 0.0f, nk = 0.0f;
      for (int k0 = 0; k0 < kDim; k0 += kRun) {
        float q2[kRun], k2[kRun];
#pragma unroll
        for (int i = 0; i < kRun; ++i) {
          const float qe = qs[k0 + i], ke = ks[k0 + i];
          q2[i] = load_bf16(store_bf16(qe * qe));
          k2[i] = load_bf16(store_bf16(ke * ke));
        }
#pragma unroll
        for (int i = 0; i < kRun; ++i) {
          nq += q2[i];
          nk += k2[i];
        }
      }
      scalars[0] = load_bf16(store_bf16(rsqrtf(load_bf16(store_bf16(load_bf16(store_bf16(nq)) + kL2Eps)))));
      scalars[1] = load_bf16(store_bf16(rsqrtf(load_bf16(store_bf16(load_bf16(store_bf16(nk)) + kL2Eps)))));
    }
    __syncthreads();
    const float qv = load_bf16(store_bf16(qs[v] * scalars[0])) * scale, kv = load_bf16(store_bf16(ks[v] * scalars[1]));
    __syncthreads();
    qs[v] = qv;
    ks[v] = kv;
    __syncthreads();

    float memory = 0.0f;
    for (int k0 = 0; k0 < kDim; k0 += kRun) {
      float e[kRun], kk[kRun];
#pragma unroll
      for (int i = 0; i < kRun; ++i) {
        e[i] = S[(k0 + i) * kDim + v];
        kk[i] = ks[k0 + i];
      }
#pragma unroll
      for (int i = 0; i < kRun; ++i) {
        e[i] = e[i] * decay;
        memory = __fmaf_rn(e[i], kk[i], memory);
      }
#pragma unroll
      for (int i = 0; i < kRun; ++i) S[(k0 + i) * kDim + v] = e[i];
    }
    const float delta = (value - memory) * beta;
    float o = 0.0f;
    for (int k0 = 0; k0 < kDim; k0 += kRun) {
      float e[kRun], kk[kRun], qq[kRun];
#pragma unroll
      for (int i = 0; i < kRun; ++i) {
        e[i] = S[(k0 + i) * kDim + v];
        kk[i] = ks[k0 + i];
        qq[i] = qs[k0 + i];
      }
#pragma unroll
      for (int i = 0; i < kRun; ++i) {
        e[i] = __fmaf_rn(kk[i], delta, e[i]);
        o = __fmaf_rn(e[i], qq[i], o);
      }
#pragma unroll
      for (int i = 0; i < kRun; ++i) S[(k0 + i) * kDim + v] = e[i];
    }
    const float c = load_bf16(store_bf16(o));
    __syncthreads();  // every thread is done with q'
    qs[v] = c;
    __syncthreads();
    if (v == 0) {
      float sum = 0.0f;
      for (int k0 = 0; k0 < kDim; k0 += kRun) {
        float cc[kRun];
#pragma unroll
        for (int i = 0; i < kRun; ++i) cc[i] = qs[k0 + i];
#pragma unroll
        for (int i = 0; i < kRun; ++i) sum = __fmaf_rn(cc[i], cc[i], sum);
      }
      scalars[2] = rsqrtf(sum / static_cast<float>(kDim) + norm_eps);
    }
    __syncthreads();
    const float n = load_bf16(store_bf16(c * scalars[2]));
    const float gated = load_bf16(store_bf16(w * n)) * gate;
    out[row * value_dim + h * kDim + v] = store_bf16(gated);
    if (t + 1 == keep) {
      for (int k0 = 0; k0 < kDim; k0 += kRun) {
        float run[kRun];
#pragma unroll
        for (int i = 0; i < kRun; ++i) run[i] = S[(k0 + i) * kDim + v];
#pragma unroll
        for (int i = 0; i < kRun; ++i) global[(k0 + i) * kDim + v] = run[i];
      }
    }
    __syncthreads();
  }
}

dim3 grid_for(int64_t count, int threads) {
  const int64_t blocks = (count + threads - 1) / threads;
  if (blocks <= 65535) return dim3(static_cast<unsigned>(blocks));
  return dim3(65535u, static_cast<unsigned>((blocks + 65534) / 65535));
}

}  // namespace

void causal_conv_silu_bf16(const uint16_t* x, const uint16_t* weight, uint16_t* carried, const int32_t* slot,
                           const int32_t* row_session, const int32_t* row_begin, const int32_t* commit, uint16_t* out,
                           int64_t sessions, int64_t rows, int64_t channels, int64_t width) {
  if (rows <= 0 || sessions <= 0) return;
  if (width < 2 || width > 9) throw std::runtime_error("causal_conv_silu_bf16: width must be 2..9");
  const auto stream = static_cast<cudaStream_t>(compute_stream());
  const int64_t outputs = rows * channels;
  conv_rows_kernel<<<grid_for(outputs, kConvThreads), kConvThreads, 0, stream>>>(
      x, weight, carried, slot, row_session, row_begin, out, static_cast<int>(channels), static_cast<int>(width), outputs);
  check_launch("causal_conv_silu_bf16 rows");
  const int64_t entries = sessions * channels;
  conv_carry_kernel<<<grid_for(entries, kConvThreads), kConvThreads, 0, stream>>>(
      x, carried, slot, row_begin, commit, static_cast<int>(channels), static_cast<int>(width), entries);
  check_launch("causal_conv_silu_bf16 carry");
}

void gated_delta_scan_bf16(const GatedDeltaScan& p) {
  if (p.sessions <= 0) return;
  if (p.key_heads <= 0 || p.value_heads % p.key_heads != 0) throw std::runtime_error("gated_delta_scan_bf16: value heads must be a multiple of key heads");
  if (p.head_dim != kDim) throw std::runtime_error("gated_delta_scan_bf16: head_dim must be 128");
  const size_t smem = (static_cast<size_t>(kDim) * kDim + 2 * kDim + 4) * sizeof(float);
  static bool configured[64] = {};  // the attribute belongs to a device's context: once per device
  int device = 0;
  cudaGetDevice(&device);
  if (device < 0 || device >= 64 || !configured[device]) {
    cudaError err = cudaFuncSetAttribute(scan_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem));
    if (err == cudaSuccess) err = cudaFuncSetAttribute(scan_plain_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem));
    if (err != cudaSuccess) throw std::runtime_error(std::string("gated_delta_scan_bf16: shared memory: ") + cudaGetErrorName(err));
    if (device >= 0 && device < 64) configured[device] = true;
  }
  const dim3 grid(static_cast<unsigned>(p.value_heads), static_cast<unsigned>(p.sessions));
  if (p.plain) {
    scan_plain_kernel<<<grid, kDim, smem, static_cast<cudaStream_t>(compute_stream())>>>(
        p.qkv, p.a, p.b, p.z, p.a_log, p.dt_bias, p.norm_weight, p.state, p.slot, p.row_begin, p.commit, p.out,
        static_cast<int>(p.key_heads), static_cast<int>(p.value_heads), p.norm_eps);
    check_launch("gated_delta_scan_bf16 (plain)");
    return;
  }
  scan_kernel<<<grid, kDim, smem, static_cast<cudaStream_t>(compute_stream())>>>(
      p.qkv, p.a, p.b, p.z, p.a_log, p.dt_bias, p.norm_weight, p.state, p.slot, p.row_begin, p.commit, p.out,
      static_cast<int>(p.key_heads), static_cast<int>(p.value_heads), p.norm_eps);
  check_launch("gated_delta_scan_bf16");
}

}  // namespace kernels
}  // namespace flashrt_train
