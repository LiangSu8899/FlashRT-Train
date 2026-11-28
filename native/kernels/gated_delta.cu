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
#include <cstdlib>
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
// history: the carried inputs, then the first apply[s] staged rows (rows of an earlier call that were kept without
// being given again). One thread per (row, channel).
__global__ void conv_rows_kernel(const uint16_t* x, const uint16_t* weight, const uint16_t* carried, const int32_t* slot,
                                 const int32_t* row_session, const int32_t* row_begin, uint16_t* out, const uint16_t* staged,
                                 const int32_t* apply, int stage_rows, int channels, int width, int pitch, int64_t count) {
  const int64_t i = (static_cast<int64_t>(blockIdx.y) * gridDim.x + blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= count) return;
  const int64_t row = i / channels;
  const int c = static_cast<int>(i - row * channels);
  const int s = row_session[row];
  const int t = static_cast<int>(row) - row_begin[s];
  const int kept = apply != nullptr ? apply[s] : 0;
  const uint16_t* carry = carried + (static_cast<int64_t>(slot[s]) * channels + c) * (width - 1);
  float acc = 0.0f;
  for (int j = 0; j < width; ++j) {
    const int at = t - (width - 1) + j;  // the session's row; when negative, a staged row (at + kept >= 0) or a carried input
    float v;
    if (at >= 0) {
      v = load_bf16(x[(static_cast<int64_t>(row_begin[s]) + at) * pitch + c]);
    } else if (at + kept >= 0) {
      v = load_bf16(staged[(static_cast<int64_t>(slot[s]) * stage_rows + at + kept) * channels + c]);
    } else {
      v = load_bf16(carry[width - 1 + at + kept]);
    }
    acc = __fmaf_rn(load_bf16(weight[static_cast<int64_t>(c) * width + j]), v, acc);
  }
  out[i] = store_bf16(silu(load_bf16(store_bf16(acc))));
}

// carried[slot, c, :] <- the last width - 1 of (carried[slot, c, :], the first apply[s] staged rows, x[first commit rows
// of the session, c]); then staged[slot, :, c] <- the session's rows after the committed ones (the first stage_rows).
// One thread per (session, channel): it reads what it needs of the old entries before writing.
__global__ void conv_carry_kernel(const uint16_t* x, uint16_t* carried, const int32_t* slot, const int32_t* row_begin,
                                  const int32_t* commit, uint16_t* staged, const int32_t* apply, int stage_rows, int channels, int width, int pitch,
                                  int64_t count) {
  const int64_t i = (static_cast<int64_t>(blockIdx.y) * gridDim.x + blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= count) return;
  const int s = static_cast<int>(i / channels);
  const int c = static_cast<int>(i - static_cast<int64_t>(s) * channels);
  const int n = commit[s], kept = apply != nullptr ? apply[s] : 0, rows = row_begin[s + 1] - row_begin[s];
  uint16_t* carry = carried + (static_cast<int64_t>(slot[s]) * channels + c) * (width - 1);
  if (n + kept > 0) {
    uint16_t next[8];
    for (int j = 0; j < width - 1; ++j) {
      const int at = kept + n - (width - 1) + j;  // index into (staged rows, committed rows), or into the old entry when negative
      if (at >= kept) {
        next[j] = x[(static_cast<int64_t>(row_begin[s]) + at - kept) * pitch + c];
      } else if (at >= 0) {
        next[j] = staged[(static_cast<int64_t>(slot[s]) * stage_rows + at) * channels + c];
      } else {
        next[j] = carry[width - 1 + at];
      }
    }
    for (int j = 0; j < width - 1; ++j) carry[j] = next[j];
  }
  if (staged != nullptr) {
    for (int u = 0; u < stage_rows && n + u < rows; ++u)
      staged[(static_cast<int64_t>(slot[s]) * stage_rows + u) * channels + c] = x[(static_cast<int64_t>(row_begin[s]) + n + u) * pitch + c];
  }
}

constexpr int kConvFew = 8;   // rows a session whose inputs a thread reads at once
constexpr int kConvTaps = 9;  // the widest filter

// The two kernels above in one pass, for calls of a few rows a session (decode and verify steps): one thread per
// (session, channel) computes the channel's outputs over the session's rows from the history as it was, then updates
// the history. The same values in the same order as the two.
__global__ void conv_session_kernel(const uint16_t* x, const uint16_t* weight, uint16_t* carried, const int32_t* slot, const int32_t* row_begin,
                                    const int32_t* commit, uint16_t* out, uint16_t* staged, const int32_t* apply, int stage_rows, int channels,
                                    int width, int pitch, int64_t count) {
  const int64_t i = (static_cast<int64_t>(blockIdx.y) * gridDim.x + blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= count) return;
  const int s = static_cast<int>(i / channels);
  const int c = static_cast<int>(i - static_cast<int64_t>(s) * channels);
  const int64_t first = row_begin[s];
  const int rows = row_begin[s + 1] - row_begin[s];
  const int n = commit[s], kept = apply != nullptr ? apply[s] : 0;
  uint16_t* carry = carried + (static_cast<int64_t>(slot[s]) * channels + c) * (width - 1);
  uint16_t* stage = staged != nullptr ? staged + static_cast<int64_t>(slot[s]) * stage_rows * channels + c : nullptr;  // row u at stage[u * channels]
  if (rows <= kConvFew) {
    // Everything the channel needs read first, by loads none of which waits for another: the weights by their
    // distance back from the output's row, the call's rows, the rows before them (staged or carried). Then the
    // sums in the same order (the farthest row first), then the stores.
    float wd[kConvTaps];
    uint16_t xr[kConvFew], before[kConvTaps - 1];  // before[m]: the row m + 1 before the call's first
#pragma unroll
    for (int d = 0; d < kConvTaps; ++d) wd[d] = d < width ? load_bf16(weight[static_cast<int64_t>(c) * width + (width - 1 - d)]) : 0.0f;
#pragma unroll
    for (int t = 0; t < kConvFew; ++t) xr[t] = t < rows ? x[(first + t) * pitch + c] : static_cast<uint16_t>(0);
#pragma unroll
    for (int m = 0; m < kConvTaps - 1; ++m) {
      const int at = kept - (m + 1);  // among the staged rows, or below them in the carried ones
      before[m] = m >= width - 1 ? static_cast<uint16_t>(0) : (at >= 0 ? stage[static_cast<int64_t>(at) * channels] : carry[width - 1 + at]);
    }
#pragma unroll
    for (int t = 0; t < kConvFew; ++t) {
      if (t >= rows) break;
      float acc = 0.0f;
#pragma unroll
      for (int d = kConvTaps - 1; d >= 0; --d) {
        if (d >= width) continue;
        const float v = load_bf16(t - d >= 0 ? xr[t - d >= 0 ? t - d : 0] : before[d - t - 1 >= 0 ? d - t - 1 : 0]);
        acc = __fmaf_rn(wd[d], v, acc);
      }
      out[(first + t) * channels + c] = store_bf16(silu(load_bf16(store_bf16(acc))));
    }
    if (n + kept > 0) {  // the rows carried from here on: the width - 1 before row n of the call
#pragma unroll
      for (int d = 1; d < kConvTaps; ++d) {
        if (d > width - 1) break;
        uint16_t value = 0;
#pragma unroll
        for (int m = 0; m <= kConvFew; ++m) {  // n == m: the row m - d of the call, or the row d - m before it
          const uint16_t here = m - d >= 0 ? xr[m - d >= 0 ? m - d : 0] : before[d - m - 1 >= 0 ? d - m - 1 : 0];
          value = n == m ? here : value;
        }
        carry[width - 1 - d] = value;
      }
    }
    if (stage != nullptr) {
#pragma unroll
      for (int t = 0; t < kConvFew; ++t)
        if (t >= n && t - n < stage_rows && t < rows) stage[static_cast<int64_t>(t - n) * channels] = xr[t];
    }
    return;
  }
  float w[9];
  for (int j = 0; j < width; ++j) w[j] = load_bf16(weight[static_cast<int64_t>(c) * width + j]);
  for (int t = 0; t < rows; ++t) {
    float acc = 0.0f;
    for (int j = 0; j < width; ++j) {
      const int at = t - (width - 1) + j;
      float v;
      if (at >= 0) {
        v = load_bf16(x[(first + at) * pitch + c]);
      } else if (at + kept >= 0) {
        v = load_bf16(stage[static_cast<int64_t>(at + kept) * channels]);
      } else {
        v = load_bf16(carry[width - 1 + at + kept]);
      }
      acc = __fmaf_rn(w[j], v, acc);
    }
    out[(first + t) * channels + c] = store_bf16(silu(load_bf16(store_bf16(acc))));
  }
  if (n + kept > 0) {
    uint16_t next[8];
    for (int j = 0; j < width - 1; ++j) {
      const int at = kept + n - (width - 1) + j;
      if (at >= kept) {
        next[j] = x[(first + at - kept) * pitch + c];
      } else if (at >= 0) {
        next[j] = stage[static_cast<int64_t>(at) * channels];
      } else {
        next[j] = carry[width - 1 + at];
      }
    }
    for (int j = 0; j < width - 1; ++j) carry[j] = next[j];
  }
  if (stage != nullptr) {
    for (int u = 0; u < stage_rows && n + u < rows; ++u) stage[static_cast<int64_t>(u) * channels] = x[(first + n + u) * pitch + c];
  }
}

// A sum over a head's 128 elements is eight partial sums, element k into sum k mod 8 in ascending k, combined in
// pairs: ((0 + 1) + (2 + 3)) + ((4 + 5) + (6 + 7)). One chain of 128 dependent operations a sum, four sums a row, is
// what a row would otherwise wait for.
// A staged row of a head: k' [128], the row's delta per column [128], its decay: what the row did to the state.
constexpr int kStageWidth = 2 * kDim + 4;

__device__ __forceinline__ float combine8(const float* p) {
  return __fadd_rn(__fadd_rn(__fadd_rn(p[0], p[1]), __fadd_rn(p[2], p[3])), __fadd_rn(__fadd_rn(p[4], p[5]), __fadd_rn(p[6], p[7])));
}

// The rule written plainly, one element at a time: the reference of scan_columns_kernel below, which computes the same
// values in the same order (tests/native/kernels/test_gated_delta compares them code for code). One block per (value head,
// session), thread v owning column v of the state. Shared memory: the state [128 keys][128 values] fp32, the
// token's q' and k' and the head's outputs.
__global__ void scan_plain_kernel(const uint16_t* qkv, const uint16_t* a, const uint16_t* b, const uint16_t* z, const float* a_log,
                            const float* dt_bias, const uint16_t* norm_weight, float* state, const int32_t* slot,
                            const int32_t* row_begin, const int32_t* commit, uint16_t* out, float* stage, const int32_t* apply,
                            int stage_rows, int key_heads, int value_heads, float norm_eps, int z_pitch, int gate_pitch) {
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
  // the staged rows kept since the last call: their updates of the state, as the rows made them
  const int kept = apply != nullptr ? apply[s] : 0;
  for (int u = 0; u < kept; ++u) {
    const float* st = stage + ((static_cast<int64_t>(slot[s]) * stage_rows + u) * value_heads + h) * kStageWidth;
    ks[v] = st[v];
    const float delta = st[kDim + v], decay = st[2 * kDim];
    __syncthreads();
    for (int k = 0; k < kDim; ++k) {
      const float e = S[k * kDim + v] * decay;
      S[k * kDim + v] = __fmaf_rn(ks[k], delta, e);
    }
    __syncthreads();
  }
  if (kept > 0 && keep == 0) {
    for (int k = 0; k < kDim; ++k) global[k * kDim + v] = S[k * kDim + v];
  }

  for (int t = 0; t < rows; ++t) {
    const int64_t row = first + t;
    const uint16_t* x = qkv + row * channels;
    qs[v] = load_bf16(x[kh * kDim + v]);
    ks[v] = load_bf16(x[key_dim + kh * kDim + v]);
    const float value = load_bf16(x[2 * key_dim + h * kDim + v]);
    __syncthreads();
    if (v == 0) {
      float pq[8] = {}, pk[8] = {};
      for (int k = 0; k < kDim; ++k) {
        pq[k & 7] = __fadd_rn(pq[k & 7], load_bf16(store_bf16(qs[k] * qs[k])));
        pk[k & 7] = __fadd_rn(pk[k & 7], load_bf16(store_bf16(ks[k] * ks[k])));
      }
      const float nq = combine8(pq), nk = combine8(pk);
      scalars[0] = load_bf16(store_bf16(rsqrtf(load_bf16(store_bf16(load_bf16(store_bf16(nq)) + kL2Eps)))));
      scalars[1] = load_bf16(store_bf16(rsqrtf(load_bf16(store_bf16(load_bf16(store_bf16(nk)) + kL2Eps)))));
    }
    __syncthreads();
    const float qv = load_bf16(store_bf16(qs[v] * scalars[0])) * scale, kv = load_bf16(store_bf16(ks[v] * scalars[1]));
    __syncthreads();
    qs[v] = qv;
    ks[v] = kv;
    const float beta = load_bf16(store_bf16(1.0f / (1.0f + expf(-load_bf16(b[row * gate_pitch + h])))));
    const float pre = load_bf16(a[row * gate_pitch + h]) + bias;
    const float decay = expf(neg_rate * (pre > kSoftplusThreshold ? pre : log1pf(expf(pre))));
    __syncthreads();

    float pm[8] = {};
    for (int k = 0; k < kDim; ++k) {
      const float e = S[k * kDim + v] * decay;
      S[k * kDim + v] = e;
      pm[k & 7] = __fmaf_rn(e, ks[k], pm[k & 7]);
    }
    const float memory = combine8(pm);
    const float delta = (value - memory) * beta;
    if (stage != nullptr && t >= keep && t - keep < stage_rows) {  // a row after the committed ones: its update, for a later call to apply
      float* st = stage + ((static_cast<int64_t>(slot[s]) * stage_rows + (t - keep)) * value_heads + h) * kStageWidth;
      st[v] = kv;
      st[kDim + v] = delta;
      if (v == 0) st[2 * kDim] = decay;
    }
    float po[8] = {};
    for (int k = 0; k < kDim; ++k) {
      const float e = __fmaf_rn(ks[k], delta, S[k * kDim + v]);
      S[k * kDim + v] = e;
      po[k & 7] = __fmaf_rn(e, qs[k], po[k & 7]);
    }
    const float o = combine8(po);
    const float c = load_bf16(store_bf16(o));
    __syncthreads();  // every thread is done with q'
    qs[v] = c;
    __syncthreads();
    if (v == 0) {
      float ps[8] = {};
      for (int k = 0; k < kDim; ++k) ps[k & 7] = __fmaf_rn(qs[k], qs[k], ps[k & 7]);
      scalars[2] = rsqrtf(combine8(ps) / static_cast<float>(kDim) + norm_eps);
    }
    __syncthreads();
    const float n = load_bf16(store_bf16(c * scalars[2]));
    const float gated = load_bf16(store_bf16(w * n)) * silu(load_bf16(z[row * z_pitch + h * kDim + v]));
    out[row * value_dim + h * kDim + v] = store_bf16(gated);
    if (t + 1 == keep) {
      for (int k = 0; k < kDim; ++k) global[k * kDim + v] = S[k * kDim + v];
    }
    __syncthreads();
  }
}

// The same rule with the state in registers and the rows taken four at a time. A column of the state is split over
// four threads (thread j of the column holds its elements k = 4i + j, 32 of them, for the whole call), so a row no
// longer goes through shared memory element by element: a thread scales its 32 values, takes their products with k',
// and after the column's delta is known updates them and takes their products with q'. The sums are the same eight
// partial sums in the same order (element k in sum k mod 8, ascending: thread j carries sums j and j + 4), combined
// in the same pairs after the four threads of the column have exchanged theirs.
// What a row needs that does not depend on the state (its q' and k', its decay and beta) is computed for four rows
// together before the columns go through them, and what follows from a row's outputs (the head's norm, the gate)
// after: between the two a column meets no barrier, its four threads sit in one warp. Every element sees the same
// operations in the same order as in scan_plain_kernel.
// The columns of the state do not meet in the rule (only the head's norm of a row's outputs reads them all), so a
// head's columns may also go over kParts blocks, kDim / kParts columns each: every block prepares the rows' q', k',
// beta and decay itself (the same operations), takes its columns through the rows and writes their outputs c, and
// scan_gate_kernel makes the head's norm and the gate after. A session of many rows alone on a large device keeps
// one block per head on few of its multiprocessors; over several blocks its columns run side by side. Over several
// blocks the rows are also prepared kRows at a time (each row's operations its own: what changes is how many rows
// share the barriers and the loads' wait), their values then in shared memory.
constexpr int kSplit = 4;                 // threads of a column
constexpr int kOwn = kDim / kSplit;       // state values of a thread
constexpr int kColumnRun = 8;             // values whose operands are read together
constexpr int kAhead = 4;                 // rows prepared together with one block a head: kAhead * kDim threads, one per (row, element)
constexpr int kColumnThreads = kSplit * kDim;
// the shared memory of kRows rows prepared together (and, beyond kAhead of them, the rows' values there too)
constexpr size_t column_shared(int rows) {
  return (4 * rows * kDim + rows * 16 + rows * 4 + rows * 2 + (rows > kAhead ? rows * kDim : 0)) * sizeof(float);
}
constexpr int64_t kPartsRows = 16;        // rows a session from which a head's columns may go over several blocks
constexpr int kPartsAhead = 32;           // and the rows prepared together then (the A800's fastest, p290)
constexpr int kPartsColumn = 8;           // and a column's threads

__device__ __forceinline__ float combine_column(float low, float high, int lane0) {
  float p[8];
#pragma unroll
  for (int m = 0; m < kSplit; ++m) {
    p[m] = __shfl_sync(0xffffffffu, low, lane0 + m);
    p[kSplit + m] = __shfl_sync(0xffffffffu, high, lane0 + m);
  }
  return combine8(p);
}

__device__ __forceinline__ float combine_column8(float sum, int lane0) {
  float p[8];
#pragma unroll
  for (int m = 0; m < 8; ++m) p[m] = __shfl_sync(0xffffffffu, sum, lane0 + m);
  return combine8(p);
}

template <int kParts, int kRows, int kCol>
__global__ void __launch_bounds__(kCol * kDim / kParts) scan_columns_kernel(
    const uint16_t* qkv, const uint16_t* a, const uint16_t* b, const uint16_t* z, const float* a_log, const float* dt_bias,
    const uint16_t* norm_weight, float* state, const int32_t* slot, const int32_t* row_begin, const int32_t* commit, uint16_t* out,
    float* stage, const int32_t* apply, int stage_rows, int key_heads, int value_heads, float norm_eps, int z_pitch, int gate_pitch, int only) {
  extern __shared__ float smem[];
  float* qs = smem;                       // [kRows][kDim]: a row's q, then q'
  float* ks = qs + kRows * kDim;         // [kRows][kDim]: a row's k, then k' (a staged row's k' while those are applied)
  float* sq = ks + kRows * kDim;         // [kRows][kDim]: the rounded squares of q, then the row's outputs for the norm
  float* sk = sq + kRows * kDim;         // [kRows][kDim]: the rounded squares of k
  float* lanes = sk + kRows * kDim;      // [kRows][2][8]: the eight partial sums of each
  float* scalars = lanes + kRows * 16;   // [kRows][4]: 1/|q| * scale, 1/|k|, rsqrt(mean c^2 + eps)
  float* gates = scalars + kRows * 4;    // [kRows][2]: beta, decay
  float* vs = gates + kRows * 2;          // [kRows][kDim]: the rows' values (beyond kAhead rows)

  constexpr int kThreads = kCol * kDim / kParts, kOwnT = kDim / kCol;
  const int h = blockIdx.x;
  const int s = blockIdx.y;
  const int tid = threadIdx.x;
  const int v = blockIdx.z * (kDim / kParts) + tid / kCol, j = tid % kCol;  // in a column's pass: the column, the thread's place in it
  const bool lead = j == 0;                      // the column's thread for what a column does once
  const int lane0 = (tid & 31) & ~(kCol - 1);
  const int kh = h / (value_heads / key_heads);
  const int first = row_begin[s], rows = row_begin[s + 1] - first, keep = commit[s];
  if (rows <= 0) return;
  const int key_dim = key_heads * kDim, value_dim = value_heads * kDim;
  const int channels = 2 * key_dim + value_dim;
  float* global = state + ((static_cast<int64_t>(slot[s]) * value_heads + h) * kDim) * kDim;

  float e[kOwnT];
#pragma unroll
  for (int i = 0; i < kOwnT; ++i) e[i] = global[(kCol * i + j) * kDim + v];
  const float neg_rate = -expf(a_log[h]);
  const float bias = dt_bias[h];
  const float scale = rsqrtf(static_cast<float>(kDim));
  // the staged rows kept since the last call: their updates of the state, as the rows made them
  // (only: 0 the staged rows and the call's rows; 1 the staged rows alone, the state after them written; 2 the call's
  // rows alone, the staged rows already applied)
  const int kept = apply != nullptr && only != 2 ? apply[s] : 0;
  for (int u0 = 0; u0 < kept; u0 += kRows) {
    const int n = min(kRows, kept - u0);
    const float* st0 = stage + ((static_cast<int64_t>(slot[s]) * stage_rows + u0) * value_heads + h) * kStageWidth;
    const int64_t pitch = static_cast<int64_t>(value_heads) * kStageWidth;  // from a staged row of the head to the next
    for (int at = tid; at < kRows * kDim; at += kThreads) {  // (row of the group, element)
      const int pr = at / kDim, pv = at % kDim;
      if (pr < n) ks[pr * kDim + pv] = st0[pr * pitch + pv];
    }
    float delta[kRows], decay[kRows];
#pragma unroll
    for (int u = 0; u < kRows; ++u) {
      delta[u] = u < n ? st0[u * pitch + kDim + v] : 0.0f;
      decay[u] = u < n ? st0[u * pitch + 2 * kDim] : 0.0f;
    }
    __syncthreads();
    for (int u = 0; u < n; ++u) {
#pragma unroll
      for (int i0 = 0; i0 < kOwnT; i0 += kColumnRun) {
        float kk[kColumnRun];
#pragma unroll
        for (int i = 0; i < kColumnRun; ++i) kk[i] = ks[u * kDim + kCol * (i0 + i) + j];
#pragma unroll
        for (int i = 0; i < kColumnRun; ++i) {
          e[i0 + i] = __fmul_rn(e[i0 + i], decay[u]);
          e[i0 + i] = __fmaf_rn(kk[i], delta[u], e[i0 + i]);
        }
      }
    }
    __syncthreads();
  }
  if (kept > 0 && (keep == 0 || only == 1)) {
#pragma unroll
    for (int i = 0; i < kOwnT; ++i) global[(kCol * i + j) * kDim + v] = e[i];
  }
  if (only == 1) return;

  for (int t0 = 0; t0 < rows; t0 += kRows) {
    const int n = min(kRows, rows - t0);
    // ---- the group's rows, each by its own threads: q and k, their squares, the row's beta and decay
    for (int at = tid; at < kRows * kDim; at += kThreads) {
      const int pr = at / kDim, pv = at % kDim;
      if (pr < n) {
        const int64_t row = first + t0 + pr;
        const uint16_t* x = qkv + row * channels;
        const float q_in = load_bf16(x[kh * kDim + pv]), k_in = load_bf16(x[key_dim + kh * kDim + pv]);
        qs[pr * kDim + pv] = q_in;
        ks[pr * kDim + pv] = k_in;
        sq[pr * kDim + pv] = load_bf16(store_bf16(q_in * q_in));
        sk[pr * kDim + pv] = load_bf16(store_bf16(k_in * k_in));
        if (kRows > kAhead) vs[pr * kDim + pv] = load_bf16(x[2 * key_dim + h * kDim + pv]);
      }
    }
    if (tid < n) {
      const int64_t row = first + t0 + tid;
      const float pre = load_bf16(a[row * gate_pitch + h]) + bias;
      gates[tid * 2] = load_bf16(store_bf16(1.0f / (1.0f + expf(-load_bf16(b[row * gate_pitch + h])))));
      gates[tid * 2 + 1] = expf(neg_rate * (pre > kSoftplusThreshold ? pre : log1pf(expf(pre))));
    }
    float value[kRows > kAhead ? 1 : kRows];
    if (kRows <= kAhead) {
#pragma unroll
      for (int r = 0; r < kRows; ++r)
        value[r] = r < n ? load_bf16(qkv[(first + t0 + r) * static_cast<int64_t>(channels) + 2 * key_dim + h * kDim + v]) : 0.0f;
    }
    __syncthreads();
    // the two norms: eight threads a partial sum each (element k in sum k mod 8, ascending), one thread the pairs
    for (int at = tid; at < 8 * n; at += kThreads) {
      const int r = at / 8, m = at % 8;
      float q2[kDim / 8], k2[kDim / 8];
#pragma unroll
      for (int i = 0; i < kDim / 8; ++i) {
        q2[i] = sq[r * kDim + m + 8 * i];
        k2[i] = sk[r * kDim + m + 8 * i];
      }
      float sum_q = 0.0f, sum_k = 0.0f;
#pragma unroll
      for (int i = 0; i < kDim / 8; ++i) {
        sum_q = __fadd_rn(sum_q, q2[i]);
        sum_k = __fadd_rn(sum_k, k2[i]);
      }
      lanes[r * 16 + m] = sum_q;
      lanes[r * 16 + 8 + m] = sum_k;
    }
    __syncthreads();
    if (tid < n) {
      const float nq = combine8(lanes + tid * 16), nk = combine8(lanes + tid * 16 + 8);
      scalars[tid * 4] = load_bf16(store_bf16(rsqrtf(load_bf16(store_bf16(load_bf16(store_bf16(nq)) + kL2Eps)))));
      scalars[tid * 4 + 1] = load_bf16(store_bf16(rsqrtf(load_bf16(store_bf16(load_bf16(store_bf16(nk)) + kL2Eps)))));
    }
    __syncthreads();
    for (int at = tid; at < kRows * kDim; at += kThreads) {
      const int pr = at / kDim, pv = at % kDim;
      if (pr < n) {
        const float qv = load_bf16(store_bf16(qs[pr * kDim + pv] * scalars[pr * 4])) * scale;
        const float kv = load_bf16(store_bf16(ks[pr * kDim + pv] * scalars[pr * 4 + 1]));
        qs[pr * kDim + pv] = qv;
        ks[pr * kDim + pv] = kv;
      }
    }
    __syncthreads();

    // ---- the columns through the group's rows: no barrier, a column's four threads are in one warp
    for (int r = 0; r < n; ++r) {
      const int t = t0 + r;
      const float beta = gates[r * 2], decay = gates[r * 2 + 1];
      const float* kr = ks + r * kDim;
      const float* qr = qs + r * kDim;
      float low = 0.0f, high = 0.0f;
#pragma unroll
      for (int i0 = 0; i0 < kOwnT; i0 += kColumnRun) {
        float kk[kColumnRun];
#pragma unroll
        for (int i = 0; i < kColumnRun; ++i) kk[i] = kr[kCol * (i0 + i) + j];
#pragma unroll
        for (int i = 0; i < kColumnRun; i += 2) {
          e[i0 + i] = __fmul_rn(e[i0 + i], decay);
          e[i0 + i + 1] = __fmul_rn(e[i0 + i + 1], decay);
          if (kCol == kSplit) {  // element 4 i + j: the thread's sums j and j + 4 in turn
            low = __fmaf_rn(e[i0 + i], kk[i], low);
            high = __fmaf_rn(e[i0 + i + 1], kk[i + 1], high);
          } else {  // element 8 i + j: the thread's sum j
            low = __fmaf_rn(e[i0 + i], kk[i], low);
            low = __fmaf_rn(e[i0 + i + 1], kk[i + 1], low);
          }
        }
      }
      const float memory = kCol == kSplit ? combine_column(low, high, lane0) : combine_column8(low, lane0);
      const float delta = ((kRows > kAhead ? vs[r * kDim + v] : value[r]) - memory) * beta;
      if (lead && stage != nullptr && t >= keep && t - keep < stage_rows) {  // a row after the committed ones: its update, for a later call to apply
        float* st = stage + ((static_cast<int64_t>(slot[s]) * stage_rows + (t - keep)) * value_heads + h) * kStageWidth;
        st[v] = kr[v];
        st[kDim + v] = delta;
        if (v == 0) st[2 * kDim] = decay;
      }
      low = 0.0f;
      high = 0.0f;
#pragma unroll
      for (int i0 = 0; i0 < kOwnT; i0 += kColumnRun) {
        float kk[kColumnRun], qq[kColumnRun];
#pragma unroll
        for (int i = 0; i < kColumnRun; ++i) {
          kk[i] = kr[kCol * (i0 + i) + j];
          qq[i] = qr[kCol * (i0 + i) + j];
        }
#pragma unroll
        for (int i = 0; i < kColumnRun; i += 2) {
          e[i0 + i] = __fmaf_rn(kk[i], delta, e[i0 + i]);
          e[i0 + i + 1] = __fmaf_rn(kk[i + 1], delta, e[i0 + i + 1]);
          if (kCol == kSplit) {
            low = __fmaf_rn(e[i0 + i], qq[i], low);
            high = __fmaf_rn(e[i0 + i + 1], qq[i + 1], high);
          } else {
            low = __fmaf_rn(e[i0 + i], qq[i], low);
            low = __fmaf_rn(e[i0 + i + 1], qq[i + 1], low);
          }
        }
      }
      const float o = kCol == kSplit ? combine_column(low, high, lane0) : combine_column8(low, lane0);
      if (kParts == 1) {
        if (lead) sq[r * kDim + v] = load_bf16(store_bf16(o));  // the squares of q are done with: the row's outputs
      } else if (lead) {
        out[(first + t) * static_cast<int64_t>(value_dim) + h * kDim + v] = store_bf16(o);  // c, for scan_gate_kernel
      }
      if (t + 1 == keep) {
#pragma unroll
        for (int i = 0; i < kOwnT; ++i) global[(kCol * i + j) * kDim + v] = e[i];
      }
    }
    __syncthreads();
    if (kParts > 1) continue;

    // ---- the group's outputs, each row by its own threads: the head's norm and the gate
    if (tid < 8 * n) {
      const int r = tid / 8, m = tid % 8;
      float cc[kDim / 8];
#pragma unroll
      for (int i = 0; i < kDim / 8; ++i) cc[i] = sq[r * kDim + m + 8 * i];
      float sum = 0.0f;
#pragma unroll
      for (int i = 0; i < kDim / 8; ++i) sum = __fmaf_rn(cc[i], cc[i], sum);
      lanes[r * 16 + m] = sum;
    }
    __syncthreads();
    if (tid < n) scalars[tid * 4 + 2] = rsqrtf(combine8(lanes + tid * 16) / static_cast<float>(kDim) + norm_eps);
    __syncthreads();
    for (int at = tid; at < kRows * kDim; at += kThreads) {
      const int pr = at / kDim, pv = at % kDim;
      if (pr < n) {
        const int64_t row = first + t0 + pr;
        const float gate = silu(load_bf16(z[row * z_pitch + h * kDim + pv]));
        const float c = sq[pr * kDim + pv];
        const float nrm = load_bf16(store_bf16(c * scalars[pr * 4 + 2]));
        const float gated = load_bf16(store_bf16(load_bf16(norm_weight[pv]) * nrm)) * gate;
        out[row * value_dim + h * kDim + pv] = store_bf16(gated);
      }
    }
    __syncthreads();
  }
}

// The head's norm and the gate of the rule's outputs c (bf16 codes in out, written by scan_columns_kernel over
// several blocks a head), in place: the operations of scan_columns_kernel's own, in the same order. A block per
// (row, value head), thread pv its element.
__global__ void __launch_bounds__(kDim) scan_gate_kernel(const uint16_t* z, const uint16_t* norm_weight, uint16_t* out, int value_heads,
                                                         float norm_eps, int z_pitch) {
  __shared__ float cs[kDim];
  __shared__ float lanes[8];
  __shared__ float scalar;
  const int h = static_cast<int>(blockIdx.x % static_cast<unsigned>(value_heads));
  const int64_t row = blockIdx.x / static_cast<unsigned>(value_heads);
  const int pv = threadIdx.x;
  uint16_t* o = out + row * static_cast<int64_t>(value_heads) * kDim + h * kDim;
  const float c = load_bf16(o[pv]);
  cs[pv] = c;
  __syncthreads();
  if (pv < 8) {
    float cc[kDim / 8];
#pragma unroll
    for (int i = 0; i < kDim / 8; ++i) cc[i] = cs[pv + 8 * i];
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < kDim / 8; ++i) sum = __fmaf_rn(cc[i], cc[i], sum);
    lanes[pv] = sum;
  }
  __syncthreads();
  if (pv == 0) scalar = rsqrtf(combine8(lanes) / static_cast<float>(kDim) + norm_eps);
  __syncthreads();
  const float gate = silu(load_bf16(z[row * z_pitch + h * kDim + pv]));
  const float nrm = load_bf16(store_bf16(c * scalar));
  const float gated = load_bf16(store_bf16(load_bf16(norm_weight[pv]) * nrm)) * gate;
  o[pv] = store_bf16(gated);
}

dim3 grid_for(int64_t count, int threads) {
  const int64_t blocks = (count + threads - 1) / threads;
  if (blocks <= 65535) return dim3(static_cast<unsigned>(blocks));
  return dim3(65535u, static_cast<unsigned>((blocks + 65534) / 65535));
}

}  // namespace

void causal_conv_silu_bf16(const CausalConv& p) {
  if (p.rows <= 0 || p.sessions <= 0) return;
  if (p.width < 2 || p.width > 9) throw std::runtime_error("causal_conv_silu_bf16: width must be 2..9");
  if ((p.apply != nullptr || p.stage_rows > 0) && p.staged == nullptr) throw std::runtime_error("causal_conv_silu_bf16: staged rows without their buffer");
  const auto stream = static_cast<cudaStream_t>(compute_stream());
  const int64_t outputs = p.rows * p.channels;
  const int pitch = static_cast<int>(p.x_pitch > 0 ? p.x_pitch : p.channels);
  if (p.rows <= 8 * p.sessions) {  // a few rows a session: one kernel
    const int64_t entries = p.sessions * p.channels;
    conv_session_kernel<<<grid_for(entries, kConvThreads), kConvThreads, 0, stream>>>(
        p.x, p.weight, p.carried, p.slot, p.row_begin, p.commit, p.out, p.staged, p.apply, static_cast<int>(p.stage_rows), static_cast<int>(p.channels),
        static_cast<int>(p.width), pitch, entries);
    check_launch("causal_conv_silu_bf16 sessions");
    return;
  }
  conv_rows_kernel<<<grid_for(outputs, kConvThreads), kConvThreads, 0, stream>>>(
      p.x, p.weight, p.carried, p.slot, p.row_session, p.row_begin, p.out, p.staged, p.apply, static_cast<int>(p.stage_rows),
      static_cast<int>(p.channels), static_cast<int>(p.width), pitch, outputs);
  check_launch("causal_conv_silu_bf16 rows");
  const int64_t entries = p.sessions * p.channels;
  conv_carry_kernel<<<grid_for(entries, kConvThreads), kConvThreads, 0, stream>>>(
      p.x, p.carried, p.slot, p.row_begin, p.commit, p.staged, p.apply, static_cast<int>(p.stage_rows), static_cast<int>(p.channels),
      static_cast<int>(p.width), pitch, entries);
  check_launch("causal_conv_silu_bf16 carry");
}

void causal_conv_silu_bf16(const uint16_t* x, const uint16_t* weight, uint16_t* carried, const int32_t* slot,
                           const int32_t* row_session, const int32_t* row_begin, const int32_t* commit, uint16_t* out,
                           int64_t sessions, int64_t rows, int64_t channels, int64_t width) {
  CausalConv p;
  p.x = x;
  p.weight = weight;
  p.carried = carried;
  p.slot = slot;
  p.row_session = row_session;
  p.row_begin = row_begin;
  p.commit = commit;
  p.out = out;
  p.sessions = sessions;
  p.rows = rows;
  p.channels = channels;
  p.width = width;
  causal_conv_silu_bf16(p);
}

int64_t gated_delta_stage_floats(int64_t slots, int64_t stage_rows, int64_t value_heads) { return slots * stage_rows * value_heads * kStageWidth; }

void gated_delta_scan_bf16(const GatedDeltaScan& p) {
  if (p.sessions <= 0) return;
  if (p.key_heads <= 0 || p.value_heads % p.key_heads != 0) throw std::runtime_error("gated_delta_scan_bf16: value heads must be a multiple of key heads");
  if (p.head_dim != kDim) throw std::runtime_error("gated_delta_scan_bf16: head_dim must be 128");
  if ((p.apply != nullptr || p.stage_rows > 0) && p.stage == nullptr) throw std::runtime_error("gated_delta_scan_bf16: staged rows without their buffer");
  const size_t smem = (static_cast<size_t>(kDim) * kDim + 4 * kDim + 4 + 16) * sizeof(float);
  static bool configured[64] = {};  // the attribute belongs to a device's context: once per device
  int device = 0;
  cudaGetDevice(&device);
  if (device < 0 || device >= 64 || !configured[device]) {
    const cudaError err = cudaFuncSetAttribute(scan_plain_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem));
    if (err != cudaSuccess) throw std::runtime_error(std::string("gated_delta_scan_bf16: shared memory: ") + cudaGetErrorName(err));
    if (device >= 0 && device < 64) configured[device] = true;
  }
  const dim3 grid(static_cast<unsigned>(p.value_heads), static_cast<unsigned>(p.sessions));
  const int z_pitch = static_cast<int>(p.z_pitch > 0 ? p.z_pitch : p.value_heads * kDim);
  const int gate_pitch = static_cast<int>(p.gate_pitch > 0 ? p.gate_pitch : p.value_heads);
  if (p.plain) {
    scan_plain_kernel<<<grid, kDim, smem, static_cast<cudaStream_t>(compute_stream())>>>(
        p.qkv, p.a, p.b, p.z, p.a_log, p.dt_bias, p.norm_weight, p.state, p.slot, p.row_begin, p.commit, p.out, p.stage, p.apply,
        static_cast<int>(p.stage_rows), static_cast<int>(p.key_heads), static_cast<int>(p.value_heads), p.norm_eps, z_pitch, gate_pitch);
    check_launch("gated_delta_scan_bf16 (plain)");
    return;
  }
  // a head's columns over several blocks when the launch's blocks would leave most of the multiprocessors idle (a
  // session of many rows): the most that keep a block a multiprocessor; FRT_TRAIN_LM_SCAN_PARTS fixes the count
  // (1, 2, 4 or 8) where the rows are known
  int parts = p.column_parts;
  if (parts == 0 && p.rows > 0) {
    if (const char* fixed = std::getenv("FRT_TRAIN_LM_SCAN_PARTS")) parts = std::atoi(fixed);
  }
  if (parts == 0 && p.rows >= kPartsRows * p.sessions) {
    static int sms[64] = {};
    if (device >= 0 && device < 64 && sms[device] == 0) cudaDeviceGetAttribute(&sms[device], cudaDevAttrMultiProcessorCount, device);
    const int64_t blocks = p.value_heads * p.sessions, count = device >= 0 && device < 64 ? sms[device] : 0;
    parts = 1;
    while (parts < 8 && blocks * parts * 2 <= count) parts *= 2;  // (no more blocks than multiprocessors)
  }
  if (parts <= 0 || p.rows <= 0) parts = 1;
  if (parts != 1 && parts != 2 && parts != 4 && parts != 8) throw std::runtime_error("gated_delta_scan_bf16: the columns' blocks must be 1, 2, 4 or 8");
  // over several blocks, the rows prepared together (FRT_TRAIN_LM_SCAN_AHEAD: 4, 16 or 32; default 32)
  int ahead = kAhead;
  if (parts > 1) {
    ahead = kPartsAhead;
    if (const char* fixed = std::getenv("FRT_TRAIN_LM_SCAN_AHEAD")) ahead = std::atoi(fixed);
    if (ahead != 4 && ahead != 16 && ahead != 32) throw std::runtime_error("gated_delta_scan_bf16: the rows prepared together must be 4, 16 or 32");
  }
  // over several blocks, a column's threads (FRT_TRAIN_LM_SCAN_COLUMN: 4, or 8, the default, thread j then holding the
  // elements k = 8 i + j and the sum j alone; the same sums in the same order)
  int column = kSplit;
  if (parts > 1) {
    column = kPartsColumn;
    if (const char* fixed = std::getenv("FRT_TRAIN_LM_SCAN_COLUMN")) column = std::atoi(fixed);
    if (column != 4 && column != 8) throw std::runtime_error("gated_delta_scan_bf16: a column's threads must be 4 or 8");
  }
  const auto stream = static_cast<cudaStream_t>(compute_stream());
  const dim3 split(grid.x, grid.y, static_cast<unsigned>(parts));
  static bool wide[64] = {};  // (the shared memory beyond 48 KiB, once per device)
  auto launch = [&](auto kernel, int threads, int rows) {
    const size_t bytes = column_shared(rows);
    if (bytes > 48 * 1024 && device >= 0 && device < 64 && !wide[device]) {
      for (auto k : {scan_columns_kernel<2, 32, kSplit>, scan_columns_kernel<4, 32, kSplit>, scan_columns_kernel<8, 32, kSplit>, scan_columns_kernel<2, 32, 8>,
                     scan_columns_kernel<4, 32, 8>, scan_columns_kernel<8, 32, 8>}) {
        const cudaError err = cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(column_shared(32)));
        if (err != cudaSuccess) throw std::runtime_error(std::string("gated_delta_scan_bf16: shared memory: ") + cudaGetErrorName(err));
      }
      wide[device] = true;
    }
    // over several blocks a head, the staged rows are applied by a launch of their own: a block of the call writes
    // the staged rows after its committed ones into the places another block of the head would read them from
    const bool apart = parts > 1 && p.apply != nullptr;
    if (apart)
      kernel<<<split, threads, bytes, stream>>>(p.qkv, p.a, p.b, p.z, p.a_log, p.dt_bias, p.norm_weight, p.state, p.slot, p.row_begin, p.commit, p.out,
                                                 p.stage, p.apply, static_cast<int>(p.stage_rows), static_cast<int>(p.key_heads),
                                                 static_cast<int>(p.value_heads), p.norm_eps, z_pitch, gate_pitch, 1);
    kernel<<<split, threads, bytes, stream>>>(p.qkv, p.a, p.b, p.z, p.a_log, p.dt_bias, p.norm_weight, p.state, p.slot, p.row_begin, p.commit, p.out,
                                               p.stage, p.apply, static_cast<int>(p.stage_rows), static_cast<int>(p.key_heads),
                                               static_cast<int>(p.value_heads), p.norm_eps, z_pitch, gate_pitch, apart ? 2 : 0);
  };
  if (parts == 1) launch(scan_columns_kernel<1, kAhead, kSplit>, kColumnThreads, kAhead);
#define FRT_SCAN_SPLIT(P, A, C) \
  if (parts == P && ahead == A && column == C) launch(scan_columns_kernel<P, A, C>, C * kDim / P, A);
  FRT_SCAN_SPLIT(2, 4, 4) FRT_SCAN_SPLIT(2, 16, 4) FRT_SCAN_SPLIT(2, 32, 4) FRT_SCAN_SPLIT(4, 4, 4) FRT_SCAN_SPLIT(4, 16, 4) FRT_SCAN_SPLIT(4, 32, 4)
  FRT_SCAN_SPLIT(8, 4, 4) FRT_SCAN_SPLIT(8, 16, 4) FRT_SCAN_SPLIT(8, 32, 4)
  FRT_SCAN_SPLIT(2, 4, 8) FRT_SCAN_SPLIT(2, 16, 8) FRT_SCAN_SPLIT(2, 32, 8) FRT_SCAN_SPLIT(4, 4, 8) FRT_SCAN_SPLIT(4, 16, 8) FRT_SCAN_SPLIT(4, 32, 8)
  FRT_SCAN_SPLIT(8, 4, 8) FRT_SCAN_SPLIT(8, 16, 8) FRT_SCAN_SPLIT(8, 32, 8)
#undef FRT_SCAN_SPLIT
  check_launch("gated_delta_scan_bf16");
  if (parts > 1) {
    scan_gate_kernel<<<static_cast<unsigned>(p.rows * p.value_heads), kDim, 0, stream>>>(p.z, p.norm_weight, p.out, static_cast<int>(p.value_heads), p.norm_eps,
                                                                                       z_pitch);
    check_launch("gated_delta_scan_bf16 gate");
  }
}

}  // namespace kernels
}  // namespace flashrt_train
