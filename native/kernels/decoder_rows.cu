// Row-wise bf16 operations of a decoder layer that have the host's rounding points and no kernel yet: the partial
// rotary embedding with per-row tables, and the output gate.
#include "kernels/kernels.h"

#include <cuda_bf16.h>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

#include "core/cuda_buffer.h"

namespace flashrt_train {
namespace kernels {
namespace {

constexpr int kThreads = 256;

__device__ __forceinline__ float load_bf16(uint16_t v) { return __bfloat162float(__ushort_as_bfloat16(v)); }
__device__ __forceinline__ uint16_t store_bf16(float f) { return __bfloat16_as_ushort(__float2bfloat16_rn(f)); }
__device__ __forceinline__ float round_bf16(float f) { return load_bf16(store_bf16(f)); }

void check_launch(const char* name) {
  const cudaError err = cudaGetLastError();
  if (err != cudaSuccess) throw std::runtime_error(std::string(name) + " launch failed: " + cudaGetErrorName(err));
}

dim3 grid_for(int64_t count) {
  const int64_t blocks = (count + kThreads - 1) / kThreads;
  if (blocks <= 65535) return dim3(static_cast<unsigned>(blocks));
  return dim3(65535u, static_cast<unsigned>((blocks + 65534) / 65535));
}

// One thread per (row, head, pair): the pair (i, i + rot / 2) of the head's first `rot` elements.
__global__ void rotary_kernel(uint16_t* x, const uint16_t* cos_table, const uint16_t* sin_table, int heads, int head_dim, int rot,
                              int64_t count) {
  const int64_t i = (static_cast<int64_t>(blockIdx.y) * gridDim.x + blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= count) return;
  const int half = rot / 2;
  const int pair = static_cast<int>(i % half);
  const int64_t vec = i / half;  // row * heads + head
  const int64_t row = vec / heads;
  uint16_t* v = x + vec * head_dim;
  const float a = load_bf16(v[pair]), b = load_bf16(v[pair + half]);
  const uint16_t* c = cos_table + row * rot;
  const uint16_t* s = sin_table + row * rot;
  // q cos + rotate_half(q) sin with rotate_half(q) = (-second half, first half), each product and the sum rounded
  v[pair] = store_bf16(round_bf16(a * load_bf16(c[pair])) + round_bf16(-b * load_bf16(s[pair])));
  v[pair + half] = store_bf16(round_bf16(b * load_bf16(c[pair + half])) + round_bf16(a * load_bf16(s[pair + half])));
}

// The same pairs with fp32 tables and fp32 arithmetic (two products and their sum, none contracted), rounded once.
__global__ void rotary_f32_kernel(uint16_t* x, const float* cos_table, const float* sin_table, int heads, int head_dim, int rot,
                                  int64_t count) {
  const int64_t i = (static_cast<int64_t>(blockIdx.y) * gridDim.x + blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= count) return;
  const int half = rot / 2;
  const int pair = static_cast<int>(i % half);
  const int64_t vec = i / half;
  const int64_t row = vec / heads;
  uint16_t* v = x + vec * head_dim;
  const float a = load_bf16(v[pair]), b = load_bf16(v[pair + half]);
  const float* c = cos_table + row * rot;
  const float* s = sin_table + row * rot;
  v[pair] = store_bf16(__fadd_rn(__fmul_rn(a, c[pair]), __fmul_rn(-b, s[pair])));
  v[pair + half] = store_bf16(__fadd_rn(__fmul_rn(b, c[pair + half]), __fmul_rn(a, s[pair + half])));
}

__global__ void mul_sigmoid_kernel(const uint16_t* a, const uint16_t* gate, uint16_t* out, int64_t count) {
  const int64_t i = (static_cast<int64_t>(blockIdx.y) * gridDim.x + blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= count) return;
  out[i] = store_bf16(load_bf16(a[i]) * round_bf16(1.0f / (1.0f + expf(-load_bf16(gate[i])))));
}

// dst[index[i], :] = src[i, :]: one thread per element.
template <typename T>
__global__ void scatter_rows_kernel(T* dst, const int32_t* index, const T* src, int dim, int64_t count) {
  const int64_t i = (static_cast<int64_t>(blockIdx.y) * gridDim.x + blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= count) return;
  const int64_t row = i / dim;
  dst[static_cast<int64_t>(index[row]) * dim + (i - row * dim)] = src[i];
}

// One block per row of logits. z = logits / 1 as stored; m = max z; s = sum exp(z - m), each thread over its
// elements (i = thread mod kThreads) in ascending order, the threads' sums added in thread order; lse = m + log s;
// log_prob = z[id] - lse. A row's result depends on the row alone.
template <typename T>
__device__ __forceinline__ float logit(const T* z, int64_t i);
template <>
__device__ __forceinline__ float logit<float>(const float* z, int64_t i) { return z[i]; }
template <>
__device__ __forceinline__ float logit<uint16_t>(const uint16_t* z, int64_t i) { return load_bf16(z[i]); }

template <typename T>
__global__ void log_prob_kernel(const T* logits, const int64_t* ids, float* log_prob, float* lse_out, int vocab) {
  __shared__ float part[kThreads];
  const int64_t row = blockIdx.x;
  const T* z = logits + row * vocab;
  const int t = threadIdx.x;
  float m = -INFINITY;
  for (int i = t; i < vocab; i += kThreads) m = fmaxf(m, logit(z, i));
  part[t] = m;
  __syncthreads();
  if (t == 0) {
    float all = -INFINITY;
    for (int i = 0; i < kThreads; ++i) all = fmaxf(all, part[i]);
    part[0] = all;
  }
  __syncthreads();
  m = part[0];
  __syncthreads();
  float s = 0.0f;
  for (int i = t; i < vocab; i += kThreads) s += expf(logit(z, i) - m);
  part[t] = s;
  __syncthreads();
  if (t == 0) {
    float all = 0.0f;
    for (int i = 0; i < kThreads; ++i) all += part[i];
    const float lse = m + logf(all);
    lse_out[row] = lse;
    log_prob[row] = logit(z, ids[row]) - lse;
  }
}

// Philox4x32-10 (Random123): the word 0 of the block at counter (c0, c1, c2, c3) under key (k0, k1).
__host__ __device__ inline uint32_t philox_word(uint32_t c0, uint32_t c1, uint32_t c2, uint32_t c3, uint32_t k0, uint32_t k1) {
  for (int round = 0; round < 10; ++round) {
    if (round > 0) {
      k0 += 0x9E3779B9u;
      k1 += 0xBB67AE85u;
    }
    const uint64_t p0 = static_cast<uint64_t>(0xD2511F53u) * c0, p1 = static_cast<uint64_t>(0xCD9E8D57u) * c2;
    const uint32_t n0 = static_cast<uint32_t>(p1 >> 32) ^ c1 ^ k0, n1 = static_cast<uint32_t>(p1);
    const uint32_t n2 = static_cast<uint32_t>(p0 >> 32) ^ c3 ^ k1, n3 = static_cast<uint32_t>(p0);
    c0 = n0;
    c1 = n1;
    c2 = n2;
    c3 = n3;
  }
  return c0;
}

// A word as a uniform variate strictly inside (0, 1): its top 23 bits k as (k + 0.5) 2^-23, every value exact in
// fp32. (With 24 bits k + 0.5 is not representable for the upper half of the range and the top value rounds to 1:
// the noise of that word is then +inf and its token wins whatever its logit, once in 2^24 words, which over a
// vocabulary of a quarter of a million tokens is one draw in 68.)
__host__ __device__ inline float noise_uniform(uint32_t w) { return (static_cast<float>(w >> 9) + 0.5f) * 1.1920928955078125e-7f; }

// The noise of token i at (seed, position): a standard Gumbel variate from the word's uniform variate.
__device__ __forceinline__ float gumbel(uint64_t seed, int64_t position, int i) {
  const uint32_t w = philox_word(static_cast<uint32_t>(i), static_cast<uint32_t>(position), static_cast<uint32_t>(static_cast<uint64_t>(position) >> 32), 0u,
                                 static_cast<uint32_t>(seed), static_cast<uint32_t>(seed >> 32));
  return -logf(-logf(noise_uniform(w)));
}

// The draws and the argmax take the widest block: a maximum does not depend on how the threads share the row, and
// one block per row is all the parallelism a few rows have.
constexpr int kDrawThreads = 1024;

// One block per row: token = argmax_i (z_i / T + G_i(seed, position)), the lowest index on ties: a draw from
// softmax(z / T) whose randomness is addressed by (seed, position, i) and by nothing else.
// With `ids` (ascending), column i is the token ids[i]: its noise is that token's, and the token is what is written.
// With `first`, column i is the token first + i (a share of the vocabulary): the noise is that token's. `score` (may be
// null) takes the winning sum, so the shares' winners can be compared.
// With `parts` > 1 a row is `parts` blocks, block p over the columns i with (i / kDrawThreads) % parts == p, each
// leaving its winner in `stage`; draw_merge_kernel then picks the row's under the same rule. The winner of a set of
// columns under "the largest sum, the lowest column on ties" does not depend on how the set was cut.
struct DrawStage {
  float best;
  int at;
};
constexpr int kDrawParts = 16;

// The winner among a block's threads under "the largest value, the lowest column on ties": within each warp, then
// among the warps' winners (shared: one entry a warp). Valid in thread 0 on return. The rule is a total order, so
// the winner does not depend on the order it is searched in.
__device__ __forceinline__ void block_winner(float& top, int& arg, float* best, int* at) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    const float other = __shfl_xor_sync(0xffffffffu, top, offset);
    const int other_at = __shfl_xor_sync(0xffffffffu, arg, offset);
    if (other > top || (other == top && other_at < arg)) {
      top = other;
      arg = other_at;
    }
  }
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  if (lane == 0) {
    best[warp] = top;
    at[warp] = arg;
  }
  __syncthreads();
  if (warp != 0) return;
  const int warps = blockDim.x >> 5;
  top = lane < warps ? best[lane] : -INFINITY;
  arg = lane < warps ? at[lane] : 0x7fffffff;
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    const float other = __shfl_xor_sync(0xffffffffu, top, offset);
    const int other_at = __shfl_xor_sync(0xffffffffu, arg, offset);
    if (other > top || (other == top && other_at < arg)) {
      top = other;
      arg = other_at;
    }
  }
}

template <typename T>
__global__ void sample_kernel(const T* logits, const int64_t* ids, const uint64_t* seed, const int64_t* position, const float* temperature, int64_t* token,
                              float* score, int first, int vocab, int parts, DrawStage* stage) {
  __shared__ float best[kDrawThreads / 32];
  __shared__ int at[kDrawThreads / 32];
  const int64_t row = blockIdx.x / parts;
  const int part = blockIdx.x % parts;
  const T* z = logits + row * vocab;
  const int t = threadIdx.x;
  const uint64_t key = seed[row];
  const int64_t pos = position[row];
  const float temp = temperature[row];
  float top = -INFINITY;
  int arg = 0x7fffffff;
  for (int64_t i = t + static_cast<int64_t>(part) * kDrawThreads; i < vocab; i += static_cast<int64_t>(parts) * kDrawThreads) {
    const float s = __fadd_rn(__fdiv_rn(logit(z, i), temp), gumbel(key, pos, ids != nullptr ? static_cast<int>(ids[i]) : first + static_cast<int>(i)));
    if (s > top) {
      top = s;
      arg = static_cast<int>(i);
    }
  }
  block_winner(top, arg, best, at);
  if (t == 0) {
    if (parts > 1) {
      stage[row * parts + part] = DrawStage{top, arg};
    } else {
      token[row] = ids != nullptr ? ids[arg] : first + arg;
      if (score != nullptr) score[row] = top;
    }
  }
}

// One thread per row: the row's winner among its parts' (sample_kernel).
__global__ void draw_merge_kernel(const DrawStage* stage, const int64_t* ids, int64_t* token, float* score, int first, int parts, int rows) {
  const int row = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= rows) return;
  float top = stage[row * parts].best;
  int arg = stage[row * parts].at;
  for (int p = 1; p < parts; ++p) {
    const DrawStage s = stage[row * parts + p];
    if (s.best > top || (s.best == top && s.at < arg)) {
      top = s.best;
      arg = s.at;
    }
  }
  token[row] = ids != nullptr ? ids[arg] : first + arg;
  if (score != nullptr) score[row] = top;
}

// One block per row: the largest logit's index, the lowest index on ties.
template <typename T>
__global__ void argmax_kernel(const T* logits, const int64_t* ids, int64_t* token, int vocab) {
  __shared__ float best[kDrawThreads / 32];
  __shared__ int at[kDrawThreads / 32];
  const int64_t row = blockIdx.x;
  const T* z = logits + row * vocab;
  const int t = threadIdx.x;
  float top = -INFINITY;
  int arg = 0x7fffffff;
  for (int i = t; i < vocab; i += kDrawThreads) {
    const float s = logit(z, i);
    if (s > top) {
      top = s;
      arg = i;
    }
  }
  block_winner(top, arg, best, at);
  if (t == 0) token[row] = ids != nullptr ? ids[arg] : arg;
}

__global__ void philox_kernel(uint64_t seed, int64_t position, uint32_t* out, int64_t count) {
  const int64_t i = (static_cast<int64_t>(blockIdx.y) * gridDim.x + blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= count) return;
  out[i] = philox_word(static_cast<uint32_t>(i), static_cast<uint32_t>(position), static_cast<uint32_t>(static_cast<uint64_t>(position) >> 32), 0u,
                       static_cast<uint32_t>(seed), static_cast<uint32_t>(seed >> 32));
}

// One block per row of a share of the logits: m = max z and s = sum exp(z - m), in the order of log_prob_kernel.
template <typename T>
__global__ void max_sum_exp_kernel(const T* logits, float* max_out, float* sum_out, int vocab) {
  __shared__ float part[kThreads];
  const int64_t row = blockIdx.x;
  const T* z = logits + row * vocab;
  const int t = threadIdx.x;
  float m = -INFINITY;
  for (int i = t; i < vocab; i += kThreads) m = fmaxf(m, logit(z, i));
  part[t] = m;
  __syncthreads();
  if (t == 0) {
    float all = -INFINITY;
    for (int i = 0; i < kThreads; ++i) all = fmaxf(all, part[i]);
    part[0] = all;
  }
  __syncthreads();
  m = part[0];
  __syncthreads();
  float s = 0.0f;
  for (int i = t; i < vocab; i += kThreads) s += expf(logit(z, i) - m);
  part[t] = s;
  __syncthreads();
  if (t == 0) {
    float all = 0.0f;
    for (int i = 0; i < kThreads; ++i) all += part[i];
    max_out[row] = m;
    sum_out[row] = all;
  }
}

// out[row] = logits[row, index[row] - first] as fp32; rows with a negative index are left alone.
template <typename T>
__global__ void pick_kernel(const T* logits, const int64_t* index, float* out, int vocab, int rows, int64_t first) {
  const int row = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= rows || index[row] < 0) return;
  out[row] = logit(logits + static_cast<int64_t>(row) * vocab, static_cast<int>(index[row] - first));
}

// The k largest logits of every row of a share and where they lie: larger first, of equal ones the lower index
// first. A row is cut in slices; a block takes a slice's k, one value a round (every thread the best of its own
// elements, the block the best of those, which then leaves the slice), and one block a row takes the k of the
// slices' (the slices' lists are sorted: a slice offers its next). An index is -1 where a row has no more values.
constexpr int kTopThreads = 256, kTopSegments = 64, kTopMost = 64;

__device__ __forceinline__ void top_of_warp(float& best, int& at) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    const float other = __shfl_down_sync(0xffffffffu, best, offset);
    const int other_at = __shfl_down_sync(0xffffffffu, at, offset);
    if (other > best || (other == best && other_at < at)) {
      best = other;
      at = other_at;
    }
  }
}

template <typename T>
__global__ void top_slice_kernel(const T* logits, float* values, int32_t* index, int vocab, int k, int segments) {
  extern __shared__ float held[];  // the slice's values (a taken one becomes -inf), then a warp's best and its place
  const int row = blockIdx.y, segment = blockIdx.x, t = threadIdx.x;
  const int lo = static_cast<int>(static_cast<int64_t>(vocab) * segment / segments);
  const int n = static_cast<int>(static_cast<int64_t>(vocab) * (segment + 1) / segments) - lo;
  const T* z = logits + static_cast<int64_t>(row) * vocab + lo;
  float* best_of = held + n;
  int* at_of = reinterpret_cast<int*>(best_of + kTopThreads / 32);
  for (int i = t; i < n; i += kTopThreads) held[i] = logit(z, i);
  __syncthreads();
  float* out_values = values + (static_cast<int64_t>(row) * segments + segment) * k;
  int32_t* out_index = index + (static_cast<int64_t>(row) * segments + segment) * k;
  for (int round = 0; round < k; ++round) {
    float best = -INFINITY;
    int at = INT_MAX;
    for (int i = t; i < n; i += kTopThreads) {  // ascending: of equal ones the first
      const float v = held[i];
      if (v > best) {
        best = v;
        at = i;
      }
    }
    top_of_warp(best, at);
    if ((t & 31) == 0) {
      best_of[t >> 5] = best;
      at_of[t >> 5] = at;
    }
    __syncthreads();
    if (t == 0) {
      for (int w = 1; w < kTopThreads / 32; ++w) {
        if (best_of[w] > best || (best_of[w] == best && at_of[w] < at)) {
          best = best_of[w];
          at = at_of[w];
        }
      }
      out_values[round] = best;
      out_index[round] = at == INT_MAX ? -1 : lo + at;
      if (at != INT_MAX) held[at] = -INFINITY;
    }
    __syncthreads();
  }
}

__global__ void top_join_kernel(const float* values, const int32_t* index, float* out_values, int32_t* out_index, int k, int segments, int first) {
  __shared__ float best_of[kTopSegments / 32];
  __shared__ int at_of[kTopSegments / 32];
  __shared__ int taken;
  const int row = blockIdx.x, t = threadIdx.x;
  const float* v = values + (static_cast<int64_t>(row) * segments + t) * k;
  const int32_t* ix = index + (static_cast<int64_t>(row) * segments + t) * k;
  int next = 0;  // of this slice's list
  for (int round = 0; round < k; ++round) {
    const bool has = t < segments && next < k && ix[next] >= 0;
    const int mine = has ? ix[next] : INT_MAX;
    float best = has ? v[next] : -INFINITY;
    int at = mine;
    top_of_warp(best, at);
    if ((t & 31) == 0) {
      best_of[t >> 5] = best;
      at_of[t >> 5] = at;
    }
    __syncthreads();
    if (t == 0) {
      for (int w = 1; w < kTopSegments / 32; ++w) {
        if (best_of[w] > best || (best_of[w] == best && at_of[w] < at)) {
          best = best_of[w];
          at = at_of[w];
        }
      }
      taken = at;
      out_values[static_cast<int64_t>(row) * k + round] = best;
      out_index[static_cast<int64_t>(row) * k + round] = at == INT_MAX ? -1 : first + at;
    }
    __syncthreads();
    if (has && mine == taken) ++next;
    __syncthreads();
  }
}

__global__ void sum_round_kernel(const float* a, const float* b, uint16_t* out, int64_t count) {
  const int64_t i = (static_cast<int64_t>(blockIdx.y) * gridDim.x + blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= count) return;
  out[i] = store_bf16(__fadd_rn(a[i], b[i]));
}

// The shares' terms added left to right in share order, then rounded once (two terms: sum_round_kernel's bits).
__global__ void sum_terms_kernel(ShareTerms t, uint16_t* out, int64_t count) {
  const int64_t i = (static_cast<int64_t>(blockIdx.y) * gridDim.x + blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= count) return;
  float v = t.term[0][i];
#pragma unroll
  for (int k = 1; k < kMaxShares; ++k)
    if (k < t.terms) v = __fadd_rn(v, t.term[k][i]);
  out[i] = store_bf16(v);
}

__global__ void marks_kernel(ShareTerms t) {
  const int sequence = t.sequence + (t.base != nullptr ? *t.base : 0);
  for (int k = 0; k < t.marks; ++k) *t.mark[k] = sequence;
}

__device__ __forceinline__ void wait_all(const ShareTerms& t) {
  const int sequence = t.sequence + (t.base != nullptr ? *t.base : 0);
  for (int k = 0; k < t.waits; ++k) {
    const volatile int* flag = t.wait[k];
    int spins = 0;
    while (static_cast<int>(static_cast<unsigned>(*flag) - static_cast<unsigned>(sequence)) < 0 && spins < (1 << 26)) ++spins;
    if (static_cast<int>(static_cast<unsigned>(*flag) - static_cast<unsigned>(sequence)) < 0 && t.late != nullptr) *t.late = sequence;
  }
}

__global__ void waits_kernel(ShareTerms t) { wait_all(t); }

// t's marks by the first block, then its waits by every block's first thread (the block waits for it)
__device__ __forceinline__ void marks_then_waits(const ShareTerms& t) {
  if (t.marks == 0 && t.waits == 0) return;
  if (threadIdx.x == 0) {
    if (blockIdx.x == 0 && blockIdx.y == 0) {
      const int sequence = t.sequence + (t.base != nullptr ? *t.base : 0);
      for (int k = 0; k < t.marks; ++k) *t.mark[k] = sequence;
    }
    wait_all(t);
  }
  __syncthreads();
}

// A share's columns of the terms' sum: 4 columns a thread, the terms left to right, one rounding to bf16.
__global__ void sum_columns_kernel(ShareTerms t, int share, uint16_t* y, int64_t rows, int dim) {
  marks_then_waits(t);
  const int quads = dim / t.terms / 4;
  const int64_t i = (static_cast<int64_t>(blockIdx.y) * gridDim.x + blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= rows * quads) return;
  const int64_t at = (i / quads) * dim + static_cast<int64_t>(share) * quads * 4 + (i % quads) * 4;
  float4 v = *reinterpret_cast<const float4*>(t.term[0] + at);
#pragma unroll
  for (int k = 1; k < kMaxShares; ++k) {
    if (k < t.terms) {
      const float4 u = *reinterpret_cast<const float4*>(t.term[k] + at);
      v.x = __fadd_rn(v.x, u.x);
      v.y = __fadd_rn(v.y, u.y);
      v.z = __fadd_rn(v.z, u.z);
      v.w = __fadd_rn(v.w, u.w);
    }
  }
  uint2 packed;
  packed.x = store_bf16(v.x) | (static_cast<uint32_t>(store_bf16(v.y)) << 16);
  packed.y = store_bf16(v.z) | (static_cast<uint32_t>(store_bf16(v.w)) << 16);
  *reinterpret_cast<uint2*>(y + at) = packed;
}

// A share's columns of the terms' fp32 sum, left to right, into out (4 columns a thread).
__global__ void sum_columns_f32_kernel(ShareTerms t, int share, float* out, int64_t rows, int dim) {
  const int quads = dim / t.terms / 4;
  const int64_t i = (static_cast<int64_t>(blockIdx.y) * gridDim.x + blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= rows * quads) return;
  const int64_t at = (i / quads) * dim + static_cast<int64_t>(share) * quads * 4 + (i % quads) * 4;
  float4 v = *reinterpret_cast<const float4*>(t.term[0] + at);
#pragma unroll
  for (int k = 1; k < kMaxShares; ++k) {
    if (k < t.terms) {
      const float4 u = *reinterpret_cast<const float4*>(t.term[k] + at);
      v.x = __fadd_rn(v.x, u.x);
      v.y = __fadd_rn(v.y, u.y);
      v.z = __fadd_rn(v.z, u.z);
      v.w = __fadd_rn(v.w, u.w);
    }
  }
  *reinterpret_cast<float4*>(out + at) = v;
}

// Every share's columns into y: 8 columns a thread, each from the share that summed them.
__global__ void gather_columns_kernel(ShareTerms t, uint16_t* y, int64_t rows, int dim) {
  marks_then_waits(t);
  const int octets = dim / 8, width = dim / t.slices;
  const int64_t i = (static_cast<int64_t>(blockIdx.y) * gridDim.x + blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= rows * octets) return;
  const int column = static_cast<int>(i % octets) * 8;
  const int64_t at = (i / octets) * dim + column;
  *reinterpret_cast<uint4*>(y + at) = *reinterpret_cast<const uint4*>(t.slice[column / width] + at);
}

// Two devices ordering themselves without the host (peer access: a kernel reads the other device's memory). A share
// marks a sequence number behind a result; the other waits for it, on the device, before the kernels that read the
// result where it lies. Sequence numbers only grow; the difference is taken modulo 2^32.
// With `base`: the sequence is counted from the number in that cell of this device (a call's first sequence), so
// the launch's own arguments are the same from one call to the next.
__global__ void mark_kernel(int* flag, int sequence, const int* base) { *flag = sequence + (base != nullptr ? *base : 0); }

__global__ void wait_kernel(const volatile int* flag, int sequence, int* late, const int* base) {
  if (base != nullptr) sequence += *base;
  int spins = 0;
  while (static_cast<int>(static_cast<unsigned>(*flag) - static_cast<unsigned>(sequence)) < 0 && spins < (1 << 26)) ++spins;
  if (static_cast<int>(static_cast<unsigned>(*flag) - static_cast<unsigned>(sequence)) < 0) *late = sequence;
}

// A sublayer's close in one pass, one block per row and one thread per chunk of 32 elements (the chunk of
// kernels::row_inv_rms, whose order this keeps): y = bf16(a + b) or the y given; x += y; inv = 1 / sqrt(mean x^2 +
// eps), the chunks' sums of squares by fused multiply-adds in element order, the chunks added in order;
// out = bf16(x inv (1 + weight)). With a flag: the block first waits for the peer's mark (wait_kernel); with `own`,
// the first block writes this device's mark before that (mark_kernel: the kernel runs behind what the mark stands for).
constexpr int kNormChunk = static_cast<int>(kReduceChunk);

__device__ __forceinline__ void unpack_bf16(const uint4* p, float* v) {  // 32 values by four 16-byte loads
  uint4 packed[kNormChunk / 8];
#pragma unroll
  for (int j = 0; j < kNormChunk / 8; ++j) packed[j] = p[j];
#pragma unroll
  for (int j = 0; j < kNormChunk / 8; ++j) {
    const uint32_t words[4] = {packed[j].x, packed[j].y, packed[j].z, packed[j].w};
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      v[j * 8 + 2 * k] = load_bf16(static_cast<uint16_t>(words[k] & 0xffffu));
      v[j * 8 + 2 * k + 1] = load_bf16(static_cast<uint16_t>(words[k] >> 16));
    }
  }
}

__device__ __forceinline__ void pack_bf16(uint4* p, const float* v) {  // 32 values rounded, by four 16-byte stores
#pragma unroll
  for (int j = 0; j < kNormChunk / 8; ++j) {
    uint32_t words[4];
#pragma unroll
    for (int k = 0; k < 4; ++k)
      words[k] = static_cast<uint32_t>(store_bf16(v[j * 8 + 2 * k])) | (static_cast<uint32_t>(store_bf16(v[j * 8 + 2 * k + 1])) << 16);
    p[j] = make_uint4(words[0], words[1], words[2], words[3]);
  }
}

// The norm of bf16 rows in one pass, one block per row and one thread per chunk of 32 elements: the rows as given or
// bf16(a + b); inv = 1 / sqrt(mean x^2 + eps), a chunk's sum of squares by fused multiply-adds in element order, the
// chunks added in order (kernels::row_inv_rms); out = bf16(x inv (1 + weight)) (kernels::rms_norm_from_inv_bf16).
__global__ void norm_rows_kernel(const uint16_t* a, const uint16_t* b, uint16_t* sum, const uint16_t* weight, uint16_t* out, int dim, int out_pitch,
                                 float eps) {
  extern __shared__ float parts[];  // a sum per chunk, then the row's scale at [chunks]
  const int64_t row = blockIdx.x;
  const int c = threadIdx.x, chunks = dim / kNormChunk;
  const int64_t base = row * dim + static_cast<int64_t>(c) * kNormChunk;
  float v[kNormChunk], w[kNormChunk];
  unpack_bf16(reinterpret_cast<const uint4*>(a + base), v);
  unpack_bf16(reinterpret_cast<const uint4*>(weight + c * kNormChunk), w);
  if (b != nullptr) {
    float other[kNormChunk];
    unpack_bf16(reinterpret_cast<const uint4*>(b + base), other);
#pragma unroll
    for (int i = 0; i < kNormChunk; ++i) v[i] = round_bf16(__fadd_rn(v[i], other[i]));
    if (sum != nullptr) pack_bf16(reinterpret_cast<uint4*>(sum + base), v);
  }
  float acc = 0.0f;
#pragma unroll
  for (int i = 0; i < kNormChunk; ++i) acc = fmaf(v[i], v[i], acc);
  parts[c] = acc;
  __syncthreads();
  if (c == 0) {
    float total = 0.0f;  // in chunk order: one thread, one add after the other
#pragma unroll 16
    for (int k = 0; k < chunks; ++k) total = __fadd_rn(total, parts[k]);
    parts[chunks] = 1.0f / sqrtf(__fadd_rn(total / static_cast<float>(dim), eps));
  }
  __syncthreads();
  const float inv = parts[chunks];
#pragma unroll
  for (int i = 0; i < kNormChunk; ++i) v[i] = __fmul_rn(__fmul_rn(v[i], inv), __fadd_rn(1.0f, w[i]));
  pack_bf16(reinterpret_cast<uint4*>(out + row * out_pitch + static_cast<int64_t>(c) * kNormChunk), v);
}

__global__ void add_norm_kernel(ShareTerms t, const uint16_t* y, float* x, const float* weight, uint16_t* out, int dim, float eps) {
  extern __shared__ float parts[];  // a sum per chunk, then the row's scale at [chunks]
  const int64_t row = blockIdx.x;
  const int c = threadIdx.x, chunks = dim / kNormChunk;
  if (t.waits > 0) {
    if (c == 0) {
      if (row == 0) {  // this share's mark of the sequence, before it waits for the others' (the kernel runs behind its result)
        const int sequence = t.sequence + (t.base != nullptr ? *t.base : 0);
        for (int k = 0; k < t.marks; ++k) *t.mark[k] = sequence;
      }
      wait_all(t);
    }
    __syncthreads();
  }
  const int64_t base = row * dim + static_cast<int64_t>(c) * kNormChunk;
  // the chunk's operands first, by 16-byte loads none of which waits for another (they may come from the peer), then
  // the arithmetic in element order
  float term[kNormChunk], v[kNormChunk], w[kNormChunk];
  if (y == nullptr && t.slices > 0) y = t.slice[c * kNormChunk / (dim / t.slices)];  // (the chunk lies in one share's columns)
  if (y != nullptr) {
    const uint4* y4 = reinterpret_cast<const uint4*>(y + base);
    uint4 packed[kNormChunk / 8];
#pragma unroll
    for (int j = 0; j < kNormChunk / 8; ++j) packed[j] = y4[j];
#pragma unroll
    for (int j = 0; j < kNormChunk / 8; ++j) {
      const uint32_t words[4] = {packed[j].x, packed[j].y, packed[j].z, packed[j].w};
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        term[j * 8 + 2 * k] = load_bf16(static_cast<uint16_t>(words[k] & 0xffffu));
        term[j * 8 + 2 * k + 1] = load_bf16(static_cast<uint16_t>(words[k] >> 16));
      }
    }
  } else {
    // the shares' terms left to right in share order (each add rounded to fp32), then one rounding to bf16
    const float4* a4 = reinterpret_cast<const float4*>(t.term[0] + base);
    const float4* b4 = reinterpret_cast<const float4*>(t.term[1] + base);
    float4 va[kNormChunk / 4], vb[kNormChunk / 4];
#pragma unroll
    for (int j = 0; j < kNormChunk / 4; ++j) {
      va[j] = a4[j];
      vb[j] = b4[j];
    }
#pragma unroll
    for (int j = 0; j < kNormChunk / 4; ++j) {
      va[j].x = __fadd_rn(va[j].x, vb[j].x);
      va[j].y = __fadd_rn(va[j].y, vb[j].y);
      va[j].z = __fadd_rn(va[j].z, vb[j].z);
      va[j].w = __fadd_rn(va[j].w, vb[j].w);
    }
    for (int k = 2; k < t.terms; ++k) {
      const float4* c4 = reinterpret_cast<const float4*>(t.term[k] + base);
#pragma unroll
      for (int j = 0; j < kNormChunk / 4; ++j) vb[j] = c4[j];
#pragma unroll
      for (int j = 0; j < kNormChunk / 4; ++j) {
        va[j].x = __fadd_rn(va[j].x, vb[j].x);
        va[j].y = __fadd_rn(va[j].y, vb[j].y);
        va[j].z = __fadd_rn(va[j].z, vb[j].z);
        va[j].w = __fadd_rn(va[j].w, vb[j].w);
      }
    }
#pragma unroll
    for (int j = 0; j < kNormChunk / 4; ++j) {
      term[j * 4 + 0] = round_bf16(va[j].x);
      term[j * 4 + 1] = round_bf16(va[j].y);
      term[j * 4 + 2] = round_bf16(va[j].z);
      term[j * 4 + 3] = round_bf16(va[j].w);
    }
  }
  float4* x4 = reinterpret_cast<float4*>(x + base);
  const float4* w4 = reinterpret_cast<const float4*>(weight + c * kNormChunk);
  float4 vx[kNormChunk / 4], vw[kNormChunk / 4];
#pragma unroll
  for (int j = 0; j < kNormChunk / 4; ++j) {
    vx[j] = x4[j];
    vw[j] = w4[j];
  }
  float acc = 0.0f;
#pragma unroll
  for (int j = 0; j < kNormChunk / 4; ++j) {
    const float xs[4] = {vx[j].x, vx[j].y, vx[j].z, vx[j].w};
    const float ws[4] = {vw[j].x, vw[j].y, vw[j].z, vw[j].w};
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int i = j * 4 + k;
      v[i] = __fadd_rn(xs[k], term[i]);
      w[i] = ws[k];
      acc = fmaf(v[i], v[i], acc);
    }
    x4[j] = make_float4(v[j * 4], v[j * 4 + 1], v[j * 4 + 2], v[j * 4 + 3]);
  }
  parts[c] = acc;
  __syncthreads();
  if (c == 0) {
    float sum = 0.0f;  // in chunk order: one thread, one add after the other (unrolled: nothing else in the loop)
#pragma unroll 16
    for (int k = 0; k < chunks; ++k) sum = __fadd_rn(sum, parts[k]);
    parts[chunks] = 1.0f / sqrtf(__fadd_rn(sum / static_cast<float>(dim), eps));
  }
  __syncthreads();
  const float inv = parts[chunks];
  uint4* o4 = reinterpret_cast<uint4*>(out + base);
#pragma unroll
  for (int j = 0; j < kNormChunk / 8; ++j) {
    uint32_t words[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int i = j * 8 + 2 * k;
      const uint32_t lo = store_bf16(__fmul_rn(__fmul_rn(v[i], inv), __fadd_rn(1.0f, w[i])));
      const uint32_t hi = store_bf16(__fmul_rn(__fmul_rn(v[i + 1], inv), __fadd_rn(1.0f, w[i + 1])));
      words[k] = lo | (hi << 16);
    }
    o4[j] = make_uint4(words[0], words[1], words[2], words[3]);
  }
}

template <typename T>
void sample_rows(const T* logits, const int64_t* ids, const uint64_t* seed, const int64_t* position, const float* temperature, int64_t* token, int64_t rows,
                 int64_t vocab, const char* name, void* scratch, float* score = nullptr, int64_t first = 0) {
  if (rows <= 0) return;
  // a few rows are a few blocks, each a row's whole draw on one multiprocessor: with scratch a row is cut over more
  const int parts = scratch != nullptr ? static_cast<int>(std::max<int64_t>(1, std::min<int64_t>(kDrawParts, 96 / rows))) : 1;
  DrawStage* stage = static_cast<DrawStage*>(scratch);
  const cudaStream_t stream = static_cast<cudaStream_t>(compute_stream());
  sample_kernel<T><<<static_cast<unsigned>(rows * parts), kDrawThreads, 0, stream>>>(logits, ids, seed, position, temperature, token, score,
                                                                                    static_cast<int>(first), static_cast<int>(vocab), parts, stage);
  if (parts > 1) draw_merge_kernel<<<static_cast<unsigned>((rows + 127) / 128), 128, 0, stream>>>(stage, ids, token, score, static_cast<int>(first), parts,
                                                                                               static_cast<int>(rows));
  check_launch(name);
}

template <typename T>
void log_prob_rows(const T* logits, const int64_t* ids, float* log_prob, float* lse, int64_t rows, int64_t vocab, const char* name) {
  if (rows <= 0) return;
  log_prob_kernel<T><<<static_cast<unsigned>(rows), kThreads, 0, static_cast<cudaStream_t>(compute_stream())>>>(
      logits, ids, log_prob, lse, static_cast<int>(vocab));
  check_launch(name);
}

}  // namespace

void scatter_rows_bf16(uint16_t* dst, const int32_t* index, const uint16_t* src, int64_t rows, int64_t dim) {
  if (rows <= 0) return;
  const int64_t count = rows * dim;
  scatter_rows_kernel<uint16_t><<<grid_for(count), kThreads, 0, static_cast<cudaStream_t>(compute_stream())>>>(dst, index, src, static_cast<int>(dim), count);
  check_launch("scatter_rows_bf16");
}

void scatter_rows_f32(float* dst, const int32_t* index, const float* src, int64_t rows, int64_t dim) {
  if (rows <= 0) return;
  const int64_t count = rows * dim;
  scatter_rows_kernel<float><<<grid_for(count), kThreads, 0, static_cast<cudaStream_t>(compute_stream())>>>(dst, index, src, static_cast<int>(dim), count);
  check_launch("scatter_rows_f32");
}

void log_prob_rows_f32(const float* logits, const int64_t* ids, float* log_prob, float* lse, int64_t rows, int64_t vocab) {
  log_prob_rows(logits, ids, log_prob, lse, rows, vocab, "log_prob_rows_f32");
}

void log_prob_rows_bf16(const uint16_t* logits, const int64_t* ids, float* log_prob, float* lse, int64_t rows, int64_t vocab) {
  log_prob_rows(logits, ids, log_prob, lse, rows, vocab, "log_prob_rows_bf16");
}

int64_t sample_scratch_bytes(int64_t rows) { return rows * kDrawParts * static_cast<int64_t>(sizeof(DrawStage)); }

int64_t top_rows_scratch_bytes(int64_t rows, int64_t k) { return rows * kTopSegments * k * 8; }

namespace {
template <typename T>
void top_rows(const T* logits, float* values, int32_t* index, int64_t rows, int64_t count, int64_t first, int64_t k, void* scratch, const char* name) {
  if (rows <= 0) return;
  if (k < 1 || k > kTopMost) throw std::runtime_error(std::string(name) + ": 1 to 64 values a row");
  if (scratch == nullptr) throw std::runtime_error(std::string(name) + ": needs its scratch (top_rows_scratch_bytes)");
  const int segments = static_cast<int>(std::max<int64_t>(1, std::min<int64_t>(kTopSegments, count / (4 * k))));
  float* slice_values = static_cast<float*>(scratch);
  int32_t* slice_index = reinterpret_cast<int32_t*>(slice_values + rows * segments * k);
  const size_t smem = (static_cast<size_t>(count / segments) + 1 + 2 * (kTopThreads / 32)) * sizeof(float);
  if (smem > (48u << 10)) throw std::runtime_error(std::string(name) + ": a row of too many logits");
  const auto stream = static_cast<cudaStream_t>(compute_stream());
  top_slice_kernel<T><<<dim3(static_cast<unsigned>(segments), static_cast<unsigned>(rows)), kTopThreads, smem, stream>>>(
      logits, slice_values, slice_index, static_cast<int>(count), static_cast<int>(k), segments);
  top_join_kernel<<<static_cast<unsigned>(rows), kTopSegments, 0, stream>>>(slice_values, slice_index, values, index, static_cast<int>(k), segments,
                                                                         static_cast<int>(first));
  check_launch(name);
}
}  // namespace

void top_rows_f32(const float* logits, float* values, int32_t* index, int64_t rows, int64_t count, int64_t first, int64_t k, void* scratch) {
  top_rows(logits, values, index, rows, count, first, k, scratch, "top_rows_f32");
}
void top_rows_bf16(const uint16_t* logits, float* values, int32_t* index, int64_t rows, int64_t count, int64_t first, int64_t k, void* scratch) {
  top_rows(logits, values, index, rows, count, first, k, scratch, "top_rows_bf16");
}

void sample_gumbel_rows_f32(const float* logits, const uint64_t* seed, const int64_t* position, const float* temperature, int64_t* token, int64_t rows,
                            int64_t vocab, void* scratch) {
  sample_rows(logits, static_cast<const int64_t*>(nullptr), seed, position, temperature, token, rows, vocab, "sample_gumbel_rows_f32", scratch);
}

void sample_gumbel_rows_bf16(const uint16_t* logits, const uint64_t* seed, const int64_t* position, const float* temperature, int64_t* token, int64_t rows,
                             int64_t vocab, void* scratch) {
  sample_rows(logits, static_cast<const int64_t*>(nullptr), seed, position, temperature, token, rows, vocab, "sample_gumbel_rows_bf16", scratch);
}

void sample_gumbel_listed_bf16(const uint16_t* logits, const int64_t* ids, const uint64_t* seed, const int64_t* position, const float* temperature,
                               int64_t* token, int64_t rows, int64_t count, void* scratch) {
  sample_rows(logits, ids, seed, position, temperature, token, rows, count, "sample_gumbel_listed_bf16", scratch);
}

void argmax_rows_bf16(const uint16_t* logits, int64_t* token, int64_t rows, int64_t vocab) {
  if (rows <= 0) return;
  argmax_kernel<uint16_t><<<static_cast<unsigned>(rows), kDrawThreads, 0, static_cast<cudaStream_t>(compute_stream())>>>(logits, nullptr, token,
                                                                                                                 static_cast<int>(vocab));
  check_launch("argmax_rows_bf16");
}

void argmax_listed_bf16(const uint16_t* logits, const int64_t* ids, int64_t* token, int64_t rows, int64_t count) {
  if (rows <= 0) return;
  argmax_kernel<uint16_t><<<static_cast<unsigned>(rows), kDrawThreads, 0, static_cast<cudaStream_t>(compute_stream())>>>(logits, ids, token,
                                                                                                                 static_cast<int>(count));
  check_launch("argmax_listed_bf16");
}

void sample_gumbel_share_f32(const float* logits, int64_t first, const uint64_t* seed, const int64_t* position, const float* temperature, int64_t* token,
                             float* score, int64_t rows, int64_t count, void* scratch) {
  sample_rows(logits, static_cast<const int64_t*>(nullptr), seed, position, temperature, token, rows, count, "sample_gumbel_share_f32", scratch, score, first);
}

void sample_gumbel_share_bf16(const uint16_t* logits, int64_t first, const uint64_t* seed, const int64_t* position, const float* temperature, int64_t* token,
                              float* score, int64_t rows, int64_t count, void* scratch) {
  sample_rows(logits, static_cast<const int64_t*>(nullptr), seed, position, temperature, token, rows, count, "sample_gumbel_share_bf16", scratch, score, first);
}

void max_sum_exp_rows_f32(const float* logits, float* max_out, float* sum_out, int64_t rows, int64_t count) {
  if (rows <= 0) return;
  max_sum_exp_kernel<float><<<static_cast<unsigned>(rows), kThreads, 0, static_cast<cudaStream_t>(compute_stream())>>>(logits, max_out, sum_out,
                                                                                                                  static_cast<int>(count));
  check_launch("max_sum_exp_rows_f32");
}

void max_sum_exp_rows_bf16(const uint16_t* logits, float* max_out, float* sum_out, int64_t rows, int64_t count) {
  if (rows <= 0) return;
  max_sum_exp_kernel<uint16_t><<<static_cast<unsigned>(rows), kThreads, 0, static_cast<cudaStream_t>(compute_stream())>>>(logits, max_out, sum_out,
                                                                                                                     static_cast<int>(count));
  check_launch("max_sum_exp_rows_bf16");
}

void pick_rows_f32(const float* logits, const int64_t* index, float* out, int64_t rows, int64_t count, int64_t first) {
  if (rows <= 0) return;
  pick_kernel<float><<<grid_for(rows), kThreads, 0, static_cast<cudaStream_t>(compute_stream())>>>(logits, index, out, static_cast<int>(count),
                                                                                             static_cast<int>(rows), first);
  check_launch("pick_rows_f32");
}

void pick_rows_bf16(const uint16_t* logits, const int64_t* index, float* out, int64_t rows, int64_t count, int64_t first) {
  if (rows <= 0) return;
  pick_kernel<uint16_t><<<grid_for(rows), kThreads, 0, static_cast<cudaStream_t>(compute_stream())>>>(logits, index, out, static_cast<int>(count),
                                                                                                static_cast<int>(rows), first);
  check_launch("pick_rows_bf16");
}

void sum_f32_to_bf16(const float* a, const float* b, uint16_t* out, int64_t n) {
  if (n <= 0) return;
  sum_round_kernel<<<grid_for(n), kThreads, 0, static_cast<cudaStream_t>(compute_stream())>>>(a, b, out, n);
  check_launch("sum_f32_to_bf16");
}

void sum_terms_to_bf16(const ShareTerms& t, uint16_t* out, int64_t n) {
  if (n <= 0) return;
  if (t.terms < 1 || t.terms > kMaxShares) throw std::runtime_error("sum_terms_to_bf16: 1 to kMaxShares terms");
  if (t.terms == 2) return sum_f32_to_bf16(t.term[0], t.term[1], out, n);
  sum_terms_kernel<<<grid_for(n), kThreads, 0, static_cast<cudaStream_t>(compute_stream())>>>(t, out, n);
  check_launch("sum_terms_to_bf16");
}

bool share_columns_fit(int64_t dim, int shares) {
  return shares >= 2 && shares <= kMaxShares && dim % shares == 0 && (dim / shares) % kNormChunk == 0;
}

void sum_columns_to_bf16(const ShareTerms& t, int share, uint16_t* y, int64_t rows, int64_t dim) {
  if (rows <= 0) return;
  if (!share_columns_fit(dim, t.terms) || share < 0 || share >= t.terms) throw std::runtime_error("sum_columns_to_bf16: the row does not cut in the shares' columns");
  if (t.waits > 0 && t.late == nullptr) throw std::runtime_error("sum_columns_to_bf16: waits without a cell to report a late one");
  for (int k = 0; k < t.terms; ++k)
    if (reinterpret_cast<uintptr_t>(t.term[k]) % 16 != 0) throw std::runtime_error("sum_columns_to_bf16: terms are read by 16 bytes: unaligned base");
  if (reinterpret_cast<uintptr_t>(y) % 8 != 0) throw std::runtime_error("sum_columns_to_bf16: y is written by 8 bytes: unaligned base");
  sum_columns_kernel<<<grid_for(rows * (dim / t.terms / 4)), kThreads, 0, static_cast<cudaStream_t>(compute_stream())>>>(t, share, y, rows, static_cast<int>(dim));
  check_launch("sum_columns_to_bf16");
}

void sum_columns_f32(const ShareTerms& t, int share, float* out, int64_t rows, int64_t dim) {
  if (rows <= 0) return;
  if (!share_columns_fit(dim, t.terms) || share < 0 || share >= t.terms) throw std::runtime_error("sum_columns_f32: the row does not cut in the shares' columns");
  for (int k = 0; k < t.terms; ++k)
    if (reinterpret_cast<uintptr_t>(t.term[k]) % 16 != 0) throw std::runtime_error("sum_columns_f32: terms are read by 16 bytes: unaligned base");
  if (reinterpret_cast<uintptr_t>(out) % 16 != 0) throw std::runtime_error("sum_columns_f32: out is written by 16 bytes: unaligned base");
  sum_columns_f32_kernel<<<grid_for(rows * (dim / t.terms / 4)), kThreads, 0, static_cast<cudaStream_t>(compute_stream())>>>(t, share, out, rows, static_cast<int>(dim));
  check_launch("sum_columns_f32");
}

void gather_columns_bf16(const ShareTerms& t, uint16_t* y, int64_t rows, int64_t dim) {
  if (rows <= 0) return;
  if (!share_columns_fit(dim, t.slices)) throw std::runtime_error("gather_columns_bf16: the row does not cut in the shares' columns");
  if (t.waits > 0 && t.late == nullptr) throw std::runtime_error("gather_columns_bf16: waits without a cell to report a late one");
  for (int k = 0; k < t.slices; ++k)
    if (reinterpret_cast<uintptr_t>(t.slice[k]) % 16 != 0) throw std::runtime_error("gather_columns_bf16: slices are read by 16 bytes: unaligned base");
  if (reinterpret_cast<uintptr_t>(y) % 16 != 0) throw std::runtime_error("gather_columns_bf16: y is written by 16 bytes: unaligned base");
  gather_columns_kernel<<<grid_for(rows * (dim / 8)), kThreads, 0, static_cast<cudaStream_t>(compute_stream())>>>(t, y, rows, static_cast<int>(dim));
  check_launch("gather_columns_bf16");
}

void mark_sequences(const ShareTerms& t) {
  if (t.marks <= 0) return;
  marks_kernel<<<1, 1, 0, static_cast<cudaStream_t>(compute_stream())>>>(t);
  check_launch("mark_sequences");
}

void wait_sequences(const ShareTerms& t) {
  if (t.waits <= 0) return;
  waits_kernel<<<1, 1, 0, static_cast<cudaStream_t>(compute_stream())>>>(t);
  check_launch("wait_sequences");
}

void mark_sequence(int* flag, int sequence, const int* base) {
  mark_kernel<<<1, 1, 0, static_cast<cudaStream_t>(compute_stream())>>>(flag, sequence, base);
  check_launch("mark_sequence");
}

void wait_sequence(const int* peer_flag, int sequence, int* late, const int* base) {
  wait_kernel<<<1, 1, 0, static_cast<cudaStream_t>(compute_stream())>>>(peer_flag, sequence, late, base);
  check_launch("wait_sequence");
}

bool add_norm_fits(int64_t dim) { return dim % kNormChunk == 0 && dim / kNormChunk <= 1024; }

bool rms_norm_rows_bf16(const uint16_t* a, const uint16_t* b, uint16_t* sum, const uint16_t* weight, uint16_t* out, float eps, int64_t rows, int64_t dim,
                        int64_t out_pitch) {
  if (rows <= 0) return true;
  if (out_pitch <= 0) out_pitch = dim;
  if (dim % kNormChunk != 0 || dim / kNormChunk > 512 || out_pitch % 8 != 0) return false;  // a thread a chunk, as many as a block's registers allow
  for (const void* p : {static_cast<const void*>(a), static_cast<const void*>(b), static_cast<const void*>(sum), static_cast<const void*>(weight),
                        static_cast<const void*>(out)})
    if (reinterpret_cast<uintptr_t>(p) % 16 != 0) return false;
  const int chunks = static_cast<int>(dim / kNormChunk);
  norm_rows_kernel<<<static_cast<unsigned>(rows), chunks, (static_cast<size_t>(chunks) + 1) * sizeof(float), static_cast<cudaStream_t>(compute_stream())>>>(
      a, b, sum, weight, out, static_cast<int>(dim), static_cast<int>(out_pitch), eps);
  check_launch("rms_norm_rows_bf16");
  return true;
}

void add_norm_f32_stream(const float* a, const float* b, const uint16_t* y, float* x, const float* weight, uint16_t* out, int64_t rows, int64_t dim,
                         float eps, const int* peer_flag, int sequence, int* late, int* own_flag, const int* base) {
  if (own_flag != nullptr && peer_flag == nullptr) throw std::runtime_error("add_norm_f32_stream: a mark to write without a peer to wait for");
  ShareTerms t;
  if (a != nullptr || b != nullptr) {
    t.term[0] = a, t.term[1] = b, t.terms = 2;
  }
  if (peer_flag != nullptr) t.wait[0] = peer_flag, t.waits = 1;
  if (own_flag != nullptr) t.mark[0] = own_flag, t.marks = 1;
  t.sequence = sequence, t.base = base, t.late = late;
  add_norm_f32_stream_shares(t, y, x, weight, out, rows, dim, eps);
}

void add_norm_f32_stream_shares(const ShareTerms& t, const uint16_t* y, float* x, const float* weight, uint16_t* out, int64_t rows, int64_t dim, float eps) {
  if (rows <= 0) return;
  const bool sliced = t.slices > 0;
  if (sliced ? (y != nullptr || t.terms != 0 || !share_columns_fit(dim, t.slices)) : ((y == nullptr) == (t.terms == 0) || t.terms == 1 || t.terms > kMaxShares))
    throw std::runtime_error("add_norm_f32_stream: the shares' terms (2 or more), their slices or a y given");
  for (int k = 0; k < t.slices; ++k)
    if (reinterpret_cast<uintptr_t>(t.slice[k]) % 16 != 0) throw std::runtime_error("add_norm_f32_stream: slices are read by 16 bytes: unaligned base");
  if (t.marks > 0 && t.waits == 0) throw std::runtime_error("add_norm_f32_stream: marks to write without others to wait for");
  if (t.waits > 0 && t.late == nullptr) throw std::runtime_error("add_norm_f32_stream: waits without a cell to report a late one");
  if (!add_norm_fits(dim)) throw std::runtime_error("add_norm_f32_stream: the row is not a whole number of chunks, or has too many");
  for (const void* p : {static_cast<const void*>(y), static_cast<const void*>(x), static_cast<const void*>(weight), static_cast<const void*>(out)})
    if (reinterpret_cast<uintptr_t>(p) % 16 != 0) throw std::runtime_error("add_norm_f32_stream: operands are read by 16 bytes: unaligned base");
  for (int k = 0; k < t.terms; ++k)
    if (reinterpret_cast<uintptr_t>(t.term[k]) % 16 != 0) throw std::runtime_error("add_norm_f32_stream: operands are read by 16 bytes: unaligned base");
  const int chunks = static_cast<int>(dim / kNormChunk);
  add_norm_kernel<<<static_cast<unsigned>(rows), chunks, (static_cast<size_t>(chunks) + 1) * sizeof(float), static_cast<cudaStream_t>(compute_stream())>>>(
      t, y, x, weight, out, static_cast<int>(dim), eps);
  check_launch("add_norm_f32_stream");
}

void sample_noise_words(uint64_t seed, int64_t position, uint32_t* out, int64_t count) {
  if (count <= 0) return;
  philox_kernel<<<grid_for(count), kThreads, 0, static_cast<cudaStream_t>(compute_stream())>>>(seed, position, out, count);
  check_launch("sample_noise_words");
}

float sample_noise_uniform_host(uint32_t word) { return noise_uniform(word); }

uint32_t sample_noise_word_host(uint64_t seed, int64_t position, int64_t index) {
  return philox_word(static_cast<uint32_t>(index), static_cast<uint32_t>(position), static_cast<uint32_t>(static_cast<uint64_t>(position) >> 32), 0u,
                     static_cast<uint32_t>(seed), static_cast<uint32_t>(seed >> 32));
}

void partial_rotary_bf16(uint16_t* x, const uint16_t* cos_table, const uint16_t* sin_table, int64_t rows, int64_t heads, int64_t head_dim,
                         int64_t rot) {
  if (rows <= 0) return;
  if (rot <= 0 || rot % 2 != 0 || rot > head_dim) throw std::runtime_error("partial_rotary_bf16: the rotated width must be even and within the head");
  const int64_t count = rows * heads * (rot / 2);
  rotary_kernel<<<grid_for(count), kThreads, 0, static_cast<cudaStream_t>(compute_stream())>>>(
      x, cos_table, sin_table, static_cast<int>(heads), static_cast<int>(head_dim), static_cast<int>(rot), count);
  check_launch("partial_rotary_bf16");
}

void partial_rotary_f32_bf16(uint16_t* x, const float* cos_table, const float* sin_table, int64_t rows, int64_t heads, int64_t head_dim,
                             int64_t rot) {
  if (rows <= 0) return;
  if (rot <= 0 || rot % 2 != 0 || rot > head_dim) throw std::runtime_error("partial_rotary_f32_bf16: the rotated width must be even and within the head");
  const int64_t count = rows * heads * (rot / 2);
  rotary_f32_kernel<<<grid_for(count), kThreads, 0, static_cast<cudaStream_t>(compute_stream())>>>(
      x, cos_table, sin_table, static_cast<int>(heads), static_cast<int>(head_dim), static_cast<int>(rot), count);
  check_launch("partial_rotary_f32_bf16");
}

// The attention sublayer's rows in one pass, from the stacked product of its projections to what the paged attention
// reads: one block per row, eight threads per vector of 256 (a thread a chunk of 32 elements: the chunk of
// kernels::row_inv_rms). Queries and keys: inv = 1 / sqrt(mean x^2 + eps) with the chunks' sums by fused
// multiply-adds in element order and added in chunk order, n = bf16(x inv (1 + weight)), then the rotation of
// rotary_f32_kernel over the first `rot` elements of n, rounded once; the queries to q_out, the keys to their rows of
// the cache; the values copied to theirs. The arithmetic of row_inv_rms, rms_norm_from_inv_bf16,
// partial_rotary_f32_bf16 and scatter_rows_bf16 element for element.
constexpr int kVector = 256, kVectorChunks = kVector / kNormChunk;

__global__ void attention_rows_kernel(const kernels::AttentionRows p) {
  extern __shared__ float shared[];  // [units][kVector] the normalized vectors; [units][kVectorChunks] sums; [units] scales
  const int units = static_cast<int>(p.heads + p.kv_heads);
  float* normed = shared;
  float* sums = normed + units * kVector;
  float* scale = sums + units * kVectorChunks;
  const int64_t row = blockIdx.x;
  const int u = threadIdx.x / kVectorChunks, c = threadIdx.x % kVectorChunks;
  const bool query = u < p.heads;
  const int head = query ? u : u - static_cast<int>(p.heads);
  const uint16_t* src = p.stacked + row * p.pitch + (query ? p.q_offset : p.k_offset) + static_cast<int64_t>(head) * kVector + c * kNormChunk;
  const uint16_t* weight = (query ? p.q_weight : p.k_weight) + c * kNormChunk;
  uint4 packed[kNormChunk / 8], wpacked[kNormChunk / 8], vpacked[kNormChunk / 8];
#pragma unroll
  for (int j = 0; j < kNormChunk / 8; ++j) {
    packed[j] = reinterpret_cast<const uint4*>(src)[j];
    wpacked[j] = reinterpret_cast<const uint4*>(weight)[j];
  }
  const int64_t at = static_cast<int64_t>(p.cache_at[row]) * p.kv_heads * kVector + static_cast<int64_t>(head) * kVector + c * kNormChunk;
  if (!query) {  // the values: copied to the cache as they are
    const uint4* v4 = reinterpret_cast<const uint4*>(p.stacked + row * p.pitch + p.v_offset + static_cast<int64_t>(head) * kVector + c * kNormChunk);
#pragma unroll
    for (int j = 0; j < kNormChunk / 8; ++j) vpacked[j] = v4[j];
    uint4* dst = reinterpret_cast<uint4*>(p.values + at);
#pragma unroll
    for (int j = 0; j < kNormChunk / 8; ++j) dst[j] = vpacked[j];
  }
  float x[kNormChunk], w[kNormChunk];
#pragma unroll
  for (int j = 0; j < kNormChunk / 8; ++j) {
    const uint32_t words[4] = {packed[j].x, packed[j].y, packed[j].z, packed[j].w};
    const uint32_t wwords[4] = {wpacked[j].x, wpacked[j].y, wpacked[j].z, wpacked[j].w};
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      x[j * 8 + 2 * k] = load_bf16(static_cast<uint16_t>(words[k] & 0xffffu));
      x[j * 8 + 2 * k + 1] = load_bf16(static_cast<uint16_t>(words[k] >> 16));
      w[j * 8 + 2 * k] = load_bf16(static_cast<uint16_t>(wwords[k] & 0xffffu));
      w[j * 8 + 2 * k + 1] = load_bf16(static_cast<uint16_t>(wwords[k] >> 16));
    }
  }
  float acc = 0.0f;
#pragma unroll
  for (int i = 0; i < kNormChunk; ++i) acc = fmaf(x[i], x[i], acc);
  sums[u * kVectorChunks + c] = acc;
  __syncthreads();
  if (c == 0) {
    float sum = 0.0f;
#pragma unroll
    for (int k = 0; k < kVectorChunks; ++k) sum = __fadd_rn(sum, sums[u * kVectorChunks + k]);
    scale[u] = 1.0f / sqrtf(__fadd_rn(sum / static_cast<float>(kVector), p.eps));
  }
  __syncthreads();
  const float inv = scale[u];
  float n[kNormChunk];
#pragma unroll
  for (int i = 0; i < kNormChunk; ++i) {
    n[i] = round_bf16(__fmul_rn(__fmul_rn(x[i], inv), __fadd_rn(1.0f, w[i])));
    normed[u * kVector + c * kNormChunk + i] = n[i];
  }
  __syncthreads();
  const int rot = static_cast<int>(p.rot), half = rot / 2;
  const float* cos_row = p.cos + row * rot;
  const float* sin_row = p.sin + row * rot;
  uint32_t out[kNormChunk / 2];
#pragma unroll
  for (int i = 0; i < kNormChunk; i += 2) {
    uint32_t pair[2];
#pragma unroll
    for (int e = 0; e < 2; ++e) {
      const int d = c * kNormChunk + i + e;  // the element of the vector
      float value = n[i + e];
      if (d < half) {
        value = __fadd_rn(__fmul_rn(value, cos_row[d]), __fmul_rn(-normed[u * kVector + d + half], sin_row[d]));
      } else if (d < rot) {
        value = __fadd_rn(__fmul_rn(value, cos_row[d]), __fmul_rn(normed[u * kVector + d - half], sin_row[d]));
      }
      pair[e] = store_bf16(value);
    }
    out[i / 2] = pair[0] | (pair[1] << 16);
  }
  uint4* dst = reinterpret_cast<uint4*>(query ? p.q_out + (row * p.heads + head) * kVector + c * kNormChunk : p.keys + at);
#pragma unroll
  for (int j = 0; j < kNormChunk / 8; ++j) dst[j] = make_uint4(out[4 * j], out[4 * j + 1], out[4 * j + 2], out[4 * j + 3]);
}

void attention_rows_bf16(const AttentionRows& p) {
  if (p.rows <= 0) return;
  const int64_t units = p.heads + p.kv_heads;
  if (p.head_dim != kVector) throw std::runtime_error("attention_rows_bf16: head_dim must be 256");
  if (p.rot <= 0 || p.rot % 2 != 0 || p.rot > kVector) throw std::runtime_error("attention_rows_bf16: the rotated width must be even and within the head");
  if (units <= 0 || units * kVectorChunks > 1024) throw std::runtime_error("attention_rows_bf16: too many heads for a block");
  for (const void* q : {static_cast<const void*>(p.stacked), static_cast<const void*>(p.q_weight), static_cast<const void*>(p.k_weight),
                        static_cast<const void*>(p.q_out), static_cast<const void*>(p.keys), static_cast<const void*>(p.values)})
    if (reinterpret_cast<uintptr_t>(q) % 16 != 0) throw std::runtime_error("attention_rows_bf16: operands are read by 16 bytes: unaligned base");
  if ((p.pitch | p.q_offset | p.k_offset | p.v_offset) % 8 != 0) throw std::runtime_error("attention_rows_bf16: the stacked columns must be 16-byte aligned");
  const size_t shared = static_cast<size_t>(units) * (kVector + kVectorChunks + 1) * sizeof(float);
  attention_rows_kernel<<<static_cast<unsigned>(p.rows), static_cast<unsigned>(units * kVectorChunks), shared, static_cast<cudaStream_t>(compute_stream())>>>(p);
  check_launch("attention_rows_bf16");
}

__global__ void mul_sigmoid_rows_kernel(const uint16_t* a, const uint16_t* gate, uint16_t* out, int width, int64_t gate_pitch, int64_t count) {
  const int64_t i = (static_cast<int64_t>(blockIdx.y) * gridDim.x + blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= count) return;
  const int64_t row = i / width;
  out[i] = store_bf16(load_bf16(a[i]) * round_bf16(1.0f / (1.0f + expf(-load_bf16(gate[row * gate_pitch + (i - row * width)])))));
}

void mul_sigmoid_rows_bf16(const uint16_t* a, const uint16_t* gate, int64_t gate_pitch, uint16_t* out, int64_t rows, int64_t width) {
  if (rows <= 0) return;
  mul_sigmoid_rows_kernel<<<grid_for(rows * width), kThreads, 0, static_cast<cudaStream_t>(compute_stream())>>>(a, gate, out, static_cast<int>(width), gate_pitch,
                                                                                                             rows * width);
  check_launch("mul_sigmoid_rows_bf16");
}

void mul_sigmoid_bf16(const uint16_t* a, const uint16_t* gate, uint16_t* out, int64_t n) {
  if (n <= 0) return;
  mul_sigmoid_kernel<<<grid_for(n), kThreads, 0, static_cast<cudaStream_t>(compute_stream())>>>(a, gate, out, n);
  check_launch("mul_sigmoid_bf16");
}

}  // namespace kernels
}  // namespace flashrt_train
