// Row-wise bf16 operations of a decoder layer that have the host's rounding points and no kernel yet: the partial
// rotary embedding with per-row tables, and the output gate.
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

// The noise of token i at (seed, position): a standard Gumbel variate from the top 24 bits of the word, u in (0, 1).
__device__ __forceinline__ float gumbel(uint64_t seed, int64_t position, int i) {
  const uint32_t w = philox_word(static_cast<uint32_t>(i), static_cast<uint32_t>(position), static_cast<uint32_t>(static_cast<uint64_t>(position) >> 32), 0u,
                                 static_cast<uint32_t>(seed), static_cast<uint32_t>(seed >> 32));
  const float u = (static_cast<float>(w >> 8) + 0.5f) * 5.9604644775390625e-8f;  // 2^-24
  return -logf(-logf(u));
}

// One block per row: token = argmax_i (z_i / T + G_i(seed, position)), the lowest index on ties: a draw from
// softmax(z / T) whose randomness is addressed by (seed, position, i) and by nothing else.
// With `ids` (ascending), column i is the token ids[i]: its noise is that token's, and the token is what is written.
template <typename T>
__global__ void sample_kernel(const T* logits, const int64_t* ids, const uint64_t* seed, const int64_t* position, const float* temperature, int64_t* token,
                              int vocab) {
  __shared__ float best[kThreads];
  __shared__ int at[kThreads];
  const int64_t row = blockIdx.x;
  const T* z = logits + row * vocab;
  const int t = threadIdx.x;
  const uint64_t key = seed[row];
  const int64_t pos = position[row];
  const float temp = temperature[row];
  float top = -INFINITY;
  int arg = 0x7fffffff;
  for (int i = t; i < vocab; i += kThreads) {
    const float s = __fadd_rn(__fdiv_rn(logit(z, i), temp), gumbel(key, pos, ids != nullptr ? static_cast<int>(ids[i]) : i));
    if (s > top) {
      top = s;
      arg = i;
    }
  }
  best[t] = top;
  at[t] = arg;
  __syncthreads();
  if (t == 0) {
    for (int i = 1; i < kThreads; ++i) {
      if (best[i] > top || (best[i] == top && at[i] < arg)) {
        top = best[i];
        arg = at[i];
      }
    }
    token[row] = ids != nullptr ? ids[arg] : arg;
  }
}

// One block per row: the largest logit's index, the lowest index on ties.
template <typename T>
__global__ void argmax_kernel(const T* logits, const int64_t* ids, int64_t* token, int vocab) {
  __shared__ float best[kThreads];
  __shared__ int at[kThreads];
  const int64_t row = blockIdx.x;
  const T* z = logits + row * vocab;
  const int t = threadIdx.x;
  float top = -INFINITY;
  int arg = 0x7fffffff;
  for (int i = t; i < vocab; i += kThreads) {
    const float s = logit(z, i);
    if (s > top) {
      top = s;
      arg = i;
    }
  }
  best[t] = top;
  at[t] = arg;
  __syncthreads();
  if (t == 0) {
    for (int i = 1; i < kThreads; ++i) {
      if (best[i] > top || (best[i] == top && at[i] < arg)) {
        top = best[i];
        arg = at[i];
      }
    }
    token[row] = ids != nullptr ? ids[arg] : arg;
  }
}

__global__ void philox_kernel(uint64_t seed, int64_t position, uint32_t* out, int64_t count) {
  const int64_t i = (static_cast<int64_t>(blockIdx.y) * gridDim.x + blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= count) return;
  out[i] = philox_word(static_cast<uint32_t>(i), static_cast<uint32_t>(position), static_cast<uint32_t>(static_cast<uint64_t>(position) >> 32), 0u,
                       static_cast<uint32_t>(seed), static_cast<uint32_t>(seed >> 32));
}

template <typename T>
void sample_rows(const T* logits, const int64_t* ids, const uint64_t* seed, const int64_t* position, const float* temperature, int64_t* token, int64_t rows,
                 int64_t vocab, const char* name) {
  if (rows <= 0) return;
  sample_kernel<T><<<static_cast<unsigned>(rows), kThreads, 0, static_cast<cudaStream_t>(compute_stream())>>>(
      logits, ids, seed, position, temperature, token, static_cast<int>(vocab));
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

void sample_gumbel_rows_f32(const float* logits, const uint64_t* seed, const int64_t* position, const float* temperature, int64_t* token, int64_t rows,
                            int64_t vocab) {
  sample_rows(logits, static_cast<const int64_t*>(nullptr), seed, position, temperature, token, rows, vocab, "sample_gumbel_rows_f32");
}

void sample_gumbel_rows_bf16(const uint16_t* logits, const uint64_t* seed, const int64_t* position, const float* temperature, int64_t* token, int64_t rows,
                             int64_t vocab) {
  sample_rows(logits, static_cast<const int64_t*>(nullptr), seed, position, temperature, token, rows, vocab, "sample_gumbel_rows_bf16");
}

void sample_gumbel_listed_bf16(const uint16_t* logits, const int64_t* ids, const uint64_t* seed, const int64_t* position, const float* temperature,
                               int64_t* token, int64_t rows, int64_t count) {
  sample_rows(logits, ids, seed, position, temperature, token, rows, count, "sample_gumbel_listed_bf16");
}

void argmax_rows_bf16(const uint16_t* logits, int64_t* token, int64_t rows, int64_t vocab) {
  if (rows <= 0) return;
  argmax_kernel<uint16_t><<<static_cast<unsigned>(rows), kThreads, 0, static_cast<cudaStream_t>(compute_stream())>>>(logits, nullptr, token,
                                                                                                                 static_cast<int>(vocab));
  check_launch("argmax_rows_bf16");
}

void argmax_listed_bf16(const uint16_t* logits, const int64_t* ids, int64_t* token, int64_t rows, int64_t count) {
  if (rows <= 0) return;
  argmax_kernel<uint16_t><<<static_cast<unsigned>(rows), kThreads, 0, static_cast<cudaStream_t>(compute_stream())>>>(logits, ids, token,
                                                                                                                 static_cast<int>(count));
  check_launch("argmax_listed_bf16");
}

void sample_noise_words(uint64_t seed, int64_t position, uint32_t* out, int64_t count) {
  if (count <= 0) return;
  philox_kernel<<<grid_for(count), kThreads, 0, static_cast<cudaStream_t>(compute_stream())>>>(seed, position, out, count);
  check_launch("sample_noise_words");
}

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

void mul_sigmoid_bf16(const uint16_t* a, const uint16_t* gate, uint16_t* out, int64_t n) {
  if (n <= 0) return;
  mul_sigmoid_kernel<<<grid_for(n), kThreads, 0, static_cast<cudaStream_t>(compute_stream())>>>(a, gate, out, n);
  check_launch("mul_sigmoid_bf16");
}

}  // namespace kernels
}  // namespace flashrt_train
