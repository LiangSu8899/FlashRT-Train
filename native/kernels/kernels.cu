#include "kernels/kernels.h"

#include <cuda_bf16.h>
#include <cuda_runtime_api.h>

#include "core/profile.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace flashrt_train::kernels {
namespace {

constexpr int kBlock = 256;
constexpr int64_t kMaxGrid = 65535;

struct Launch {
  dim3 grid;
  dim3 block;
};

Launch launch_for(int64_t n) {
  const int64_t blocks = (n + kBlock - 1) / kBlock;
  if (blocks <= kMaxGrid) return {dim3(static_cast<unsigned>(blocks)), dim3(kBlock)};
  const int64_t rows = (blocks + kMaxGrid - 1) / kMaxGrid;
  return {dim3(static_cast<unsigned>(kMaxGrid), static_cast<unsigned>(rows)), dim3(kBlock)};
}

void check_launch(const char* name) {
  const cudaError err = cudaGetLastError();
  if (err != cudaSuccess) throw std::runtime_error(std::string(name) + " launch failed: " + cudaGetErrorName(err));
}

inline __host__ __device__ int64_t global_index(dim3 block_idx, dim3 grid_dim, dim3 block_dim, dim3 thread_idx) {
  return (static_cast<int64_t>(block_idx.y) * grid_dim.x + block_idx.x) * static_cast<int64_t>(block_dim.x) + thread_idx.x;
}

#define FRT_INDEX() global_index(blockIdx, gridDim, blockDim, threadIdx)

#define FRT_LAUNCH(kernel, count, ...)                    \
  do {                                                     \
    const int64_t frt_n = (count);                        \
    if (frt_n > 0) {                                      \
      const ::flashrt_train::profile::Scope frt_scope("op:", #kernel, frt_n); \
      const Launch frt_l = launch_for(frt_n);            \
      kernel<<<frt_l.grid, frt_l.block, 0, static_cast<cudaStream_t>(::flashrt_train::compute_stream())>>>(__VA_ARGS__, frt_n); \
      check_launch(#kernel);                               \
    }                                                      \
  } while (0)

inline __host__ __device__ float bf16_load(uint16_t value) {
#if defined(__CUDA_ARCH__)
  return __bfloat162float(__ushort_as_bfloat16(value));
#else
  union {
    uint32_t u;
    float f;
  } bits;
  bits.u = static_cast<uint32_t>(value) << 16;
  return bits.f;
#endif
}

inline __host__ __device__ float load_f32(uint16_t value) { return bf16_load(value); }
inline __host__ __device__ float load_f32(float value) { return value; }

inline __host__ __device__ uint16_t bf16_store(float value) {
#if defined(__CUDA_ARCH__)
  return __bfloat16_as_ushort(__float2bfloat16_rn(value));  // cvt.rn.bf16.f32: round to nearest even, as below
#else
  union {
    float f;
    uint32_t u;
  } bits;
  bits.f = value;
  const uint32_t sign = bits.u >> 31;
  const uint32_t exponent = (bits.u >> 23) & 0xff;
  const uint32_t mantissa = bits.u & 0x7fffff;
  const uint32_t out = (sign << 15) | (exponent << 7) | (mantissa >> 16);
  // Round half to even without branches (data-dependent branches diverge threads within a block).
  const uint32_t remainder = mantissa & 0xffff;
  const uint32_t round_up = (static_cast<uint32_t>(remainder > 0x8000) | (static_cast<uint32_t>(remainder == 0x8000) & (out & 1u))) &
                            static_cast<uint32_t>(exponent != 0xff);
  return static_cast<uint16_t>(out + round_up);
#endif
}

// fp32 value into an element of type T: bf16 (rounded) or f32 (as is). Kernels templated on an element type use it with
// load_f32 so the bf16 instantiation keeps exactly the bf16 arithmetic of the untemplated kernel.
template <typename T>
inline __host__ __device__ T store_as(float value);
template <>
inline __host__ __device__ uint16_t store_as<uint16_t>(float value) { return bf16_store(value); }
template <>
inline __host__ __device__ float store_as<float>(float value) { return value; }

// ---- elementwise ---------------------------------------------------------------------------------
__global__ void k_zero_words(uint32_t* dst, int64_t n) {
  const int64_t i = FRT_INDEX();
  if (i < n) dst[i] = 0;
}

__global__ void k_zero_bytes(uint8_t* dst, int64_t n) {
  const int64_t i = FRT_INDEX();
  if (i < n) dst[i] = 0;
}

__global__ void k_cast_bf16_f32(const uint16_t* in, float* out, int64_t n) {
  const int64_t i = FRT_INDEX();
  if (i < n) out[i] = bf16_load(in[i]);
}

__global__ void k_cast_f32_bf16(const float* in, uint16_t* out, int64_t n) {
  const int64_t i = FRT_INDEX();
  if (i < n) out[i] = bf16_store(in[i]);
}

__global__ void k_add(const uint16_t* a, const uint16_t* b, uint16_t* out, int64_t n) {
  const int64_t i = FRT_INDEX();
  if (i < n) out[i] = bf16_store(bf16_load(a[i]) + bf16_load(b[i]));
}

__global__ void k_mul(const uint16_t* a, const uint16_t* b, uint16_t* out, int64_t n) {
  const int64_t i = FRT_INDEX();
  if (i < n) out[i] = bf16_store(bf16_load(a[i]) * bf16_load(b[i]));
}

__global__ void k_scale(const uint16_t* in, uint16_t* out, float scale, int64_t n) {
  const int64_t i = FRT_INDEX();
  if (i < n) out[i] = bf16_store(bf16_load(in[i]) * scale);
}

__global__ void k_gelu_tanh(const uint16_t* in, uint16_t* out, int64_t n) {
  const int64_t i = FRT_INDEX();
  if (i < n) {
    const float x = bf16_load(in[i]);
    const float inner = 0.7978845608028654f * (x + 0.044715f * (x * x * x));
    out[i] = bf16_store(0.5f * x * (1.0f + std::tanh(inner)));
  }
}

template <typename T>
__global__ void k_silu(const T* in, T* out, int64_t n) {
  const int64_t i = FRT_INDEX();
  if (i < n) {
    const float x = load_f32(in[i]);
    out[i] = store_as<T>(x / (1.0f + std::exp(-x)));
  }
}

template <typename T>
__global__ void k_add_broadcast_rows(const T* x, const T* table, T* out, int64_t row_elems, int64_t n) {
  const int64_t i = FRT_INDEX();
  if (i < n) out[i] = store_as<T>(load_f32(x[i]) + load_f32(table[i % row_elems]));
}

// x + y * gate with the host's two rounding points: y * gate is a bf16 tensor before the add. A single rounding of the
// fused expression would land on the other side where y * gate sits near half an ulp of x, and on massive-activation
// channels (x in the hundreds, ulp 2-4) the increment is nearly the same for every token, so such a difference is a
// coherent shift of a whole channel, not noise.
__global__ void k_gated_residual(const uint16_t* x, const uint16_t* y, const uint16_t* gate, uint16_t* out, int64_t len,
                                 int64_t dim, int64_t n) {
  const int64_t i = FRT_INDEX();
  if (i < n) {
    const int64_t d = i % dim;
    const int64_t b = i / (len * dim);
    const float gated = bf16_load(bf16_store(bf16_load(y[i]) * bf16_load(gate[b * dim + d])));
    out[i] = bf16_store(bf16_load(x[i]) + gated);
  }
}

// ---- normalization -------------------------------------------------------------------------------
// Row statistics accumulate in fp32, as PyTorch's float reductions do (x.float().pow(2).mean(-1), fp32 LayerNorm).
// Reductions run one thread per (row, chunk of kReduceChunk elements), then a short per-row pass sums the chunk
// results in order: a thread per row looping over the whole row caps parallelism at the row count (256 for SigLIP).
inline __host__ __device__ int64_t reduce_chunks(int64_t dim) { return (dim + kReduceChunk - 1) / kReduceChunk; }

struct ChunkSpan {
  int64_t row, begin, end;  // element range [begin, end) within the row
};

inline __host__ __device__ ChunkSpan chunk_span(int64_t i, int64_t dim) {
  const int64_t chunks = reduce_chunks(dim);
  const int64_t begin = (i % chunks) * kReduceChunk;
  return {i / chunks, begin, begin + kReduceChunk < dim ? begin + kReduceChunk : dim};
}

// Element range of chunk c of a row of `dim` elements.
inline __host__ __device__ ChunkSpan chunk_of(int64_t row, int64_t c, int64_t dim) {
  const int64_t begin = c * kReduceChunk;
  return {row, begin, begin + kReduceChunk < dim ? begin + kReduceChunk : dim};
}

// One block per row: every thread computes the partials (Fn::kOut values) of one or more chunks into shared memory,
// then one thread combines them in chunk order (Fn::finish). The same arithmetic as separate chunk and row kernels,
// in one launch and without the chunk buffers.
template <typename Fn>
__global__ void k_row_reduce(Fn fn) {
  extern __shared__ float parts[];
  const int64_t r = blockIdx.x;
  for (int64_t c = threadIdx.x; c < fn.chunks; c += blockDim.x) {
    float out[Fn::kOut];
    fn.chunk(r, c, out);
    for (int o = 0; o < Fn::kOut; ++o) parts[o * fn.chunks + c] = out[o];
  }
  __syncthreads();
  if (threadIdx.x == 0) fn.finish(r, parts);
}

// Sum of the partials of output o in chunk order (the order the chunk buffers were summed in).
template <typename Fn>
__device__ __forceinline__ float ordered_sum(const Fn& fn, const float* parts, int o) {
  float acc = 0.0f;
  for (int64_t c = 0; c < fn.chunks; ++c) acc += parts[o * fn.chunks + c];
  return acc;
}

// Row statistics over `dim` elements (one row per block).
struct RowInvRms {  // inv = 1 / sqrt(mean(x^2) + eps)
  static constexpr int kOut = 1;
  int64_t chunks, dim;
  const uint16_t* x;
  float* inv;
  float eps;
  __device__ void chunk(int64_t r, int64_t c, float* out) const {
    const ChunkSpan s = chunk_of(r, c, dim);
    float acc = 0.0f;
    for (int64_t d = s.begin; d < s.end; ++d) {
      const float v = bf16_load(x[r * dim + d]);
      acc = std::fma(v, v, acc);
    }
    out[0] = acc;
  }
  __device__ void finish(int64_t r, const float* parts) const { inv[r] = 1.0f / std::sqrt(ordered_sum(*this, parts, 0) / static_cast<float>(dim) + eps); }
};

struct RowMean {
  static constexpr int kOut = 1;
  int64_t chunks, dim;
  const uint16_t* x;
  float* mean;
  __device__ void chunk(int64_t r, int64_t c, float* out) const {
    const ChunkSpan s = chunk_of(r, c, dim);
    float acc = 0.0f;
    for (int64_t d = s.begin; d < s.end; ++d) acc += bf16_load(x[r * dim + d]);
    out[0] = acc;
  }
  __device__ void finish(int64_t r, const float* parts) const { mean[r] = ordered_sum(*this, parts, 0) / static_cast<float>(dim); }
};

struct RowCenteredInvStd {  // inv = 1 / sqrt(mean((x - mean)^2) + eps)
  static constexpr int kOut = 1;
  int64_t chunks, dim;
  const uint16_t* x;
  const float* mean;
  float* inv;
  float eps;
  __device__ void chunk(int64_t r, int64_t c, float* out) const {
    const ChunkSpan s = chunk_of(r, c, dim);
    float acc = 0.0f;
    for (int64_t d = s.begin; d < s.end; ++d) {
      const float v = bf16_load(x[r * dim + d]) - mean[r];
      acc = std::fma(v, v, acc);
    }
    out[0] = acc;
  }
  __device__ void finish(int64_t r, const float* parts) const { inv[r] = 1.0f / std::sqrt(ordered_sum(*this, parts, 0) / static_cast<float>(dim) + eps); }
};

// sum over d of g * x with g = dy * (1 + s): s = weight[d] (RMSNorm, len = 0) or the row's AdaRMS scale (len > 0).
template <typename S>
struct RowRmsGx {
  static constexpr int kOut = 1;
  int64_t chunks, dim, len;
  const uint16_t* x;
  const S* scale;
  const uint16_t* grad_out;
  float* sum_gx;
  __device__ void chunk(int64_t r, int64_t c, float* out) const {
    const ChunkSpan s = chunk_of(r, c, dim);
    const S* sc = len > 0 ? scale + (r / len) * 3 * dim : scale;
    float acc = 0.0f;
    for (int64_t d = s.begin; d < s.end; ++d) {
      const float g = bf16_load(grad_out[r * dim + d]) * (1.0f + load_f32(sc[d]));
      acc = std::fma(g, bf16_load(x[r * dim + d]), acc);
    }
    out[0] = acc;
  }
  __device__ void finish(int64_t r, const float* parts) const { sum_gx[r] = ordered_sum(*this, parts, 0); }
};

// LayerNorm backward sums of g and g * x_hat, g = dy * w.
struct RowLnSums {
  static constexpr int kOut = 2;
  int64_t chunks, dim;
  const uint16_t* x;
  const float* mean;
  const float* inv;
  const uint16_t* weight;
  const uint16_t* grad_out;
  float* sum_g;
  float* sum_gx;
  __device__ void chunk(int64_t r, int64_t c, float* out) const {
    const ChunkSpan s = chunk_of(r, c, dim);
    float sg = 0.0f, sgx = 0.0f;
    for (int64_t d = s.begin; d < s.end; ++d) {
      const float g = bf16_load(grad_out[r * dim + d]) * bf16_load(weight[d]);
      const float x_hat = (bf16_load(x[r * dim + d]) - mean[r]) * inv[r];
      sg += g;
      sgx = std::fma(g, x_hat, sgx);
    }
    out[0] = sg;
    out[1] = sgx;
  }
  __device__ void finish(int64_t r, const float* parts) const {
    sum_g[r] = ordered_sum(*this, parts, 0);
    sum_gx[r] = ordered_sum(*this, parts, 1);
  }
};

// Column reductions over `rows` rows (one column per block, chunks of rows): accum[d] += sum over rows.
template <typename T>
struct ColSumAccumulate {
  static constexpr int kOut = 1;
  int64_t chunks, rows, cols;
  const T* grad;
  T* accum;
  __device__ void chunk(int64_t d, int64_t c, float* out) const {
    const ChunkSpan s = chunk_of(d, c, rows);
    float acc = 0.0f;
    for (int64_t r = s.begin; r < s.end; ++r) acc += load_f32(grad[r * cols + d]);
    out[0] = acc;
  }
  __device__ void finish(int64_t d, const float* parts) const { accum[d] = store_as<T>(load_f32(accum[d]) + ordered_sum(*this, parts, 0)); }
};

// dw[d] += sum over rows of dy * x * inv (Gemma RMSNorm weight gradient, accumulated in the weight's dtype).
template <typename G>
struct RmsDwAccumulate {
  static constexpr int kOut = 1;
  int64_t chunks, rows, dim;
  const uint16_t* x;
  const float* inv;
  const uint16_t* grad_out;
  G* grad_weight;
  __device__ void chunk(int64_t d, int64_t c, float* out) const {
    const ChunkSpan s = chunk_of(d, c, rows);
    float acc = 0.0f;
    for (int64_t r = s.begin; r < s.end; ++r) acc = std::fma(bf16_load(grad_out[r * dim + d]), bf16_load(x[r * dim + d]) * inv[r], acc);
    out[0] = acc;
  }
  __device__ void finish(int64_t d, const float* parts) const { grad_weight[d] = store_as<G>(load_f32(grad_weight[d]) + ordered_sum(*this, parts, 0)); }
};

// LayerNorm weight and bias gradients: dw[d] += sum dy * x_hat, db[d] += sum dy.
struct LnWbAccumulate {
  static constexpr int kOut = 2;
  int64_t chunks, rows, dim;
  const uint16_t* x;
  const float* mean;
  const float* inv;
  const uint16_t* grad_out;
  uint16_t* grad_weight;
  uint16_t* grad_bias;
  __device__ void chunk(int64_t d, int64_t c, float* out) const {
    const ChunkSpan s = chunk_of(d, c, rows);
    float dw = 0.0f, db = 0.0f;
    for (int64_t r = s.begin; r < s.end; ++r) {
      const float dy = bf16_load(grad_out[r * dim + d]);
      dw = std::fma(dy, (bf16_load(x[r * dim + d]) - mean[r]) * inv[r], dw);
      db += dy;
    }
    out[0] = dw;
    out[1] = db;
  }
  __device__ void finish(int64_t d, const float* parts) const {
    grad_weight[d] = bf16_store(bf16_load(grad_weight[d]) + ordered_sum(*this, parts, 0));
    grad_bias[d] = bf16_store(bf16_load(grad_bias[d]) + ordered_sum(*this, parts, 1));
  }
};

// Elementwise outputs from precomputed per-row statistics (identical arithmetic to the row kernels above).
template <typename W>
__global__ void k_rms_norm_from_inv(const uint16_t* x, const float* inv, const W* weight, uint16_t* out, int64_t dim, int64_t n) {
  const int64_t i = FRT_INDEX();
  if (i >= n) return;
  out[i] = bf16_store(bf16_load(x[i]) * inv[i / dim] * (1.0f + load_f32(weight[i % dim])));
}

template <typename M>
__global__ void k_ada_rms_norm_from_inv(const uint16_t* x, const float* inv, const M* modulation, uint16_t* out, int64_t len,
                                        int64_t dim, int64_t n) {
  const int64_t i = FRT_INDEX();
  if (i >= n) return;
  const int64_t r = i / dim, d = i % dim;
  const M* mod = modulation + (r / len) * 3 * dim;
  const float normed = bf16_load(x[i]) * inv[r];
  out[i] = bf16_store(normed * (1.0f + load_f32(mod[d])) + load_f32(mod[dim + d]));
}

__global__ void k_layer_norm_from_stats(const uint16_t* x, const float* mean, const float* inv, const uint16_t* weight, const uint16_t* bias,
                                        uint16_t* out, int64_t dim, int64_t n) {
  const int64_t i = FRT_INDEX();
  if (i >= n) return;
  const int64_t r = i / dim, d = i % dim;
  out[i] = bf16_store((bf16_load(x[i]) - mean[r]) * inv[r] * bf16_load(weight[d]) + bf16_load(bias[d]));
}

// The gate in the activation dtype (bf16); a bf16 modulation's gate is copied, an f32 one rounded.
template <typename M>
__global__ void k_ada_gate(const M* modulation, uint16_t* gate_out, int64_t dim, int64_t n) {
  const int64_t i = FRT_INDEX();
  if (i < n) {
    const int64_t b = i / dim;
    gate_out[i] = bf16_store(load_f32(modulation[b * 3 * dim + 2 * dim + i % dim]));
  }
}


// ---- attention -----------------------------------------------------------------------------------
__global__ void k_rope(const uint16_t* x, const uint16_t* cos, const uint16_t* sin, uint16_t* out, int64_t len,
                       int64_t heads, int64_t head_dim, int64_t n) {
  const int64_t i = FRT_INDEX();
  if (i >= n) return;
  const int64_t d = i % head_dim;
  const int64_t l = (i / (head_dim * heads)) % len;
  const int64_t b = i / (head_dim * heads * len);
  const int64_t half = head_dim / 2;
  const float value = bf16_load(x[i]);
  const float rotated = d < half ? -bf16_load(x[i + half]) : bf16_load(x[i - half]);
  const int64_t t = (b * len + l) * head_dim + d;
  out[i] = bf16_store(value * bf16_load(cos[t]) + rotated * bf16_load(sin[t]));
}

// Masked softmax over rows t of z = bf16(logit * scale) in fp32, like PyTorch's float softmax: row max and count of
// allowed keys, then sum(exp(z - max)) over allowed keys, both chunked; outputs elementwise. A row with no allowed key
// yields the uniform distribution. The mask row of t is allowed[(b * q_len + q) * k_len ..] (query rows grouped as
// (position, head)).
constexpr float kLowestFloat = -3.4028235e38f;  // numeric_limits is host-only in device code

inline __host__ __device__ float scaled_logit(uint16_t logit, float scale) { return bf16_load(bf16_store(bf16_load(logit) * scale)); }

inline __host__ __device__ const uint8_t* mask_row(const uint8_t* allowed, int64_t t, int64_t q_len, int64_t heads, int64_t k_len) {
  const int64_t per_batch = q_len * heads;
  return allowed + ((t / per_batch) * q_len + (t % per_batch) / heads) * k_len;
}

// Row max and count of allowed keys of z = bf16(logit * scale).
struct SoftmaxMaxCount {
  static constexpr int kOut = 2;
  int64_t chunks, k_len, q_len, heads;
  const uint16_t* logits;
  const uint8_t* allowed;
  float scale;
  float* row_max;
  float* row_count;
  __device__ void chunk(int64_t t, int64_t c, float* out) const {
    const ChunkSpan s = chunk_of(t, c, k_len);
    const uint16_t* row = logits + t * k_len;
    float max_z = kLowestFloat, count = 0.0f;
    if (allowed) {
      const uint8_t* mask = mask_row(allowed, t, q_len, heads, k_len);
      for (int64_t k = s.begin; k < s.end; ++k) {
        const bool on = mask[k] != 0;
        const float z = scaled_logit(row[k], scale);
        max_z = (on && z > max_z) ? z : max_z;
        count += on ? 1.0f : 0.0f;
      }
    } else {
      for (int64_t k = s.begin; k < s.end; ++k) {
        const float z = scaled_logit(row[k], scale);
        max_z = z > max_z ? z : max_z;
      }
      count = static_cast<float>(s.end - s.begin);
    }
    out[0] = max_z;
    out[1] = count;
  }
  __device__ void finish(int64_t t, const float* parts) const {
    float max_z = kLowestFloat, count = 0.0f;
    for (int64_t c = 0; c < chunks; ++c) {
      const float m = parts[c];
      max_z = m > max_z ? m : max_z;
      count += parts[chunks + c];
    }
    row_max[t] = max_z;
    row_count[t] = count;
  }
};

// sum over allowed keys of exp(z - max).
struct SoftmaxExpSum {
  static constexpr int kOut = 1;
  int64_t chunks, k_len, q_len, heads;
  const uint16_t* logits;
  const uint8_t* allowed;
  const float* row_max;
  float scale;
  float* row_sum;
  __device__ void chunk(int64_t t, int64_t c, float* out) const {
    const ChunkSpan s = chunk_of(t, c, k_len);
    const uint16_t* row = logits + t * k_len;
    const float max_z = row_max[t];
    float acc = 0.0f;
    if (allowed) {
      const uint8_t* mask = mask_row(allowed, t, q_len, heads, k_len);
      for (int64_t k = s.begin; k < s.end; ++k) {
        const float e = std::exp(scaled_logit(row[k], scale) - max_z);
        acc += mask[k] != 0 ? e : 0.0f;
      }
    } else {
      for (int64_t k = s.begin; k < s.end; ++k) acc += std::exp(scaled_logit(row[k], scale) - max_z);
    }
    out[0] = acc;
  }
  __device__ void finish(int64_t t, const float* parts) const { row_sum[t] = ordered_sum(*this, parts, 0); }
};

__global__ void k_softmax_out(const uint16_t* logits, const uint8_t* allowed, const float* row_max, const float* row_count,
                              const float* row_sum, uint16_t* out, float scale, int64_t q_len, int64_t heads, int64_t k_len, int64_t n) {
  const int64_t i = FRT_INDEX();
  if (i >= n) return;
  const int64_t t = i / k_len, k = i % k_len;
  const bool on = allowed ? mask_row(allowed, t, q_len, heads, k_len)[k] != 0 : true;
  const uint16_t p = bf16_store(std::exp(scaled_logit(logits[i], scale) - row_max[t]) / row_sum[t]);
  const uint16_t uniform = bf16_store(1.0f / static_cast<float>(k_len));
  out[i] = row_count[t] == 0.0f ? uniform : (on ? p : static_cast<uint16_t>(0));
}

// Backward: p is the fp32 probability the forward produced before rounding (uniform for rows with no allowed key).
// dot = sum(p * dp) is chunked; as in eager, the fp32 softmax grad is rounded to bf16 at the cast back to the bf16
// scaled logits, then the bf16 `* scale` backward rounds again.
inline __host__ __device__ float softmax_prob(uint16_t logit, float scale, float max_z, float count, float sum, int64_t k_len) {
  return count == 0.0f ? 1.0f / static_cast<float>(k_len) : std::exp(scaled_logit(logit, scale) - max_z) / sum;
}

// sum over keys of p * dp with p recomputed from the logits and the row statistics (softmax backward).
struct SoftmaxDot {
  static constexpr int kOut = 1;
  int64_t chunks, k_len, q_len, heads;
  const uint16_t* logits;
  const uint8_t* allowed;
  const float* row_max;
  const float* row_count;
  const float* row_sum;
  const uint16_t* grad_probs;
  float scale;
  float* dot;
  __device__ void chunk(int64_t t, int64_t c, float* out) const {
    const ChunkSpan s = chunk_of(t, c, k_len);
    const bool empty = row_count[t] == 0.0f;
    const uint8_t* mask = allowed ? mask_row(allowed, t, q_len, heads, k_len) : nullptr;
    float acc = 0.0f;
    for (int64_t k = s.begin; k < s.end; ++k) {
      const bool on = empty || mask == nullptr || mask[k] != 0;
      const float p = softmax_prob(logits[t * k_len + k], scale, row_max[t], row_count[t], row_sum[t], k_len);
      acc = on ? std::fma(p, bf16_load(grad_probs[t * k_len + k]), acc) : acc;
    }
    out[0] = acc;
  }
  __device__ void finish(int64_t t, const float* parts) const { dot[t] = ordered_sum(*this, parts, 0); }
};

// The same from kept fp32 probabilities.
struct ProbsDot {
  static constexpr int kOut = 1;
  int64_t chunks, k_len, q_len, heads;
  const float* probs;
  const uint8_t* allowed;
  const uint16_t* grad_probs;
  float* dot;
  __device__ void chunk(int64_t t, int64_t c, float* out) const {
    const ChunkSpan s = chunk_of(t, c, k_len);
    const uint8_t* mask = allowed ? mask_row(allowed, t, q_len, heads, k_len) : nullptr;
    float acc = 0.0f;
    for (int64_t k = s.begin; k < s.end; ++k) {
      const float p = probs[t * k_len + k];
      const bool on = mask == nullptr || mask[k] != 0 || p != 0.0f;
      acc = on ? std::fma(p, bf16_load(grad_probs[t * k_len + k]), acc) : acc;
    }
    out[0] = acc;
  }
  __device__ void finish(int64_t t, const float* parts) const { dot[t] = ordered_sum(*this, parts, 0); }
};

__global__ void k_softmax_bwd_out(const uint16_t* logits, const uint8_t* allowed, const float* row_max, const float* row_count,
                                  const float* row_sum, const float* row_dot, const uint16_t* grad_probs, uint16_t* grad_logits, float scale,
                                  int64_t q_len, int64_t heads, int64_t k_len, int64_t n) {
  const int64_t i = FRT_INDEX();
  if (i >= n) return;
  const int64_t t = i / k_len, k = i % k_len;
  const bool on = row_count[t] == 0.0f || allowed == nullptr || mask_row(allowed, t, q_len, heads, k_len)[k] != 0;
  const float p = softmax_prob(logits[i], scale, row_max[t], row_count[t], row_sum[t], k_len);
  const uint16_t g = bf16_store(bf16_load(bf16_store(p * (bf16_load(grad_probs[i]) - row_dot[t]))) * scale);
  grad_logits[i] = on ? g : static_cast<uint16_t>(0);
}

// k_softmax_out that also writes the fp32 probabilities it rounds: 0 for masked keys, uniform for rows without an
// allowed key. With those, a key takes part in the backward iff it is unmasked or its probability is nonzero, which is
// exactly the logits-based rule (empty rows are uniform, masked keys of other rows are 0).
__global__ void k_softmax_out_probs(const uint16_t* logits, const uint8_t* allowed, const float* row_max, const float* row_count,
                                    const float* row_sum, uint16_t* out, float* probs, float scale, int64_t q_len, int64_t heads,
                                    int64_t k_len, int64_t n) {
  const int64_t i = FRT_INDEX();
  if (i >= n) return;
  const int64_t t = i / k_len, k = i % k_len;
  const bool on = allowed ? mask_row(allowed, t, q_len, heads, k_len)[k] != 0 : true;
  const bool empty = row_count[t] == 0.0f;
  const float p = std::exp(scaled_logit(logits[i], scale) - row_max[t]) / row_sum[t];
  const float uniform = 1.0f / static_cast<float>(k_len);
  probs[i] = empty ? uniform : (on ? p : 0.0f);
  out[i] = empty ? bf16_store(uniform) : (on ? bf16_store(p) : static_cast<uint16_t>(0));
}

__global__ void k_softmax_bwd_from_probs(const float* probs, const uint8_t* allowed, const float* row_dot, const uint16_t* grad_probs,
                                         uint16_t* grad_logits, float scale, int64_t q_len, int64_t heads, int64_t k_len, int64_t n) {
  const int64_t i = FRT_INDEX();
  if (i >= n) return;
  const int64_t t = i / k_len, k = i % k_len;
  const float p = probs[i];
  const bool on = allowed == nullptr || mask_row(allowed, t, q_len, heads, k_len)[k] != 0 || p != 0.0f;
  const uint16_t g = bf16_store(bf16_load(bf16_store(p * (bf16_load(grad_probs[i]) - row_dot[t]))) * scale);
  grad_logits[i] = on ? g : static_cast<uint16_t>(0);
}

// One warp per row, the whole masked softmax in one launch. Lane l owns chunks l, l + 32, ... (at most kWarpChunks per
// lane) and computes their partials exactly as the chunk reductions do; the partials are then combined in chunk order
// by every lane in lockstep through shuffles (the arithmetic of the row kernels), and the outputs are written as
// k_softmax_out / k_softmax_out_probs / k_softmax_bwd_out / k_softmax_bwd_from_probs write them. The row (2 KB at
// 1018 keys) stays in L1 between the passes.
constexpr int kSoftmaxWarps = 8;                    // rows per block
constexpr int kWarpChunks = 2;                      // k_len <= 2048

struct WarpRowStats {
  float max_z, count, sum;
};

__device__ __forceinline__ float ordered_combine_sum(const float* part, int64_t chunks) {
  float acc = 0.0f;
  for (int64_t c = 0; c < chunks; ++c) acc += __shfl_sync(0xffffffffu, part[c / 32], static_cast<int>(c % 32));
  return acc;
}

// max / count / sum(exp) of row t of z = bf16(logit * scale) over the allowed keys; every lane returns the same stats.
__device__ __forceinline__ WarpRowStats warp_softmax_stats(const uint16_t* row, const uint8_t* mask, float scale, int64_t k_len, int lane) {
  const int64_t chunks = reduce_chunks(k_len);
  float pmax[kWarpChunks], pcount[kWarpChunks];
  for (int i = 0; i < kWarpChunks; ++i) {
    const int64_t c = lane + 32 * i;
    float max_z = kLowestFloat, count = 0.0f;
    if (c < chunks) {
      const ChunkSpan sp = chunk_of(0, c, k_len);
      if (mask) {
        for (int64_t k = sp.begin; k < sp.end; ++k) {
          const bool on = mask[k] != 0;
          const float z = scaled_logit(row[k], scale);
          max_z = (on && z > max_z) ? z : max_z;
          count += on ? 1.0f : 0.0f;
        }
      } else {
        for (int64_t k = sp.begin; k < sp.end; ++k) {
          const float z = scaled_logit(row[k], scale);
          max_z = z > max_z ? z : max_z;
        }
        count = static_cast<float>(sp.end - sp.begin);
      }
    }
    pmax[i] = max_z;
    pcount[i] = count;
  }
  WarpRowStats st{kLowestFloat, 0.0f, 0.0f};
  for (int64_t c = 0; c < chunks; ++c) {
    const float m = __shfl_sync(0xffffffffu, pmax[c / 32], static_cast<int>(c % 32));
    st.max_z = m > st.max_z ? m : st.max_z;
    st.count += __shfl_sync(0xffffffffu, pcount[c / 32], static_cast<int>(c % 32));
  }
  float psum[kWarpChunks];
  for (int i = 0; i < kWarpChunks; ++i) {
    const int64_t c = lane + 32 * i;
    float acc = 0.0f;
    if (c < chunks) {
      const ChunkSpan sp = chunk_of(0, c, k_len);
      if (mask) {
        for (int64_t k = sp.begin; k < sp.end; ++k) {
          const float e = std::exp(scaled_logit(row[k], scale) - st.max_z);
          acc += mask[k] != 0 ? e : 0.0f;
        }
      } else {
        for (int64_t k = sp.begin; k < sp.end; ++k) acc += std::exp(scaled_logit(row[k], scale) - st.max_z);
      }
    }
    psum[i] = acc;
  }
  st.sum = ordered_combine_sum(psum, chunks);
  return st;
}

template <bool kProbs>
__global__ void k_softmax_warp(const uint16_t* logits, const uint8_t* allowed, uint16_t* out, float* probs, float scale, int64_t q_len,
                               int64_t heads, int64_t k_len, int64_t rows) {
  const int lane = threadIdx.x & 31;
  const int64_t t = static_cast<int64_t>(blockIdx.x) * kSoftmaxWarps + threadIdx.x / 32;
  if (t >= rows) return;
  const uint16_t* row = logits + t * k_len;
  const uint8_t* mask = allowed ? mask_row(allowed, t, q_len, heads, k_len) : nullptr;
  const WarpRowStats st = warp_softmax_stats(row, mask, scale, k_len, lane);
  const bool empty = st.count == 0.0f;
  const float uniform = 1.0f / static_cast<float>(k_len);
  for (int64_t k = lane; k < k_len; k += 32) {
    const bool on = mask ? mask[k] != 0 : true;
    const float p = std::exp(scaled_logit(row[k], scale) - st.max_z) / st.sum;
    if constexpr (kProbs) probs[t * k_len + k] = empty ? uniform : (on ? p : 0.0f);
    out[t * k_len + k] = empty ? bf16_store(uniform) : (on ? bf16_store(p) : static_cast<uint16_t>(0));
  }
}

template <bool kFromProbs>
__global__ void k_softmax_bwd_warp(const uint16_t* logits, const float* probs_in, const uint8_t* allowed, const uint16_t* grad_probs,
                                   uint16_t* grad_logits, float scale, int64_t q_len, int64_t heads, int64_t k_len, int64_t rows) {
  const int lane = threadIdx.x & 31;
  const int64_t t = static_cast<int64_t>(blockIdx.x) * kSoftmaxWarps + threadIdx.x / 32;
  if (t >= rows) return;
  const uint8_t* mask = allowed ? mask_row(allowed, t, q_len, heads, k_len) : nullptr;
  WarpRowStats st{0.0f, 1.0f, 1.0f};
  if constexpr (!kFromProbs) st = warp_softmax_stats(logits + t * k_len, mask, scale, k_len, lane);
  const bool empty = !kFromProbs && st.count == 0.0f;
  const auto prob = [&](int64_t k) {
    if constexpr (kFromProbs) return probs_in[t * k_len + k];
    return empty ? 1.0f / static_cast<float>(k_len) : std::exp(scaled_logit(logits[t * k_len + k], scale) - st.max_z) / st.sum;
  };
  const auto on_key = [&](int64_t k) {
    if constexpr (kFromProbs) return mask == nullptr || mask[k] != 0 || probs_in[t * k_len + k] != 0.0f;
    return empty || mask == nullptr || mask[k] != 0;
  };
  const int64_t chunks = reduce_chunks(k_len);
  float pdot[kWarpChunks];
  for (int i = 0; i < kWarpChunks; ++i) {
    const int64_t c = lane + 32 * i;
    float acc = 0.0f;
    if (c < chunks) {
      const ChunkSpan sp = chunk_of(0, c, k_len);
      for (int64_t k = sp.begin; k < sp.end; ++k) acc = on_key(k) ? std::fma(prob(k), bf16_load(grad_probs[t * k_len + k]), acc) : acc;
    }
    pdot[i] = acc;
  }
  const float dot = ordered_combine_sum(pdot, chunks);
  for (int64_t k = lane; k < k_len; k += 32) {
    const uint16_t g = bf16_store(bf16_load(bf16_store(prob(k) * (bf16_load(grad_probs[t * k_len + k]) - dot))) * scale);
    grad_logits[t * k_len + k] = on_key(k) ? g : static_cast<uint16_t>(0);
  }
}

// Warp-per-row launch over `rows` rows (k_len up to 32 * kWarpChunks chunks).
template <typename K, typename... Args>
void launch_softmax_warp(const char* name, int64_t rows, int64_t k_len, K kernel, Args... args) {
  if (rows <= 0) return;
  const int64_t blocks = (rows + kSoftmaxWarps - 1) / kSoftmaxWarps;
  const ::flashrt_train::profile::Scope scope("op:", name, rows * k_len);
  kernel<<<static_cast<unsigned>(blocks), 32 * kSoftmaxWarps, 0, static_cast<cudaStream_t>(::flashrt_train::compute_stream())>>>(args..., rows);
  check_launch(name);
}
bool warp_softmax_fits(int64_t k_len) { return reduce_chunks(k_len) <= 32 * kWarpChunks; }

__global__ void k_permute_blhd_bhld(const uint16_t* in, uint16_t* out, int64_t len, int64_t heads, int64_t head_dim,
                                    int64_t n) {
  const int64_t i = FRT_INDEX();  // index in the [b, h, l, d] output
  if (i >= n) return;
  const int64_t d = i % head_dim;
  const int64_t l = (i / head_dim) % len;
  const int64_t h = (i / (head_dim * len)) % heads;
  const int64_t b = i / (head_dim * len * heads);
  out[i] = in[((b * len + l) * heads + h) * head_dim + d];
}

__global__ void k_permute_bhld_blhd(const uint16_t* in, uint16_t* out, int64_t len, int64_t heads, int64_t head_dim,
                                    int64_t n) {
  const int64_t i = FRT_INDEX();  // index in the [b, l, h, d] output
  if (i >= n) return;
  const int64_t d = i % head_dim;
  const int64_t h = (i / head_dim) % heads;
  const int64_t l = (i / (head_dim * heads)) % len;
  const int64_t b = i / (head_dim * heads * len);
  out[i] = in[((b * heads + h) * len + l) * head_dim + d];
}

// ---- inputs --------------------------------------------------------------------------------------
__global__ void k_embedding_gather(const uint16_t* table, const int64_t* ids, uint16_t* out, int64_t dim, int64_t n) {
  const int64_t i = FRT_INDEX();
  if (i < n) out[i] = table[ids[i / dim] * dim + i % dim];
}

template <typename In, typename Out>
__global__ void k_im2col(const In* images, Out* out, int64_t channels, int64_t size, int64_t patch, int64_t n) {
  const int64_t i = FRT_INDEX();
  if (i >= n) return;
  const int64_t grid = size / patch;
  const int64_t patch_elems = channels * patch * patch;
  const int64_t e = i % patch_elems;
  const int64_t p = (i / patch_elems) % (grid * grid);
  const int64_t b = i / (patch_elems * grid * grid);
  const int64_t kx = e % patch;
  const int64_t ky = (e / patch) % patch;
  const int64_t c = e / (patch * patch);
  const int64_t py = p / grid, px = p % grid;
  out[i] = store_as<Out>(load_f32(images[((b * channels + c) * size + (py * patch + ky)) * size + (px * patch + kx)]));
}

template <typename A, typename O>
__global__ void k_blend_actions_noise(const A* actions, const float* noise, const float* time, float a0, float a1, float n0, float n1,
                                      O* out, int64_t per_sample, int64_t n) {
  const int64_t i = FRT_INDEX();
  if (i >= n) return;
  const float t = time ? time[i / per_sample] : 1.0f;
  const float alpha = a0 + a1 * t, beta = n0 + n1 * t;
  if constexpr (std::is_same_v<O, float>) {
    // Kept in fp32: the two products and the sum round separately, as the host's three tensor ops do.
    out[i] = __fadd_rn(__fmul_rn(beta, noise[i]), __fmul_rn(alpha, load_f32(actions[i])));
  } else {
    out[i] = bf16_store(alpha * load_f32(actions[i]) + beta * noise[i]);
  }
}

template <typename A, typename P>
__global__ void k_squared_error(const P* pi, const A* actions, const float* noise, int target, bool accumulate, float* out,
                                int64_t n) {
  const int64_t i = FRT_INDEX();
  if (i >= n) return;
  const float a = load_f32(actions[i]);
  const float ref = target == 0 ? a : noise[i] - a;
  const float d = load_f32(pi[i]) - ref;
  out[i] = accumulate ? out[i] + d * d : d * d;
}

// ---- backward --------------------------------------------------------------------------------------
constexpr float kGeluBeta = 0.7978845608028654f;  // sqrt(2 / pi)
constexpr float kGeluKappa = 0.044715f;

__global__ void k_gelu_tanh_bwd(const uint16_t* x, const uint16_t* grad_out, uint16_t* grad_in, int64_t n) {
  const int64_t i = FRT_INDEX();
  if (i >= n) return;
  const float v = bf16_load(x[i]);
  const float x_sq = v * v;
  const float t = std::tanh(kGeluBeta * (v + kGeluKappa * x_sq * v));
  const float left_derivative = 0.5f * (1.0f + t);
  const float right_derivative = 0.5f * v * (1.0f - t * t) * kGeluBeta * (1.0f + 3.0f * kGeluKappa * x_sq);
  grad_in[i] = bf16_store(bf16_load(grad_out[i]) * (left_derivative + right_derivative));
}

// GeGLU product gelu_tanh(gate) * up and its backward in one pass each, with exactly the per-element arithmetic and
// bf16 rounding points of gelu_tanh_bf16 -> mul_bf16 (forward) and mul_bf16, mul_bf16 -> gelu_tanh_backward_bf16
// (backward), so no gelu output tensor is kept.
__global__ void k_geglu(const uint16_t* gate, const uint16_t* up, uint16_t* out, int64_t n) {
  const int64_t i = FRT_INDEX();
  if (i >= n) return;
  const float x = bf16_load(gate[i]);
  const float inner = 0.7978845608028654f * (x + 0.044715f * (x * x * x));
  const uint16_t act = bf16_store(0.5f * x * (1.0f + std::tanh(inner)));
  out[i] = bf16_store(bf16_load(act) * bf16_load(up[i]));
}

__global__ void k_geglu_bwd(const uint16_t* gate, const uint16_t* up, const uint16_t* grad_out, uint16_t* grad_up, uint16_t* grad_gate,
                            int64_t n) {
  const int64_t i = FRT_INDEX();
  if (i >= n) return;
  // All inputs are read before any output is written, so grad_up may alias up and grad_gate may alias gate or grad_out.
  const float d = bf16_load(grad_out[i]);
  const float x = bf16_load(gate[i]);
  const float u = bf16_load(up[i]);
  const float inner = 0.7978845608028654f * (x + 0.044715f * (x * x * x));
  const uint16_t act = bf16_store(0.5f * x * (1.0f + std::tanh(inner)));
  grad_up[i] = bf16_store(d * bf16_load(act));
  const uint16_t d_act = bf16_store(d * u);
  const float x_sq = x * x;
  const float t = std::tanh(kGeluBeta * (x + kGeluKappa * x_sq * x));
  const float left_derivative = 0.5f * (1.0f + t);
  const float right_derivative = 0.5f * x * (1.0f - t * t) * kGeluBeta * (1.0f + 3.0f * kGeluKappa * x_sq);
  grad_gate[i] = bf16_store(bf16_load(d_act) * (left_derivative + right_derivative));
}

template <typename T>
__global__ void k_silu_bwd(const T* x, const T* grad_out, T* grad_in, int64_t n) {
  const int64_t i = FRT_INDEX();
  if (i >= n) return;
  const float v = load_f32(x[i]);
  const float sigmoid = 1.0f / (1.0f + std::exp(-v));
  grad_in[i] = store_as<T>(load_f32(grad_out[i]) * sigmoid * (1.0f + v * (1.0f - sigmoid)));
}

// dx = r * g - (r^3 / D) * x * sum(g * x), g = dy * (1 + s); s = weight[d] (len = 0) or the row's AdaRMS scale.
// sum_gx comes from the RowRmsGx reduction. grad_x may alias grad_out.
template <typename S>
__global__ void k_rms_bwd_dx(const uint16_t* x, const float* inv, const S* scale, const uint16_t* grad_out, const float* sum_gx,
                             uint16_t* grad_x, int64_t len, int64_t dim, int64_t n) {
  const int64_t i = FRT_INDEX();
  if (i >= n) return;
  const int64_t r = i / dim, d = i % dim;
  const S* sc = len > 0 ? scale + (r / len) * 3 * dim : scale;
  const float rr = inv[r];
  const float g = bf16_load(grad_out[i]) * (1.0f + load_f32(sc[d]));
  const float coef = rr * rr * rr / static_cast<float>(dim) * sum_gx[r];
  grad_x[i] = bf16_store(std::fma(rr, g, -(coef * bf16_load(x[i]))));  // the contraction written out
}

// d scale = sum_l dy * x_hat, d shift = sum_l dy, d gate = grad_gate
template <typename M>
__global__ void k_ada_bwd_mod(const uint16_t* x, const float* inv, const uint16_t* grad_out, const uint16_t* grad_gate,
                              M* grad_modulation, int64_t len, int64_t dim, int64_t n) {
  const int64_t i = FRT_INDEX();
  if (i >= n) return;
  const int64_t b = i / dim, d = i % dim;
  float d_scale = 0.0f, d_shift = 0.0f;
  for (int64_t l = 0; l < len; ++l) {
    const int64_t r = b * len + l;
    const float dy = bf16_load(grad_out[r * dim + d]);
    d_scale += dy * (bf16_load(x[r * dim + d]) * inv[r]);
    d_shift += dy;
  }
  grad_modulation[b * 3 * dim + d] = store_as<M>(d_scale);
  grad_modulation[b * 3 * dim + dim + d] = store_as<M>(d_shift);
  grad_modulation[b * 3 * dim + 2 * dim + d] = store_as<M>(bf16_load(grad_gate[b * dim + d]));
}

// dx = inv * (g - mean(g) - x_hat * mean(g * x_hat)), g = dy * w; sums from the RowLnSums reduction.
// grad_x may alias grad_out.
__global__ void k_ln_bwd_dx(const uint16_t* x, const float* mean, const float* inv, const uint16_t* weight, const uint16_t* grad_out,
                            const float* sum_g, const float* sum_gx, uint16_t* grad_x, int64_t dim, int64_t n) {
  const int64_t i = FRT_INDEX();
  if (i >= n) return;
  const int64_t r = i / dim, d = i % dim;
  const float g = bf16_load(grad_out[i]) * bf16_load(weight[d]);
  const float x_hat = (bf16_load(x[i]) - mean[r]) * inv[r];
  const float mean_g = sum_g[r] / static_cast<float>(dim), mean_gx = sum_gx[r] / static_cast<float>(dim);
  grad_x[i] = bf16_store(inv[r] * std::fma(-x_hat, mean_gx, g - mean_g));  // the contraction written out
}

// dx_d = dy_d cos_d + (d < half ? dy_{d+half} sin_{d+half} : -dy_{d-half} sin_{d-half})
__global__ void k_rope_bwd(const uint16_t* grad_out, const uint16_t* cos, const uint16_t* sin, uint16_t* grad_in, int64_t len,
                           int64_t heads, int64_t head_dim, int64_t n) {
  const int64_t i = FRT_INDEX();
  if (i >= n) return;
  const int64_t d = i % head_dim;
  const int64_t l = (i / (head_dim * heads)) % len;
  const int64_t b = i / (head_dim * heads * len);
  const int64_t half = head_dim / 2;
  const int64_t t = (b * len + l) * head_dim;
  const float direct = bf16_load(grad_out[i]) * bf16_load(cos[t + d]);
  const float rotated = d < half ? bf16_load(grad_out[i + half]) * bf16_load(sin[t + d + half])
                                 : -bf16_load(grad_out[i - half]) * bf16_load(sin[t + d - half]);
  grad_in[i] = bf16_store(direct + rotated);
}

// d gate = sum over the sequence of (grad_out * y): the host forms the bf16 product tensor and reduces it, so each
// product rounds to bf16 before the sum (the sum accumulates in fp32 there; in double here, below bf16 resolution).
__global__ void k_gated_residual_bwd_gate(const uint16_t* grad_out, const uint16_t* y, uint16_t* grad_gate, int64_t len,
                                          int64_t dim, int64_t n) {
  const int64_t i = FRT_INDEX();
  if (i >= n) return;
  const int64_t b = i / dim, d = i % dim;
  double acc = 0.0;
  for (int64_t l = 0; l < len; ++l) {
    const int64_t e = (b * len + l) * dim + d;
    acc += bf16_load(bf16_store(bf16_load(grad_out[e]) * bf16_load(y[e])));
  }
  grad_gate[i] = bf16_store(static_cast<float>(acc));
}

__global__ void k_gated_residual_bwd_y(const uint16_t* grad_out, const uint16_t* gate, uint16_t* grad_y, int64_t len, int64_t dim,
                                       int64_t n) {
  const int64_t i = FRT_INDEX();
  if (i >= n) return;
  const int64_t b = i / (len * dim), d = i % dim;
  grad_y[i] = bf16_store(bf16_load(grad_out[i]) * bf16_load(gate[b * dim + d]));
}

__global__ void k_embedding_bwd(const uint16_t* grad, const int64_t* unique_ids, const int64_t* offsets, const int64_t* order,
                                const int64_t* unique_count, uint16_t* table_grad, int64_t dim, int64_t n) {
  const int64_t i = FRT_INDEX();
  if (i >= n) return;
  const int64_t u = i / dim, d = i % dim;
  if (u >= unique_count[0]) return;
  double acc = 0.0;
  for (int64_t j = offsets[u]; j < offsets[u + 1]; ++j) acc += bf16_load(grad[order[j] * dim + d]);
  const int64_t e = unique_ids[u] * dim + d;
  table_grad[e] = bf16_store(static_cast<float>(bf16_load(table_grad[e]) + acc));
}

template <typename A, typename P>
__global__ void k_squared_error_bwd(const P* pi, const A* actions, const float* noise, int target, float scale, P* grad,
                                    int64_t n) {
  const int64_t i = FRT_INDEX();
  if (i >= n) return;
  const float a = load_f32(actions[i]);
  const float ref = target == 0 ? a : noise[i] - a;
  grad[i] = store_as<P>(scale * (load_f32(pi[i]) - ref));
}

// ---- optimizer -----------------------------------------------------------------------------------------
// 16-byte vectors of the flat buffers: 8 bf16 or 4 f32 per thread, so the memory-bound optimizer kernels run at bandwidth.
template <typename T>
struct Vec16;
template <>
struct Vec16<uint16_t> {
  static constexpr int kN = 8;
  __device__ static void load(const uint16_t* p, float* out) {
    const uint4 v = *reinterpret_cast<const uint4*>(p);
    const uint32_t w[4] = {v.x, v.y, v.z, v.w};
    for (int i = 0; i < 4; ++i) {
      out[2 * i] = bf16_load(static_cast<uint16_t>(w[i] & 0xffffu));
      out[2 * i + 1] = bf16_load(static_cast<uint16_t>(w[i] >> 16));
    }
  }
  __device__ static void store(uint16_t* p, const float* in) {
    uint32_t w[4];
    for (int i = 0; i < 4; ++i) w[i] = static_cast<uint32_t>(bf16_store(in[2 * i])) | (static_cast<uint32_t>(bf16_store(in[2 * i + 1])) << 16);
    *reinterpret_cast<uint4*>(p) = make_uint4(w[0], w[1], w[2], w[3]);
  }
};
template <>
struct Vec16<float> {
  static constexpr int kN = 4;
  __device__ static void load(const float* p, float* out) {
    const float4 v = *reinterpret_cast<const float4*>(p);
    out[0] = v.x;
    out[1] = v.y;
    out[2] = v.z;
    out[3] = v.w;
  }
  __device__ static void store(float* p, const float* in) { *reinterpret_cast<float4*>(p) = make_float4(in[0], in[1], in[2], in[3]); }
};

constexpr int kReduceBlock = 256;

// Sum of squares over [begin[t], end[t]) by one block per task: threads stride over the range in 16-byte vectors
// (coalesced), accumulate in fp64, and reduce through shared memory. Ranges start on 16-byte boundaries (parameters are
// 64-byte aligned, tasks are multiples of 4096 elements); a tail shorter than a vector is read element by element.
template <typename T>
__global__ void k_range_sum_squares(const T* x, const int64_t* begin, const int64_t* end, double* out) {
  constexpr int kN = Vec16<T>::kN;
  const int64_t t = blockIdx.x, b = begin[t], e = end[t];
  const int64_t vectors = (e - b) / kN;
  double acc = 0.0;
  for (int64_t j = threadIdx.x; j < vectors; j += blockDim.x) {
    float v[kN];
    Vec16<T>::load(x + b + j * kN, v);
    for (int i = 0; i < kN; ++i) acc += static_cast<double>(v[i]) * v[i];
  }
  for (int64_t i = b + vectors * kN + threadIdx.x; i < e; i += blockDim.x) {
    const double v = load_f32(x[i]);
    acc += v * v;
  }
  __shared__ double sh[kReduceBlock];
  sh[threadIdx.x] = acc;
  __syncthreads();
  for (int s = kReduceBlock / 2; s > 0; s >>= 1) {
    if (threadIdx.x < s) sh[threadIdx.x] += sh[threadIdx.x + s];
    __syncthreads();
  }
  if (threadIdx.x == 0) out[t] = sh[0];
}

__global__ void k_range_sum_f64(const double* values, const int64_t* first, const int64_t* last, double* out, int64_t ranges) {
  const int64_t r = FRT_INDEX();
  if (r >= ranges) return;
  double acc = 0.0;
  for (int64_t i = first[r]; i < last[r]; ++i) acc += values[i];
  out[r] = acc;
}

// Mirrors ATen adam_math (torch 2.8) for bf16 parameters: opmath_t = float; lr, betas, weight_decay and eps are double;
// the bias corrections are computed in double and enter the update as opmath_t (float), so sqrt(v) / bc2_sqrt is a
// float division. Loop-invariant subexpressions (lr * weight_decay, 1 - beta, lr / bias_correction1) are evaluated on
// the host with the same types and order. grad_scale applies the clip coefficient exactly as an in-place bf16
// `grad *= coefficient` would (bf16 round trip, exact for 1).
// decay = false when lr * weight_decay < 2^-27: for finite p the exact p - lr * wd * p lies within 2^-27 |p| of p,
// less than half the float spacing around p, so the float result is p itself; `p + 0.0f` keeps ATen's -0 -> +0.
// The moment updates spell out the multiply-add contraction torch's build uses (the second product fused with the
// add; tools/adamw_contraction_probe.cpp: 0 mismatches vs torch, the other forms differ where m nearly cancels), so
// the result does not depend on how this compiler would contract the expression.
struct FusedAdamW {
  float grad_scale;
  bool decay;
  double lr_weight_decay, beta1, one_minus_beta1, beta2, one_minus_beta2, eps;
  float step_size, bias_correction2_sqrt;
  // p, m, v: the element's current values (fp32 of the bf16 codes), updated in place; g_raw the unscaled gradient.
  __device__ __forceinline__ void operator()(float& p, float g_raw, float& m, float& v) const {
    const float g = bf16_load(bf16_store(g_raw * grad_scale));
    if (decay) {
      p -= lr_weight_decay * p;
    } else {
      p = p + 0.0f;
    }
    m = std::fma(one_minus_beta1, static_cast<double>(g), beta1 * m);
    v = std::fma(one_minus_beta2 * g, static_cast<double>(g), beta2 * v);
    const float denom = (std::sqrt(v) / bias_correction2_sqrt) + eps;
    p -= step_size * m / denom;
  }
};

// Element-wise update of a flat run: one 16-byte vector of each of param / grad / exp_avg / exp_avg_sq per thread, the
// per-element math in `Update` (FusedAdamW or ForeachAdamW<T>); results round to T on the store.
template <typename T, typename Update>
__global__ void k_adamw_vec(T* param, const T* grad, T* exp_avg, T* exp_avg_sq, Update update, int64_t vectors) {
  constexpr int kN = Vec16<T>::kN;
  const int64_t j = FRT_INDEX();
  if (j >= vectors) return;
  const int64_t o = j * kN;
  float p[kN], g[kN], m[kN], v[kN];
  Vec16<T>::load(param + o, p);
  Vec16<T>::load(grad + o, g);
  Vec16<T>::load(exp_avg + o, m);
  Vec16<T>::load(exp_avg_sq + o, v);
  for (int i = 0; i < kN; ++i) update(p[i], g[i], m[i], v[i]);
  Vec16<T>::store(param + o, p);
  Vec16<T>::store(exp_avg + o, m);
  Vec16<T>::store(exp_avg_sq + o, v);
}

// The same, one element per thread (the tail of a run).
template <typename T, typename Update>
__global__ void k_adamw_elem(T* param, const T* grad, T* exp_avg, T* exp_avg_sq, Update update, int64_t n) {
  const int64_t i = FRT_INDEX();
  if (i >= n) return;
  float p = load_f32(param[i]), m = load_f32(exp_avg[i]), v = load_f32(exp_avg_sq[i]);
  update(p, load_f32(grad[i]), m, v);
  param[i] = store_as<T>(p);
  exp_avg[i] = store_as<T>(m);
  exp_avg_sq[i] = store_as<T>(v);
}

// torch's foreach AdamW (torch/optim/adam.py _multi_tensor_adam, non-capturable) as a sequence of list ops, each in
// fp32 opmath and rounded to the tensor dtype T; the scalars enter as opmath_t (float). The multiply-adds are written
// as the fused form nvcc produces for ATen's `a + scalar * op(b, c)` and `self + weight * (end - self)`.
template <typename T>
struct ForeachAdamW {
  float grad_scale;
  bool decay;
  float decay_factor, lerp_weight, beta2, one_minus_beta2, bias_correction2_sqrt, eps, step_size;
  __device__ __forceinline__ void operator()(float& p, float g_raw, float& m, float& v) const {
    const auto round = [](float x) { return load_f32(store_as<T>(x)); };
    const float g = round(g_raw * grad_scale);
    if (decay) p = round(p * decay_factor);
    m = round(std::fma(lerp_weight, g - m, m));
    v = round(v * beta2);
    v = round(std::fma(one_minus_beta2, g * g, v));
    float denom = round(std::sqrt(v));
    denom = round(denom / bias_correction2_sqrt);
    denom = round(denom + eps);
    p = std::fma(step_size, m / denom, p);  // rounds to T on the store
  }
};

// A run of n elements of T: the 16-byte-vector kernel over the aligned part, the element kernel over the tail.
template <typename T, typename Update>
void adamw_run(T* param, const T* grad, T* exp_avg, T* exp_avg_sq, int64_t n, const Update& update) {
  constexpr int kN = Vec16<T>::kN;
  const bool aligned = (reinterpret_cast<uintptr_t>(param) | reinterpret_cast<uintptr_t>(grad) | reinterpret_cast<uintptr_t>(exp_avg) |
                        reinterpret_cast<uintptr_t>(exp_avg_sq)) % 16 == 0;
  const int64_t vectors = aligned ? n / kN : 0;
  FRT_LAUNCH((k_adamw_vec<T, Update>), vectors, param, grad, exp_avg, exp_avg_sq, update);
  const int64_t done = vectors * kN;
  FRT_LAUNCH((k_adamw_elem<T, Update>), n - done, param + done, grad + done, exp_avg + done, exp_avg_sq + done, update);
}

// One block per task on the compute stream (the norm reduction; tasks may exceed the 1-D grid FRT_LAUNCH tiles).
template <typename K, typename... Args>
void launch_blocks(const char* name, int64_t blocks, K kernel, Args... args) {
  if (blocks <= 0) return;
  const ::flashrt_train::profile::Scope scope("op:", name, blocks);
  kernel<<<static_cast<unsigned>(blocks), kReduceBlock, 0, static_cast<cudaStream_t>(::flashrt_train::compute_stream())>>>(args...);
  check_launch(name);
}

}  // namespace

void range_sum_squares_bf16(const uint16_t* x, const int64_t* begin, const int64_t* end, double* out, int64_t tasks) {
  launch_blocks("k_range_sum_squares<uint16_t>", tasks, k_range_sum_squares<uint16_t>, x, begin, end, out);
}

void range_sum_squares_f32(const float* x, const int64_t* begin, const int64_t* end, double* out, int64_t tasks) {
  launch_blocks("k_range_sum_squares<float>", tasks, k_range_sum_squares<float>, x, begin, end, out);
}

void adamw_step_foreach(DType dtype, void* param, const void* grad, void* exp_avg, void* exp_avg_sq, int64_t n, float grad_scale, double lr,
                        double beta1, double beta2, double eps, double weight_decay, int64_t step) {
  // python-float hyperparameters as the list ops receive them (opmath float); bias corrections from double like the host
  const double bias_correction1 = 1.0 - std::pow(beta1, static_cast<double>(step));
  const double bias_correction2 = 1.0 - std::pow(beta2, static_cast<double>(step));
  const float step_size = static_cast<float>((lr / bias_correction1) * -1.0);
  const float bc2_sqrt = static_cast<float>(std::pow(bias_correction2, 0.5));
  const bool decay = weight_decay != 0.0;
  const float decay_factor = static_cast<float>(1.0 - lr * weight_decay);
  const float lerp_weight = static_cast<float>(1.0 - beta1), beta2_f = static_cast<float>(beta2), omb2 = static_cast<float>(1.0 - beta2);
  const float eps_f = static_cast<float>(eps);
  if (dtype == DType::F32) {
    const ForeachAdamW<float> update{grad_scale, decay, decay_factor, lerp_weight, beta2_f, omb2, bc2_sqrt, eps_f, step_size};
    adamw_run(static_cast<float*>(param), static_cast<const float*>(grad), static_cast<float*>(exp_avg), static_cast<float*>(exp_avg_sq), n, update);
  } else if (dtype == DType::BF16) {
    // clip_grad_norm_'s in-place multiply of a bf16 gradient by its 0-dim f32 coefficient computes in bf16: the
    // coefficient is rounded to bf16 first (a bf16 coefficient, the all-bf16 case, is unchanged).
    const float scale_bf16 = bf16_to_f32(f32_to_bf16(grad_scale));
    const ForeachAdamW<uint16_t> update{scale_bf16, decay, decay_factor, lerp_weight, beta2_f, omb2, bc2_sqrt, eps_f, step_size};
    adamw_run(static_cast<uint16_t*>(param), static_cast<const uint16_t*>(grad), static_cast<uint16_t*>(exp_avg), static_cast<uint16_t*>(exp_avg_sq), n,
              update);
  } else {
    throw std::runtime_error("adamw_step_foreach: dtype must be bf16 or f32");
  }
}

void range_sum_f64(const double* values, const int64_t* first, const int64_t* last, double* out, int64_t ranges) {
  FRT_LAUNCH(k_range_sum_f64, ranges, values, first, last, out);
}

void adamw_step_bf16(uint16_t* param, const uint16_t* grad, uint16_t* exp_avg, uint16_t* exp_avg_sq, int64_t n, float grad_scale, double lr,
                     double beta1, double beta2, double eps, double weight_decay, double bias_correction1,
                     double bias_correction2_sqrt) {
  // FusedAdamMathFunctor hands the double bias corrections to adam_math as opmath_t (float).
  const float bc1 = static_cast<float>(bias_correction1), bc2_sqrt = static_cast<float>(bias_correction2_sqrt);
  const float step_size = static_cast<float>(lr / bc1);
  const double lr_weight_decay = lr * weight_decay;
  const bool decay = !(std::fabs(lr_weight_decay) < 0x1p-27);
  const FusedAdamW update{grad_scale, decay, lr_weight_decay, beta1, 1 - beta1, beta2, 1 - beta2, eps, step_size, bc2_sqrt};
  adamw_run(param, grad, exp_avg, exp_avg_sq, n, update);
}

void gelu_tanh_backward_bf16(const uint16_t* x, const uint16_t* grad_out, uint16_t* grad_in, int64_t n) {
  FRT_LAUNCH(k_gelu_tanh_bwd, n, x, grad_out, grad_in);
}

void geglu_bf16(const uint16_t* gate, const uint16_t* up, uint16_t* out, int64_t n) { FRT_LAUNCH(k_geglu, n, gate, up, out); }

void geglu_backward_bf16(const uint16_t* gate, const uint16_t* up, const uint16_t* grad_out, uint16_t* grad_up, uint16_t* grad_gate,
                         int64_t n) {
  FRT_LAUNCH(k_geglu_bwd, n, gate, up, grad_out, grad_up, grad_gate);
}

void silu_backward_bf16(const uint16_t* x, const uint16_t* grad_out, uint16_t* grad_in, int64_t n) {
  FRT_LAUNCH(k_silu_bwd<uint16_t>, n, x, grad_out, grad_in);
}

void silu_backward_f32(const float* x, const float* grad_out, float* grad_in, int64_t n) {
  FRT_LAUNCH(k_silu_bwd<float>, n, x, grad_out, grad_in);
}

namespace {

// Grow-only device scratch for reduction intermediates. Leaked on purpose so static destruction never races CUDA
// runtime teardown; growth frees through cudaFree, which synchronizes, so queued kernels never see a freed buffer.
enum ScratchSlot { kRowA, kRowB, kRowC, kRowD, kStatsA, kStatsB, kScratchSlots };

float* scratch(ScratchSlot slot, int64_t count) {
  static DeviceBuffer* buffers = new DeviceBuffer[kScratchSlots];
  const size_t bytes = static_cast<size_t>(count > 0 ? count : 1) * sizeof(float);
  if (buffers[slot].nbytes() < bytes) buffers[slot] = DeviceBuffer(bytes);
  return static_cast<float*>(buffers[slot].data());
}

// Per-row softmax statistics (max and count of allowed z, sum(exp(z - max))) in scratch rows A, B, C.
struct SoftmaxStats {
  float* max_z;
  float* count;
  float* sum;
};

// Launches k_row_reduce<Fn> over `rows` rows with fn.chunks partials of Fn::kOut values each.
template <typename Fn>
void row_reduce(const char* name, int64_t rows, const Fn& fn) {
  if (rows <= 0) return;
  const int64_t threads = std::min<int64_t>(1024, (fn.chunks + 31) / 32 * 32);
  const size_t shared = static_cast<size_t>(Fn::kOut) * static_cast<size_t>(fn.chunks) * sizeof(float);
  if (shared > size_t{48} << 10) {
    static std::map<const void*, bool> raised;  // one attribute call per instantiation
    const void* fnptr = reinterpret_cast<const void*>(&k_row_reduce<Fn>);
    if (!raised[fnptr]) {
      if (cudaFuncSetAttribute(k_row_reduce<Fn>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(shared)) != cudaSuccess) {
        throw std::runtime_error(std::string(name) + ": reduction needs " + std::to_string(shared) + " bytes of shared memory");
      }
      raised[fnptr] = true;
    }
  }
  const ::flashrt_train::profile::Scope scope("op:", name, rows * fn.chunks);
  k_row_reduce<Fn><<<static_cast<unsigned>(rows), static_cast<unsigned>(threads), shared, static_cast<cudaStream_t>(::flashrt_train::compute_stream())>>>(fn);
  check_launch(name);
}

SoftmaxStats softmax_stats(const uint16_t* logits, const uint8_t* allowed, float scale, int64_t rows, int64_t q_len, int64_t heads,
                           int64_t k_len) {
  const int64_t chunks = reduce_chunks(k_len);
  const SoftmaxStats s{scratch(kRowA, rows), scratch(kRowB, rows), scratch(kRowC, rows)};
  row_reduce("softmax.max_count", rows, SoftmaxMaxCount{chunks, k_len, q_len, heads, logits, allowed, scale, s.max_z, s.count});
  row_reduce("softmax.expsum", rows, SoftmaxExpSum{chunks, k_len, q_len, heads, logits, allowed, s.max_z, scale, s.sum});
  return s;
}

}  // namespace

void row_inv_rms(const uint16_t* x, float* inv, float eps, int64_t rows, int64_t dim) {
  row_reduce("row_inv_rms", rows, RowInvRms{reduce_chunks(dim), dim, x, inv, eps});
}

namespace {

const char* require_param_dtype(const DTensor& t, const char* what) {
  if (t.dtype != DType::BF16 && t.dtype != DType::F32) throw std::runtime_error(std::string(what) + " must be bf16 or f32");
  return what;
}

template <typename W, typename G>
void rms_norm_backward_impl(const uint16_t* x, const float* inv, const W* weight, const uint16_t* grad_out, uint16_t* grad_x, G* grad_weight,
                            int64_t rows, int64_t dim) {
  row_reduce("rms_norm.dw", dim, RmsDwAccumulate<G>{reduce_chunks(rows), rows, dim, x, inv, grad_out, grad_weight});
  float* sum_gx = scratch(kRowA, rows);
  row_reduce("rms_norm.gx", rows, RowRmsGx<W>{reduce_chunks(dim), dim, 0, x, weight, grad_out, sum_gx});
  FRT_LAUNCH(k_rms_bwd_dx<W>, rows * dim, x, inv, weight, grad_out, sum_gx, grad_x, int64_t{0}, dim);
}

template <typename M>
void ada_rms_norm_backward_impl(const uint16_t* x, const float* inv, const M* modulation, const uint16_t* grad_out, const uint16_t* grad_gate,
                                uint16_t* grad_x, M* grad_modulation, int64_t batch, int64_t len, int64_t dim) {
  FRT_LAUNCH(k_ada_bwd_mod<M>, batch * dim, x, inv, grad_out, grad_gate, grad_modulation, len, dim);
  const int64_t rows = batch * len;
  float* sum_gx = scratch(kRowA, rows);
  row_reduce("ada_rms_norm.gx", rows, RowRmsGx<M>{reduce_chunks(dim), dim, len, x, modulation, grad_out, sum_gx});
  FRT_LAUNCH(k_rms_bwd_dx<M>, rows * dim, x, inv, modulation, grad_out, sum_gx, grad_x, len, dim);
}

}  // namespace

void rms_norm_backward_bf16(const uint16_t* x, const float* inv, const uint16_t* weight, const uint16_t* grad_out,
                            uint16_t* grad_x, uint16_t* grad_weight, int64_t rows, int64_t dim) {
  rms_norm_backward_impl(x, inv, weight, grad_out, grad_x, grad_weight, rows, dim);
}

void rms_norm_backward_bf16(const uint16_t* x, const float* inv, const DTensor& weight, const uint16_t* grad_out, uint16_t* grad_x,
                            const DTensor& grad_weight, int64_t rows, int64_t dim) {
  require_param_dtype(weight, "rms_norm weight");
  if (grad_weight.dtype != weight.dtype) throw std::runtime_error("rms_norm_backward: grad_weight dtype must match the weight");
  if (weight.dtype == DType::F32) {
    rms_norm_backward_impl(x, inv, weight.as<float>(), grad_out, grad_x, grad_weight.as<float>(), rows, dim);
  } else {
    rms_norm_backward_impl(x, inv, weight.as<uint16_t>(), grad_out, grad_x, grad_weight.as<uint16_t>(), rows, dim);
  }
}

void ada_rms_norm_backward_bf16(const uint16_t* x, const float* inv, const uint16_t* modulation, const uint16_t* grad_out,
                                const uint16_t* grad_gate, uint16_t* grad_x, uint16_t* grad_modulation, int64_t batch,
                                int64_t len, int64_t dim) {
  ada_rms_norm_backward_impl(x, inv, modulation, grad_out, grad_gate, grad_x, grad_modulation, batch, len, dim);
}

void ada_rms_norm_backward_bf16(const uint16_t* x, const float* inv, const DTensor& modulation, const uint16_t* grad_out,
                                const uint16_t* grad_gate, uint16_t* grad_x, const DTensor& grad_modulation, int64_t batch, int64_t len,
                                int64_t dim) {
  require_param_dtype(modulation, "ada_rms_norm modulation");
  if (grad_modulation.dtype != modulation.dtype) throw std::runtime_error("ada_rms_norm_backward: grad_modulation dtype must match");
  if (modulation.dtype == DType::F32) {
    ada_rms_norm_backward_impl(x, inv, modulation.as<float>(), grad_out, grad_gate, grad_x, grad_modulation.as<float>(), batch, len, dim);
  } else {
    ada_rms_norm_backward_impl(x, inv, modulation.as<uint16_t>(), grad_out, grad_gate, grad_x, grad_modulation.as<uint16_t>(), batch, len,
                               dim);
  }
}

void row_mean_inv_std(const uint16_t* x, float* mean, float* inv, float eps, int64_t rows, int64_t dim) {
  const int64_t chunks = reduce_chunks(dim);
  row_reduce("row_mean", rows, RowMean{chunks, dim, x, mean});
  row_reduce("row_centered_inv_std", rows, RowCenteredInvStd{chunks, dim, x, mean, inv, eps});
}

void layer_norm_backward_bf16(const uint16_t* x, const float* mean, const float* inv, const uint16_t* weight,
                              const uint16_t* grad_out, uint16_t* grad_x, uint16_t* grad_weight, uint16_t* grad_bias,
                              int64_t rows, int64_t dim) {
  row_reduce("layer_norm.dw_db", dim, LnWbAccumulate{reduce_chunks(rows), rows, dim, x, mean, inv, grad_out, grad_weight, grad_bias});
  float* sum_g = scratch(kRowA, rows);
  float* sum_gx = scratch(kRowB, rows);
  row_reduce("layer_norm.sums", rows, RowLnSums{reduce_chunks(dim), dim, x, mean, inv, weight, grad_out, sum_g, sum_gx});
  FRT_LAUNCH(k_ln_bwd_dx, rows * dim, x, mean, inv, weight, grad_out, sum_g, sum_gx, grad_x, dim);
}

void rope_backward_bf16(const uint16_t* grad_out, const uint16_t* cos, const uint16_t* sin, uint16_t* grad_in, int64_t batch,
                        int64_t len, int64_t heads, int64_t head_dim) {
  FRT_LAUNCH(k_rope_bwd, batch * len * heads * head_dim, grad_out, cos, sin, grad_in, len, heads, head_dim);
}

void masked_softmax_backward_bf16(const uint16_t* logits, const uint8_t* allowed, const uint16_t* grad_probs,
                                  uint16_t* grad_logits, float scale, int64_t batch, int64_t q_len, int64_t heads,
                                  int64_t k_len) {
  const int64_t rows = batch * q_len * heads, chunks = reduce_chunks(k_len);
  if (warp_softmax_fits(k_len)) {
    launch_softmax_warp("softmax_bwd_warp", rows, k_len, k_softmax_bwd_warp<false>, logits, static_cast<const float*>(nullptr), allowed, grad_probs,
                        grad_logits, scale, q_len, heads, k_len);
    return;
  }
  const SoftmaxStats s = softmax_stats(logits, allowed, scale, rows, q_len, heads, k_len);
  float* dot = scratch(kRowD, rows);
  row_reduce("softmax.dot", rows, SoftmaxDot{chunks, k_len, q_len, heads, logits, allowed, s.max_z, s.count, s.sum, grad_probs, scale, dot});
  FRT_LAUNCH(k_softmax_bwd_out, rows * k_len, logits, allowed, s.max_z, s.count, s.sum, dot, grad_probs, grad_logits, scale, q_len, heads,
              k_len);
}

void masked_softmax_backward_from_probs_bf16(const float* probs, const uint8_t* allowed, const uint16_t* grad_probs, uint16_t* grad_logits,
                                             float scale, int64_t batch, int64_t q_len, int64_t heads, int64_t k_len) {
  const int64_t rows = batch * q_len * heads, chunks = reduce_chunks(k_len);
  if (warp_softmax_fits(k_len)) {
    launch_softmax_warp("softmax_bwd_warp_probs", rows, k_len, k_softmax_bwd_warp<true>, static_cast<const uint16_t*>(nullptr), probs, allowed,
                        grad_probs, grad_logits, scale, q_len, heads, k_len);
    return;
  }
  float* dot = scratch(kRowD, rows);
  row_reduce("softmax.probs_dot", rows, ProbsDot{chunks, k_len, q_len, heads, probs, allowed, grad_probs, dot});
  FRT_LAUNCH(k_softmax_bwd_from_probs, rows * k_len, probs, allowed, dot, grad_probs, grad_logits, scale, q_len, heads, k_len);
}

void gated_residual_backward_bf16(const uint16_t* grad_out, const uint16_t* y, const uint16_t* gate, uint16_t* grad_y,
                                  uint16_t* grad_gate, int64_t batch, int64_t len, int64_t dim) {
  // gate first: grad_y may alias grad_out
  FRT_LAUNCH(k_gated_residual_bwd_gate, batch * dim, grad_out, y, grad_gate, len, dim);
  FRT_LAUNCH(k_gated_residual_bwd_y, batch * len * dim, grad_out, gate, grad_y, len, dim);
}

namespace {
template <typename T>
void sum_rows_accumulate_impl(const T* grad, T* accum, int64_t rows, int64_t cols) {
  row_reduce("sum_rows_accumulate", cols, ColSumAccumulate<T>{reduce_chunks(rows), rows, cols, grad, accum});
}
}  // namespace

void sum_rows_accumulate_bf16(const uint16_t* grad, uint16_t* accum, int64_t rows, int64_t cols) {
  sum_rows_accumulate_impl(grad, accum, rows, cols);
}

void sum_rows_accumulate(const DTensor& grad, const DTensor& accum, int64_t rows, int64_t cols) {
  require_param_dtype(grad, "sum_rows_accumulate grad");
  if (accum.dtype != grad.dtype) throw std::runtime_error("sum_rows_accumulate: accum dtype must match grad");
  if (grad.dtype == DType::F32) {
    sum_rows_accumulate_impl(grad.as<float>(), accum.as<float>(), rows, cols);
  } else {
    sum_rows_accumulate_impl(grad.as<uint16_t>(), accum.as<uint16_t>(), rows, cols);
  }
}

void embedding_backward_accumulate_bf16(const uint16_t* grad, const int64_t* unique_ids, const int64_t* offsets,
                                        const int64_t* order, uint16_t* table_grad, const int64_t* unique_count, int64_t max_unique,
                                        int64_t dim) {
  FRT_LAUNCH(k_embedding_bwd, max_unique * dim, grad, unique_ids, offsets, order, unique_count, table_grad, dim);
}

void zero_bytes(void* dst, int64_t nbytes) {
  const int64_t words = nbytes / 4;
  FRT_LAUNCH(k_zero_words, words, static_cast<uint32_t*>(dst));
  FRT_LAUNCH(k_zero_bytes, nbytes - words * 4, static_cast<uint8_t*>(dst) + words * 4);
}

void cast_bf16_to_f32(const uint16_t* in, float* out, int64_t n) { FRT_LAUNCH(k_cast_bf16_f32, n, in, out); }
void cast_f32_to_bf16(const float* in, uint16_t* out, int64_t n) { FRT_LAUNCH(k_cast_f32_bf16, n, in, out); }
void add_bf16(const uint16_t* a, const uint16_t* b, uint16_t* out, int64_t n) { FRT_LAUNCH(k_add, n, a, b, out); }
void mul_bf16(const uint16_t* a, const uint16_t* b, uint16_t* out, int64_t n) { FRT_LAUNCH(k_mul, n, a, b, out); }
void scale_bf16(const uint16_t* in, uint16_t* out, float scale, int64_t n) { FRT_LAUNCH(k_scale, n, in, out, scale); }
void gelu_tanh_bf16(const uint16_t* in, uint16_t* out, int64_t n) { FRT_LAUNCH(k_gelu_tanh, n, in, out); }
void silu_bf16(const uint16_t* in, uint16_t* out, int64_t n) { FRT_LAUNCH(k_silu<uint16_t>, n, in, out); }
void silu_f32(const float* in, float* out, int64_t n) { FRT_LAUNCH(k_silu<float>, n, in, out); }

void add_broadcast_rows_bf16(const uint16_t* x, const uint16_t* table, uint16_t* out, int64_t rows, int64_t row_len,
                             int64_t dim) {
  FRT_LAUNCH(k_add_broadcast_rows<uint16_t>, rows * row_len * dim, x, table, out, row_len * dim);
}

void add_broadcast_rows_f32(const float* x, const float* table, float* out, int64_t rows, int64_t row_len, int64_t dim) {
  FRT_LAUNCH(k_add_broadcast_rows<float>, rows * row_len * dim, x, table, out, row_len * dim);
}

void gated_residual_bf16(const uint16_t* x, const uint16_t* y, const uint16_t* gate, uint16_t* out, int64_t batch,
                         int64_t len, int64_t dim) {
  FRT_LAUNCH(k_gated_residual, batch * len * dim, x, y, gate, out, len, dim);
}

void rms_norm_bf16(const uint16_t* x, const uint16_t* weight, uint16_t* out, float eps, int64_t rows, int64_t dim) {
  float* inv = scratch(kStatsA, rows);
  row_inv_rms(x, inv, eps, rows, dim);
  rms_norm_from_inv_bf16(x, inv, weight, out, rows, dim);
}

void rms_norm_bf16(const uint16_t* x, const DTensor& weight, uint16_t* out, float eps, int64_t rows, int64_t dim) {
  float* inv = scratch(kStatsA, rows);
  row_inv_rms(x, inv, eps, rows, dim);
  rms_norm_from_inv_bf16(x, inv, weight, out, rows, dim);
}

void ada_rms_norm_bf16(const uint16_t* x, const uint16_t* modulation, uint16_t* out, uint16_t* gate_out, float eps,
                       int64_t batch, int64_t len, int64_t dim) {
  float* inv = scratch(kStatsA, batch * len);
  row_inv_rms(x, inv, eps, batch * len, dim);
  ada_rms_norm_from_inv_bf16(x, inv, modulation, out, gate_out, batch, len, dim);
}

void ada_rms_norm_bf16(const uint16_t* x, const DTensor& modulation, uint16_t* out, uint16_t* gate_out, float eps, int64_t batch, int64_t len,
                       int64_t dim) {
  float* inv = scratch(kStatsA, batch * len);
  row_inv_rms(x, inv, eps, batch * len, dim);
  ada_rms_norm_from_inv_bf16(x, inv, modulation, out, gate_out, batch, len, dim);
}

void layer_norm_bf16(const uint16_t* x, const uint16_t* weight, const uint16_t* bias, uint16_t* out, float eps,
                     int64_t rows, int64_t dim) {
  float* mean = scratch(kStatsA, rows);
  float* inv = scratch(kStatsB, rows);
  row_mean_inv_std(x, mean, inv, eps, rows, dim);
  layer_norm_from_stats_bf16(x, mean, inv, weight, bias, out, rows, dim);
}

void rms_norm_from_inv_bf16(const uint16_t* x, const float* inv, const uint16_t* weight, uint16_t* out, int64_t rows, int64_t dim) {
  FRT_LAUNCH(k_rms_norm_from_inv<uint16_t>, rows * dim, x, inv, weight, out, dim);
}

void rms_norm_from_inv_bf16(const uint16_t* x, const float* inv, const DTensor& weight, uint16_t* out, int64_t rows, int64_t dim) {
  require_param_dtype(weight, "rms_norm weight");
  if (weight.dtype == DType::F32) {
    FRT_LAUNCH(k_rms_norm_from_inv<float>, rows * dim, x, inv, weight.as<float>(), out, dim);
  } else {
    FRT_LAUNCH(k_rms_norm_from_inv<uint16_t>, rows * dim, x, inv, weight.as<uint16_t>(), out, dim);
  }
}

void ada_rms_norm_from_inv_bf16(const uint16_t* x, const float* inv, const uint16_t* modulation, uint16_t* out, uint16_t* gate_out,
                                int64_t batch, int64_t len, int64_t dim) {
  FRT_LAUNCH(k_ada_rms_norm_from_inv<uint16_t>, batch * len * dim, x, inv, modulation, out, len, dim);
  FRT_LAUNCH(k_ada_gate<uint16_t>, batch * dim, modulation, gate_out, dim);
}

void ada_rms_norm_from_inv_bf16(const uint16_t* x, const float* inv, const DTensor& modulation, uint16_t* out, uint16_t* gate_out, int64_t batch,
                                int64_t len, int64_t dim) {
  require_param_dtype(modulation, "ada_rms_norm modulation");
  if (modulation.dtype == DType::F32) {
    FRT_LAUNCH(k_ada_rms_norm_from_inv<float>, batch * len * dim, x, inv, modulation.as<float>(), out, len, dim);
    FRT_LAUNCH(k_ada_gate<float>, batch * dim, modulation.as<float>(), gate_out, dim);
  } else {
    FRT_LAUNCH(k_ada_rms_norm_from_inv<uint16_t>, batch * len * dim, x, inv, modulation.as<uint16_t>(), out, len, dim);
    FRT_LAUNCH(k_ada_gate<uint16_t>, batch * dim, modulation.as<uint16_t>(), gate_out, dim);
  }
}

void layer_norm_from_stats_bf16(const uint16_t* x, const float* mean, const float* inv, const uint16_t* weight, const uint16_t* bias,
                                uint16_t* out, int64_t rows, int64_t dim) {
  FRT_LAUNCH(k_layer_norm_from_stats, rows * dim, x, mean, inv, weight, bias, out, dim);
}

void rope_bf16(const uint16_t* x, const uint16_t* cos, const uint16_t* sin, uint16_t* out, int64_t batch, int64_t len,
               int64_t heads, int64_t head_dim) {
  FRT_LAUNCH(k_rope, batch * len * heads * head_dim, x, cos, sin, out, len, heads, head_dim);
}


void masked_softmax_bf16(const uint16_t* logits, const uint8_t* allowed, uint16_t* out, float scale, int64_t batch,
                         int64_t q_len, int64_t heads, int64_t k_len) {
  const int64_t rows = batch * q_len * heads;
  if (warp_softmax_fits(k_len)) {
    launch_softmax_warp("softmax_warp", rows, k_len, k_softmax_warp<false>, logits, allowed, out, static_cast<float*>(nullptr), scale, q_len, heads,
                        k_len);
    return;
  }
  const SoftmaxStats s = softmax_stats(logits, allowed, scale, rows, q_len, heads, k_len);
  FRT_LAUNCH(k_softmax_out, rows * k_len, logits, allowed, s.max_z, s.count, s.sum, out, scale, q_len, heads, k_len);
}

void masked_softmax_with_probs_bf16(const uint16_t* logits, const uint8_t* allowed, uint16_t* out, float* probs, float scale, int64_t batch,
                                    int64_t q_len, int64_t heads, int64_t k_len) {
  const int64_t rows = batch * q_len * heads;
  if (warp_softmax_fits(k_len)) {
    launch_softmax_warp("softmax_warp_probs", rows, k_len, k_softmax_warp<true>, logits, allowed, out, probs, scale, q_len, heads, k_len);
    return;
  }
  const SoftmaxStats s = softmax_stats(logits, allowed, scale, rows, q_len, heads, k_len);
  FRT_LAUNCH(k_softmax_out_probs, rows * k_len, logits, allowed, s.max_z, s.count, s.sum, out, probs, scale, q_len, heads, k_len);
}

void permute_blhd_to_bhld_bf16(const uint16_t* in, uint16_t* out, int64_t batch, int64_t len, int64_t heads,
                               int64_t head_dim) {
  FRT_LAUNCH(k_permute_blhd_bhld, batch * len * heads * head_dim, in, out, len, heads, head_dim);
}

void permute_bhld_to_blhd_bf16(const uint16_t* in, uint16_t* out, int64_t batch, int64_t len, int64_t heads,
                               int64_t head_dim) {
  FRT_LAUNCH(k_permute_bhld_blhd, batch * len * heads * head_dim, in, out, len, heads, head_dim);
}

void embedding_gather_bf16(const uint16_t* table, const int64_t* ids, uint16_t* out, int64_t count, int64_t dim) {
  FRT_LAUNCH(k_embedding_gather, count * dim, table, ids, out, dim);
}

void im2col_patches_bf16(const uint16_t* images, uint16_t* out, int64_t batch, int64_t channels, int64_t size,
                         int64_t patch) {
  const int64_t grid = size / patch;
  FRT_LAUNCH((k_im2col<uint16_t, uint16_t>), batch * grid * grid * channels * patch * patch, images, out, channels, size, patch);
}

void im2col_patches(const DTensor& images, const DTensor& out, int64_t batch, int64_t channels, int64_t size, int64_t patch) {
  require_param_dtype(images, "im2col images");
  require_param_dtype(out, "im2col patches");
  const int64_t grid = size / patch, n = batch * grid * grid * channels * patch * patch;
  if (images.dtype == DType::F32 && out.dtype == DType::F32) {
    FRT_LAUNCH((k_im2col<float, float>), n, images.as<float>(), out.as<float>(), channels, size, patch);
  } else if (images.dtype == DType::F32) {
    FRT_LAUNCH((k_im2col<float, uint16_t>), n, images.as<float>(), out.as<uint16_t>(), channels, size, patch);
  } else if (out.dtype == DType::F32) {
    FRT_LAUNCH((k_im2col<uint16_t, float>), n, images.as<uint16_t>(), out.as<float>(), channels, size, patch);
  } else {
    FRT_LAUNCH((k_im2col<uint16_t, uint16_t>), n, images.as<uint16_t>(), out.as<uint16_t>(), channels, size, patch);
  }
}

void blend_actions_noise_bf16(const uint16_t* actions, const float* noise, const float* time, float a0, float a1, float n0, float n1,
                              uint16_t* out, int64_t per_sample, int64_t n) {
  FRT_LAUNCH((k_blend_actions_noise<uint16_t, uint16_t>), n, actions, noise, time, a0, a1, n0, n1, out, per_sample);
}

void blend_actions_noise_f32(const float* actions, const float* noise, const float* time, float a0, float a1, float n0, float n1,
                             uint16_t* out, int64_t per_sample, int64_t n) {
  FRT_LAUNCH((k_blend_actions_noise<float, uint16_t>), n, actions, noise, time, a0, a1, n0, n1, out, per_sample);
}

void blend_actions_noise(const DTensor& actions, const float* noise, const float* time, float a0, float a1, float n0, float n1,
                         const DTensor& out, int64_t per_sample) {
  require_param_dtype(actions, "blend actions");
  require_param_dtype(out, "blend output");
  const int64_t n = out.numel();
  if (actions.dtype == DType::F32 && out.dtype == DType::F32) {
    FRT_LAUNCH((k_blend_actions_noise<float, float>), n, actions.as<float>(), noise, time, a0, a1, n0, n1, out.as<float>(), per_sample);
  } else if (actions.dtype == DType::F32) {
    FRT_LAUNCH((k_blend_actions_noise<float, uint16_t>), n, actions.as<float>(), noise, time, a0, a1, n0, n1, out.as<uint16_t>(), per_sample);
  } else if (out.dtype == DType::F32) {
    FRT_LAUNCH((k_blend_actions_noise<uint16_t, float>), n, actions.as<uint16_t>(), noise, time, a0, a1, n0, n1, out.as<float>(), per_sample);
  } else {
    FRT_LAUNCH((k_blend_actions_noise<uint16_t, uint16_t>), n, actions.as<uint16_t>(), noise, time, a0, a1, n0, n1, out.as<uint16_t>(),
               per_sample);
  }
}

namespace {

template <typename P>
void squared_error_impl(const P* pi, const DTensor& actions, const float* noise, int target, bool accumulate, float* out, int64_t n) {
  if (actions.dtype == DType::F32) {
    FRT_LAUNCH((k_squared_error<float, P>), n, pi, actions.as<float>(), noise, target, accumulate, out);
  } else {
    FRT_LAUNCH((k_squared_error<uint16_t, P>), n, pi, actions.as<uint16_t>(), noise, target, accumulate, out);
  }
}

template <typename P>
void squared_error_backward_impl(const P* pi, const DTensor& actions, const float* noise, int target, float scale, P* grad, int64_t n) {
  if (actions.dtype == DType::F32) {
    FRT_LAUNCH((k_squared_error_bwd<float, P>), n, pi, actions.as<float>(), noise, target, scale, grad);
  } else {
    FRT_LAUNCH((k_squared_error_bwd<uint16_t, P>), n, pi, actions.as<uint16_t>(), noise, target, scale, grad);
  }
}

}  // namespace

void squared_error_f32(const uint16_t* pi, const DTensor& actions, const float* noise, Target target, bool accumulate, float* out,
                       int64_t n) {
  squared_error_impl(pi, actions, noise, target == Target::kActions ? 0 : 1, accumulate, out, n);
}

void squared_error_f32(const DTensor& pi, const DTensor& actions, const float* noise, Target target, bool accumulate, float* out) {
  require_param_dtype(pi, "squared_error pi");
  const int t = target == Target::kActions ? 0 : 1;
  if (pi.dtype == DType::F32) {
    squared_error_impl(pi.as<float>(), actions, noise, t, accumulate, out, pi.numel());
  } else {
    squared_error_impl(pi.as<uint16_t>(), actions, noise, t, accumulate, out, pi.numel());
  }
}

void squared_error_backward_bf16(const uint16_t* pi, const DTensor& actions, const float* noise, Target target, float scale,
                                 uint16_t* grad, int64_t n) {
  squared_error_backward_impl(pi, actions, noise, target == Target::kActions ? 0 : 1, scale, grad, n);
}

void squared_error_backward(const DTensor& pi, const DTensor& actions, const float* noise, Target target, float scale, const DTensor& grad) {
  require_param_dtype(pi, "squared_error pi");
  if (grad.dtype != pi.dtype) throw std::runtime_error("squared_error_backward: grad dtype must match pi");
  const int t = target == Target::kActions ? 0 : 1;
  if (pi.dtype == DType::F32) {
    squared_error_backward_impl(pi.as<float>(), actions, noise, t, scale, grad.as<float>(), pi.numel());
  } else {
    squared_error_backward_impl(pi.as<uint16_t>(), actions, noise, t, scale, grad.as<uint16_t>(), pi.numel());
  }
}

}  // namespace flashrt_train::kernels
