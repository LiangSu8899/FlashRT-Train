#include "kernels/kernels.h"

#include <cuda_bf16.h>
#include <cuda_runtime_api.h>

#include "core/profile.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <initializer_list>
#include <type_traits>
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

// 16-byte vectors of the flat buffers: 8 bf16 or 4 f32 per thread, so the memory-bound kernels run at bandwidth.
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


// 16-byte alignment of every pointer and a multiple of the vector width: the condition for the vector kernels.
template <typename T, typename... Ptrs>
bool vectorizable(int64_t n, Ptrs... ptrs) {
  const uintptr_t bits = (0 | ... | reinterpret_cast<uintptr_t>(ptrs));
  return n % Vec16<T>::kN == 0 && bits % 16 == 0;
}

// ---- elementwise ---------------------------------------------------------------------------------
__global__ void k_zero_words(uint32_t* dst, int64_t n) {
  const int64_t i = FRT_INDEX();
  if (i < n) dst[i] = 0;
}

__global__ void k_zero_vec(uint4* dst, int64_t n) {
  const int64_t i = FRT_INDEX();
  if (i < n) dst[i] = make_uint4(0, 0, 0, 0);
}

__global__ void k_zero_bytes(uint8_t* dst, int64_t n) {
  const int64_t i = FRT_INDEX();
  if (i < n) dst[i] = 0;
}

// Strided row copies: pitches and width in 16-byte vectors, resp. bytes.
__global__ void k_copy_rows_vec(const uint4* src, int64_t src_pitch, uint4* dst, int64_t dst_pitch, int64_t width, int64_t n) {
  const int64_t i = FRT_INDEX();
  if (i >= n) return;
  const int64_t r = i / width, c = i % width;
  dst[r * dst_pitch + c] = src[r * src_pitch + c];
}

__global__ void k_copy_rows_bytes(const uint8_t* src, int64_t src_pitch, uint8_t* dst, int64_t dst_pitch, int64_t width, int64_t n) {
  const int64_t i = FRT_INDEX();
  if (i >= n) return;
  const int64_t r = i / width, c = i % width;
  dst[r * dst_pitch + c] = src[r * src_pitch + c];
}

__global__ void k_cast_bf16_f32(const uint16_t* in, float* out, int64_t n) {
  const int64_t i = FRT_INDEX();
  if (i < n) out[i] = bf16_load(in[i]);
}

__global__ void k_cast_f32_bf16(const float* in, uint16_t* out, int64_t n) {
  const int64_t i = FRT_INDEX();
  if (i < n) out[i] = bf16_store(in[i]);
}

__global__ void k_cast_f32_bf16_rows(const float* in, int64_t in_pitch, uint16_t* out, int64_t out_pitch, int64_t width, int64_t n) {
  const int64_t i = FRT_INDEX();
  if (i >= n) return;
  const int64_t r = i / width, c = i % width;
  out[r * out_pitch + c] = bf16_store(in[r * in_pitch + c]);
}

__global__ void k_exp_f32(const float* in, float* out, int64_t n) {
  const int64_t i = FRT_INDEX();
  if (i < n) out[i] = std::exp(in[i]);
}

__global__ void k_add(const uint16_t* a, const uint16_t* b, uint16_t* out, int64_t n) {
  const int64_t i = FRT_INDEX();
  if (i < n) out[i] = bf16_store(bf16_load(a[i]) + bf16_load(b[i]));
}

__global__ void k_add_vec(const uint16_t* a, const uint16_t* b, uint16_t* out, int64_t vectors) {
  const int64_t j = FRT_INDEX();
  if (j >= vectors) return;
  float x[8], y[8];
  Vec16<uint16_t>::load(a + j * 8, x);
  Vec16<uint16_t>::load(b + j * 8, y);
  for (int i = 0; i < 8; ++i) x[i] = bf16_load(bf16_store(x[i] + y[i]));
  Vec16<uint16_t>::store(out + j * 8, x);
}

__global__ void k_mul(const uint16_t* a, const uint16_t* b, uint16_t* out, int64_t n) {
  const int64_t i = FRT_INDEX();
  if (i < n) out[i] = bf16_store(bf16_load(a[i]) * bf16_load(b[i]));
}

__global__ void k_scale(const uint16_t* in, uint16_t* out, float scale, int64_t n) {
  const int64_t i = FRT_INDEX();
  if (i < n) out[i] = bf16_store(bf16_load(in[i]) * scale);
}

__device__ __forceinline__ float gelu_tanh_elem(float x) {
  const float inner = 0.7978845608028654f * (x + 0.044715f * (x * x * x));
  return 0.5f * x * (1.0f + std::tanh(inner));
}

__global__ void k_gelu_tanh(const uint16_t* in, uint16_t* out, int64_t n) {
  const int64_t i = FRT_INDEX();
  if (i < n) out[i] = bf16_store(gelu_tanh_elem(bf16_load(in[i])));
}

// The same by 16-byte vectors (n % 8 == 0, aligned bases).
__global__ void k_gelu_tanh_vec(const uint16_t* in, uint16_t* out, int64_t vectors) {
  const int64_t j = FRT_INDEX();
  if (j >= vectors) return;
  float x[8];
  Vec16<uint16_t>::load(in + j * 8, x);
  for (int i = 0; i < 8; ++i) x[i] = gelu_tanh_elem(x[i]);
  Vec16<uint16_t>::store(out + j * 8, x);
}

template <typename T>
__global__ void k_silu(const T* in, T* out, int64_t n) {
  const int64_t i = FRT_INDEX();
  if (i < n) {
    const float x = load_f32(in[i]);
    out[i] = store_as<T>(x / (1.0f + std::exp(-x)));
  }
}

// k_silu then k_mul in one pass: the activation rounded, then the product rounded.
__global__ void k_silu_mul(const uint16_t* gate, const uint16_t* up, uint16_t* out, int64_t n) {
  const int64_t i = FRT_INDEX();
  if (i < n) {
    const float x = bf16_load(gate[i]);
    out[i] = bf16_store(bf16_load(bf16_store(x / (1.0f + std::exp(-x)))) * bf16_load(up[i]));
  }
}

template <typename T>
__global__ void k_add_broadcast_rows(const T* x, const T* table, T* out, int64_t row_elems, int64_t n) {
  const int64_t i = FRT_INDEX();
  if (i < n) out[i] = store_as<T>(load_f32(x[i]) + load_f32(table[i % row_elems]));
}
// fp32 stream + bf16 term (the host's residual add of a bf16 linear output to an fp32 residual: promoted to fp32).
// out[r, :width] = a[r, :width] + b[r, :width] for rows with their own strides (bf16, fp32 add, one rounding)
__global__ void k_add_bf16_rows(const uint16_t* a, const uint16_t* b, uint16_t* out, int64_t width, int64_t a_stride, int64_t b_stride,
                                int64_t out_stride, int64_t n) {
  const int64_t i = FRT_INDEX();
  if (i >= n) return;
  const int64_t r = i / width, d = i % width;
  out[r * out_stride + d] = bf16_store(bf16_load(a[r * a_stride + d]) + bf16_load(b[r * b_stride + d]));
}
__global__ void k_add_f32(const float* a, const float* b, float* out, int64_t n) {
  const int64_t i = FRT_INDEX();
  if (i < n) out[i] = a[i] + b[i];
}
__global__ void k_add_rows_f32(float* dst, const float* rows, int64_t count, int64_t width) {
  const int64_t i = FRT_INDEX();
  if (i >= width) return;
  float sum = dst[i];
  for (int64_t r = 0; r < count; ++r) sum = sum + rows[r * width + i];
  dst[i] = sum;
}
__global__ void k_add_f32_bf16(const float* a, const uint16_t* b, float* out, int64_t n) {
  const int64_t i = FRT_INDEX();
  if (i < n) out[i] = a[i] + bf16_load(b[i]);
}
__global__ void k_add_broadcast_rows_bf16_f32(const uint16_t* x, const float* table, float* out, int64_t row_elems, int64_t n) {
  const int64_t i = FRT_INDEX();
  if (i < n) out[i] = bf16_load(x[i]) + table[i % row_elems];
}
// dst (f32) = [dst +] bf16 src: a bf16-valued gradient returning through the host's fp32 -> bf16 cast
__global__ void k_add_bf16_into_f32(const uint16_t* src, float* dst, bool accumulate, int64_t n) {
  const int64_t i = FRT_INDEX();
  if (i < n) dst[i] = (accumulate ? dst[i] : 0.0f) + bf16_load(src[i]);
}
__global__ void k_scale_f32(const float* in, float* out, float scale, int64_t n) {
  const int64_t i = FRT_INDEX();
  if (i < n) out[i] = in[i] * scale;
}
// LoRA: the fp32 low-rank output (times PEFT's scaling) joins the base output; the host adds a bf16 result to an fp32
// tensor (promoted to fp32) and rounds the sum back to bf16.
__global__ void k_add_scaled_f32_into_bf16(const float* src, float scale, uint16_t* dst, int64_t n) {
  const int64_t i = FRT_INDEX();
  if (i < n) dst[i] = bf16_store(bf16_load(dst[i]) + src[i] * scale);
}
__global__ void k_add_scaled_f32(const float* src, float scale, float* dst, int64_t n) {
  const int64_t i = FRT_INDEX();
  if (i < n) dst[i] = dst[i] + src[i] * scale;
}
__global__ void k_policy_step_f32(const float* x, const float* v, const float* eps, float dt, float sigma, float* out, int64_t n) {
  const int64_t i = FRT_INDEX();
  if (i >= n) return;
  const float mean = __fadd_rn(x[i], __fmul_rn(dt, v[i]));
  out[i] = eps ? __fadd_rn(mean, __fmul_rn(sigma, eps[i])) : mean;
}
// A sampler's step with the mean affine in the state and the velocity: out = (a x + b v) + sigma eps. The flow-SDE
// transitions of on-policy methods are of this form with per-step coefficients; the products and sums are rounded one
// by one, so a host that forms a * x + b * v in fp32 gets the mean's bits.
__global__ void k_policy_step_affine_f32(const float* x, const float* v, const float* eps, float a, float b, float sigma, float* out, int64_t n) {
  const int64_t i = FRT_INDEX();
  if (i >= n) return;
  const float mean = __fadd_rn(__fmul_rn(a, x[i]), __fmul_rn(b, v[i]));
  out[i] = eps ? __fadd_rn(mean, __fmul_rn(sigma, eps[i])) : mean;
}
// out[b, d] = the mean of x[b, t, d] over the tokens t with valid[b, t], summed in token order in fp32 (0 without any).
__global__ void k_masked_mean_tokens(const uint16_t* x, const uint8_t* valid, float* out, int64_t tokens, int64_t dim, int64_t n) {
  const int64_t i = FRT_INDEX();
  if (i >= n) return;
  const int64_t b = i / dim, d = i % dim;
  float sum = 0.0f;
  int64_t count = 0;
  for (int64_t t = 0; t < tokens; ++t) {
    if (!valid[b * tokens + t]) continue;
    sum = __fadd_rn(sum, bf16_load(x[(b * tokens + t) * dim + d]));
    ++count;
  }
  out[i] = count ? sum / static_cast<float>(count) : 0.0f;
}
// The same step with sigma read from the device (a captured sampler: the graph holds the pointer, not the value).
__global__ void k_policy_step_sigma_f32(const float* x, const float* v, const float* eps, float dt, const float* sigma, float* out, int64_t n) {
  const int64_t i = FRT_INDEX();
  if (i >= n) return;
  const float mean = __fadd_rn(x[i], __fmul_rn(dt, v[i]));
  out[i] = __fadd_rn(mean, __fmul_rn(*sigma, eps[i]));
}
// The input gradient through the host's x.to(fp32) cast of the LoRA path: rounded to bf16 there, then summed with the
// base path's bf16 gradient as autograd accumulates two bf16 gradients (in fp32, rounded once).
__global__ void k_add_rounded_f32_into_bf16(const float* src, uint16_t* dst, int64_t n) {
  const int64_t i = FRT_INDEX();
  if (i < n) dst[i] = bf16_store(bf16_load(dst[i]) + bf16_load(bf16_store(src[i])));
}
// bf16 copies of fp32 parameter ranges (element index shared by the two layouts): one block per range.
// Element ranges [begin[t], end[t]) of fp32 values rounded into their bf16 shadows: kCastChunks blocks per range, each
// striding over its range (a few large ranges would otherwise be a few blocks: the refresh after a step is memory-bound
// and needs the whole device).
inline constexpr int kCastChunks = 32;

__global__ void k_cast_ranges_f32_bf16(const float* src, uint16_t* dst, const int64_t* begin, const int64_t* end, int64_t tasks) {
  const int64_t task = blockIdx.x / kCastChunks, chunk = blockIdx.x % kCastChunks;
  if (task >= tasks) return;
  const int64_t stride = static_cast<int64_t>(blockDim.x) * kCastChunks;
  for (int64_t i = begin[task] + chunk * blockDim.x + threadIdx.x; i < end[task]; i += stride) dst[i] = bf16_store(src[i]);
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

// The lane-cooperative form of k_row_reduce for functors with kCoop: four consecutive lanes share a chunk, each loading
// the eight consecutive elements of its quarter (one 16-byte bf16 vector, so a warp's load covers 512 contiguous bytes
// instead of 32 scattered 2-byte pieces), and the chunk's sequential arithmetic passes through the four lanes in
// element order: lane l applies Fn::step to its elements starting from the partial lane l - 1 hands over by shuffle.
// The same operations in the same order as Fn::chunk; every warp runs the same trip count so the shuffles stay uniform.
constexpr int kRowLanes = 4, kRowRun = static_cast<int>(kReduceChunk) / kRowLanes;  // 8 elements per lane

inline __host__ __device__ bool aligned16(const void* p) { return (reinterpret_cast<uintptr_t>(p) & 15u) == 0; }

template <typename T>
__device__ __forceinline__ void load_run8(const T* p, int n, bool vec, float* out) {
  if (vec && n == kRowRun) {
    if constexpr (std::is_same<T, uint16_t>::value) {
      Vec16<uint16_t>::load(p, out);
    } else {
      Vec16<float>::load(p, out);
      Vec16<float>::load(p + 4, out + 4);
    }
    return;
  }
#pragma unroll
  for (int i = 0; i < kRowRun; ++i) out[i] = i < n ? load_f32(p[i]) : 0.0f;
}

template <typename Fn>
__global__ void k_row_reduce_coop(Fn fn, bool vec) {
  extern __shared__ float parts[];
  const int64_t r = blockIdx.x;
  const int lane = threadIdx.x & 31, sub = threadIdx.x & (kRowLanes - 1);
  const int64_t groups = blockDim.x / kRowLanes, trips = (fn.chunks + groups - 1) / groups;
  for (int64_t t = 0; t < trips; ++t) {
    const int64_t c = threadIdx.x / kRowLanes + t * groups;
    const int64_t k0 = c * kReduceChunk + sub * kRowRun;
    const int64_t left = c < fn.chunks ? fn.dim - k0 : 0;
    const int n = left <= 0 ? 0 : (left < kRowRun ? static_cast<int>(left) : kRowRun);
    float in[Fn::kIn][kRowRun];
    fn.run(r, k0, n, vec, in);
    float acc[Fn::kOut];
    for (int o = 0; o < Fn::kOut; ++o) acc[o] = 0.0f;
#pragma unroll
    for (int l = 0; l < kRowLanes; ++l) {
      if (l > 0)
        for (int o = 0; o < Fn::kOut; ++o) acc[o] = __shfl_sync(0xffffffffu, acc[o], (lane & ~(kRowLanes - 1)) + l - 1);
      if (sub == l)
        for (int i = 0; i < n; ++i) fn.step(r, k0 + i, in, i, acc);
    }
    if (sub == kRowLanes - 1 && c < fn.chunks)
      for (int o = 0; o < Fn::kOut; ++o) parts[o * fn.chunks + c] = acc[o];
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
template <typename X>
struct RowInvRms {  // inv = 1 / sqrt(mean(x^2) + eps)
  static constexpr int kOut = 1, kIn = 1;
  static constexpr bool kCoop = true;
  int64_t chunks, dim;
  const X* x;
  float* inv;
  float eps;
  __host__ __device__ bool aligned() const { return aligned16(x); }
  __device__ void run(int64_t r, int64_t k0, int n, bool vec, float (&in)[kIn][kRowRun]) const { load_run8(x + r * dim + k0, n, vec, in[0]); }
  __device__ void step(int64_t, int64_t, const float (&in)[kIn][kRowRun], int i, float* acc) const { acc[0] = std::fma(in[0][i], in[0][i], acc[0]); }
  __device__ void chunk(int64_t r, int64_t c, float* out) const {
    const ChunkSpan s = chunk_of(r, c, dim);
    float acc = 0.0f;
    for (int64_t d = s.begin; d < s.end; ++d) {
      const float v = load_f32(x[r * dim + d]);
      acc = std::fma(v, v, acc);
    }
    out[0] = acc;
  }
  __device__ void finish(int64_t r, const float* parts) const { inv[r] = 1.0f / std::sqrt(ordered_sum(*this, parts, 0) / static_cast<float>(dim) + eps); }
};

template <typename X>
struct RowMean {
  static constexpr int kOut = 1, kIn = 1;
  static constexpr bool kCoop = true;
  int64_t chunks, dim;
  const X* x;
  float* mean;
  __host__ __device__ bool aligned() const { return aligned16(x); }
  __device__ void run(int64_t r, int64_t k0, int n, bool vec, float (&in)[kIn][kRowRun]) const { load_run8(x + r * dim + k0, n, vec, in[0]); }
  __device__ void step(int64_t, int64_t, const float (&in)[kIn][kRowRun], int i, float* acc) const { acc[0] += in[0][i]; }
  __device__ void chunk(int64_t r, int64_t c, float* out) const {
    const ChunkSpan s = chunk_of(r, c, dim);
    float acc = 0.0f;
    for (int64_t d = s.begin; d < s.end; ++d) acc += load_f32(x[r * dim + d]);
    out[0] = acc;
  }
  __device__ void finish(int64_t r, const float* parts) const { mean[r] = ordered_sum(*this, parts, 0) / static_cast<float>(dim); }
};

template <typename X>
struct RowCenteredInvStd {  // inv = 1 / sqrt(mean((x - mean)^2) + eps)
  static constexpr int kOut = 1, kIn = 1;
  static constexpr bool kCoop = true;
  int64_t chunks, dim;
  const X* x;
  const float* mean;
  float* inv;
  float eps;
  __host__ __device__ bool aligned() const { return aligned16(x); }
  __device__ void run(int64_t r, int64_t k0, int n, bool vec, float (&in)[kIn][kRowRun]) const { load_run8(x + r * dim + k0, n, vec, in[0]); }
  __device__ void step(int64_t r, int64_t, const float (&in)[kIn][kRowRun], int i, float* acc) const {
    const float v = in[0][i] - mean[r];
    acc[0] = std::fma(v, v, acc[0]);
  }
  __device__ void chunk(int64_t r, int64_t c, float* out) const {
    const ChunkSpan s = chunk_of(r, c, dim);
    float acc = 0.0f;
    for (int64_t d = s.begin; d < s.end; ++d) {
      const float v = load_f32(x[r * dim + d]) - mean[r];
      acc = std::fma(v, v, acc);
    }
    out[0] = acc;
  }
  __device__ void finish(int64_t r, const float* parts) const { inv[r] = 1.0f / std::sqrt(ordered_sum(*this, parts, 0) / static_cast<float>(dim) + eps); }
};

// ---- a row's norm in one launch ----
// The row's statistics by the lanes exactly as k_row_reduce_coop computes them (the functors' run, step and finish:
// the same operations in the same order), every lane keeping the run of elements it loaded, then each lane writes the
// outputs of its own elements: the elementwise kernels' expressions on values already in registers, without a second
// pass over the row. One trip: all of a row's chunks fit the block (row_norm_fits).
struct LaneRun {
  int64_t r, c, k0;
  int n, lane, sub;
};

template <typename Fn>
__device__ __forceinline__ LaneRun lane_run(const Fn& fn) {
  LaneRun l;
  l.r = blockIdx.x;
  l.lane = threadIdx.x & 31;
  l.sub = threadIdx.x & (kRowLanes - 1);
  l.c = threadIdx.x / kRowLanes;
  l.k0 = l.c * kReduceChunk + l.sub * kRowRun;
  const int64_t left = l.c < fn.chunks ? fn.dim - l.k0 : 0;
  l.n = left <= 0 ? 0 : (left < kRowRun ? static_cast<int>(left) : kRowRun);
  return l;
}

// One statistic over the runs the lanes hold, into parts[chunk] (k_row_reduce_coop's inner loop for one trip).
template <typename Fn>
__device__ __forceinline__ void lane_reduce(const Fn& fn, const LaneRun& l, const float (&in)[1][kRowRun], float* parts) {
  float acc[1] = {0.0f};
#pragma unroll
  for (int k = 0; k < kRowLanes; ++k) {
    if (k > 0) acc[0] = __shfl_sync(0xffffffffu, acc[0], (l.lane & ~(kRowLanes - 1)) + k - 1);
    if (l.sub == k)
      for (int i = 0; i < l.n; ++i) fn.step(l.r, l.k0 + i, in, i, acc);
  }
  if (l.sub == kRowLanes - 1 && l.c < fn.chunks) parts[l.c] = acc[0];
}

__device__ __forceinline__ void store_run8(uint16_t* p, int n, bool vec, const float* v) {
  if (vec && n == kRowRun) {
    Vec16<uint16_t>::store(p, v);
    return;
  }
  for (int i = 0; i < n; ++i) p[i] = bf16_store(v[i]);
}

// out = x * inv * (1 + weight), inv = 1 / sqrt(mean(x^2) + eps): row_inv_rms and k_rms_norm_from_inv in one launch.
template <typename W>
__global__ void k_rms_norm_rows(RowInvRms<uint16_t> fn, const W* weight, uint16_t* out, bool vec) {
  extern __shared__ float parts[];
  const LaneRun l = lane_run(fn);
  float in[1][kRowRun];
  fn.run(l.r, l.k0, l.n, vec, in);
  lane_reduce(fn, l, in, parts);
  __syncthreads();
  if (threadIdx.x == 0) fn.finish(l.r, parts);
  __syncthreads();
  if (l.n == 0) return;
  const float scale = fn.inv[l.r];
  float o[kRowRun];
#pragma unroll
  for (int i = 0; i < kRowRun; ++i) o[i] = i < l.n ? in[0][i] * scale * (1.0f + load_f32(weight[l.k0 + i])) : 0.0f;
  store_run8(out + l.r * fn.dim + l.k0, l.n, vec, o);
}

// out = (x - mean) * inv * weight + bias with the row's mean and inv = 1 / sqrt(mean((x - mean)^2) + eps):
// row_mean_inv_std's two reductions and k_layer_norm_from_stats in one launch.
template <typename W>
__global__ void k_layer_norm_rows(RowMean<uint16_t> mean_fn, RowCenteredInvStd<uint16_t> std_fn, const W* weight, const W* bias, uint16_t* out,
                                  bool vec) {
  extern __shared__ float parts[];
  const LaneRun l = lane_run(mean_fn);
  float in[1][kRowRun];
  mean_fn.run(l.r, l.k0, l.n, vec, in);
  lane_reduce(mean_fn, l, in, parts);
  __syncthreads();
  if (threadIdx.x == 0) mean_fn.finish(l.r, parts);
  __syncthreads();
  lane_reduce(std_fn, l, in, parts);
  __syncthreads();
  if (threadIdx.x == 0) std_fn.finish(l.r, parts);
  __syncthreads();
  if (l.n == 0) return;
  const float mean = mean_fn.mean[l.r], inv = std_fn.inv[l.r];
  float o[kRowRun];
#pragma unroll
  for (int i = 0; i < kRowRun; ++i) o[i] = i < l.n ? (in[0][i] - mean) * inv * load_f32(weight[l.k0 + i]) + load_f32(bias[l.k0 + i]) : 0.0f;
  store_run8(out + l.r * mean_fn.dim + l.k0, l.n, vec, o);
}

// sum over d of g * x with g = dy * (1 + s): s = weight[d] (RMSNorm, len = 0) or the row's AdaRMS scale (len > 0).
template <typename S, typename X = uint16_t, typename GO = uint16_t>
struct RowRmsGx {
  static constexpr int kOut = 1, kIn = 3;  // grad_out, scale, x
  static constexpr bool kCoop = true;
  int64_t chunks, dim, len;
  const X* x;
  const S* scale;
  const GO* grad_out;
  float* sum_gx;
  __host__ __device__ bool aligned() const { return aligned16(x) && aligned16(scale) && aligned16(grad_out); }
  __device__ void run(int64_t r, int64_t k0, int n, bool vec, float (&in)[kIn][kRowRun]) const {
    const S* sc = len > 0 ? scale + (r / len) * 3 * dim : scale;
    load_run8(grad_out + r * dim + k0, n, vec, in[0]);
    load_run8(sc + k0, n, vec, in[1]);
    load_run8(x + r * dim + k0, n, vec, in[2]);
  }
  __device__ void step(int64_t, int64_t, const float (&in)[kIn][kRowRun], int i, float* acc) const {
    const float g = in[0][i] * (1.0f + in[1][i]);
    acc[0] = std::fma(g, in[2][i], acc[0]);
  }
  __device__ void chunk(int64_t r, int64_t c, float* out) const {
    const ChunkSpan s = chunk_of(r, c, dim);
    const S* sc = len > 0 ? scale + (r / len) * 3 * dim : scale;
    float acc = 0.0f;
    for (int64_t d = s.begin; d < s.end; ++d) {
      const float g = load_f32(grad_out[r * dim + d]) * (1.0f + load_f32(sc[d]));
      acc = std::fma(g, load_f32(x[r * dim + d]), acc);
    }
    out[0] = acc;
  }
  __device__ void finish(int64_t r, const float* parts) const { sum_gx[r] = ordered_sum(*this, parts, 0); }
};

// LayerNorm backward sums of g and g * x_hat, g = dy * w.
template <typename X = uint16_t, typename W = uint16_t, typename GO = uint16_t>
struct RowLnSums {
  static constexpr int kOut = 2, kIn = 3;  // grad_out, weight, x
  static constexpr bool kCoop = true;
  int64_t chunks, dim;
  const X* x;
  const float* mean;
  const float* inv;
  const W* weight;
  const GO* grad_out;
  float* sum_g;
  float* sum_gx;
  __host__ __device__ bool aligned() const { return aligned16(x) && aligned16(weight) && aligned16(grad_out); }
  __device__ void run(int64_t r, int64_t k0, int n, bool vec, float (&in)[kIn][kRowRun]) const {
    load_run8(grad_out + r * dim + k0, n, vec, in[0]);
    load_run8(weight + k0, n, vec, in[1]);
    load_run8(x + r * dim + k0, n, vec, in[2]);
  }
  __device__ void step(int64_t r, int64_t, const float (&in)[kIn][kRowRun], int i, float* acc) const {
    const float g = in[0][i] * in[1][i];
    const float x_hat = (in[2][i] - mean[r]) * inv[r];
    acc[0] += g;
    acc[1] = std::fma(g, x_hat, acc[1]);
  }
  __device__ void chunk(int64_t r, int64_t c, float* out) const {
    const ChunkSpan s = chunk_of(r, c, dim);
    float sg = 0.0f, sgx = 0.0f;
    for (int64_t d = s.begin; d < s.end; ++d) {
      const float g = load_f32(grad_out[r * dim + d]) * load_f32(weight[d]);
      const float x_hat = (load_f32(x[r * dim + d]) - mean[r]) * inv[r];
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

// Column reductions over `rows` rows, in two launches: k_col_partials computes every (column, chunk of rows) partial with
// 32 adjacent columns per warp (a row read is coalesced) and a 2-D grid over column groups and chunk groups, into a
// [kOut, chunks, cols] buffer (adjacent lanes write adjacent columns); k_col_combine then adds each column's partials
// in chunk order (the arithmetic of ordered_sum; adjacent threads read adjacent columns) and finishes.
// Fn::chunk(d, c, out) as above; Fn::finish(d, totals).
constexpr int kColLanes = 32, kColGroups = 8, kColBatch = 32;

template <typename Fn>
__global__ void k_col_partials(Fn fn, int64_t cols, float* parts) {
  const int lane = threadIdx.x & 31, g = threadIdx.x >> 5;
  const int64_t d = static_cast<int64_t>(blockIdx.x) * kColLanes + lane;
  const int64_t c = static_cast<int64_t>(blockIdx.y) * kColGroups + g;
  if (d >= cols || c >= fn.chunks) return;
  float out[Fn::kOut];
  fn.chunk(d, c, out);
  for (int o = 0; o < Fn::kOut; ++o) parts[(o * fn.chunks + c) * cols + d] = out[o];
}

template <typename Fn>
__global__ void k_col_combine(Fn fn, const float* parts, int64_t cols) {
  const int64_t d = FRT_INDEX();
  if (d >= cols) return;
  float totals[Fn::kOut];
  for (int o = 0; o < Fn::kOut; ++o) {
    float acc = 0.0f;
    const float* p = parts + o * fn.chunks * cols + d;
    for (int64_t c0 = 0; c0 < fn.chunks; c0 += kColBatch) {  // kColBatch independent loads in flight, then the adds in order
      float v[kColBatch];
#pragma unroll
      for (int i = 0; i < kColBatch; ++i) v[i] = c0 + i < fn.chunks ? p[(c0 + i) * cols] : 0.0f;
#pragma unroll
      for (int i = 0; i < kColBatch; ++i)
        if (c0 + i < fn.chunks) acc += v[i];
    }
    totals[o] = acc;
  }
  fn.finish(d, totals);
}

template <typename T>
struct ColSumAccumulate {  // accum[d] += sum over rows of grad[r, d]
  static constexpr int kOut = 1;
  int64_t chunks, rows, cols;
  const T* grad;
  T* accum;
  bool accumulate;
  __device__ void chunk(int64_t d, int64_t c, float* out) const {
    const ChunkSpan s = chunk_of(d, c, rows);
    float acc = 0.0f;
    for (int64_t r = s.begin; r < s.end; ++r) acc += load_f32(grad[r * cols + d]);
    out[0] = acc;
  }
  __device__ void finish(int64_t d, const float* totals) const {
    accum[d] = accumulate ? store_as<T>(load_f32(accum[d]) + totals[0]) : store_as<T>(totals[0]);
  }
};

// dw[d] += sum over rows of dy * x * inv (Gemma RMSNorm weight gradient, accumulated in the weight's dtype).
template <typename G, typename X = uint16_t, typename GO = uint16_t>
struct RmsDwAccumulate {
  static constexpr int kOut = 1;
  int64_t chunks, rows, dim;
  const X* x;
  const float* inv;
  const GO* grad_out;
  G* grad_weight;
  bool accumulate;
  __device__ void chunk(int64_t d, int64_t c, float* out) const {
    const ChunkSpan s = chunk_of(d, c, rows);
    float acc = 0.0f;
    for (int64_t r = s.begin; r < s.end; ++r) acc = std::fma(load_f32(grad_out[r * dim + d]), load_f32(x[r * dim + d]) * inv[r], acc);
    out[0] = acc;
  }
  __device__ void finish(int64_t d, const float* totals) const {
    grad_weight[d] = accumulate ? store_as<G>(load_f32(grad_weight[d]) + totals[0]) : store_as<G>(totals[0]);
  }
};

// LayerNorm weight and bias gradients: dw[d] += sum dy * x_hat, db[d] += sum dy.
template <typename X = uint16_t, typename GO = uint16_t, typename G = uint16_t>
struct LnWbAccumulate {
  static constexpr int kOut = 2;
  int64_t chunks, rows, dim;
  const X* x;
  const float* mean;
  const float* inv;
  const GO* grad_out;
  G* grad_weight;
  G* grad_bias;
  bool accumulate;
  __device__ void chunk(int64_t d, int64_t c, float* out) const {
    const ChunkSpan s = chunk_of(d, c, rows);
    float dw = 0.0f, db = 0.0f;
    for (int64_t r = s.begin; r < s.end; ++r) {
      const float dy = load_f32(grad_out[r * dim + d]);
      dw = std::fma(dy, (load_f32(x[r * dim + d]) - mean[r]) * inv[r], dw);
      db += dy;
    }
    out[0] = dw;
    out[1] = db;
  }
  __device__ void finish(int64_t d, const float* totals) const {
    grad_weight[d] = accumulate ? store_as<G>(load_f32(grad_weight[d]) + totals[0]) : store_as<G>(totals[0]);
    grad_bias[d] = accumulate ? store_as<G>(load_f32(grad_bias[d]) + totals[1]) : store_as<G>(totals[1]);
  }
};

// Elementwise outputs from precomputed per-row statistics (identical arithmetic to the row kernels above).
template <typename W, typename X = uint16_t>
__global__ void k_rms_norm_from_inv(const X* x, const float* inv, const W* weight, uint16_t* out, int64_t dim, int64_t n) {
  const int64_t i = FRT_INDEX();
  if (i >= n) return;
  out[i] = bf16_store(load_f32(x[i]) * inv[i / dim] * (1.0f + load_f32(weight[i % dim])));
}

// bf16 x and weight by 16-byte vectors (dim % 8 == 0).
__global__ void k_rms_norm_from_inv_vec(const uint16_t* x, const float* inv, const uint16_t* weight, uint16_t* out, int64_t dim, int64_t vectors) {
  const int64_t j = FRT_INDEX();
  if (j >= vectors) return;
  const int64_t i = j * 8;
  const float scale = inv[i / dim];
  float v[8], w[8];
  Vec16<uint16_t>::load(x + i, v);
  Vec16<uint16_t>::load(weight + i % dim, w);
  for (int k = 0; k < 8; ++k) v[k] = v[k] * scale * (1.0f + w[k]);
  Vec16<uint16_t>::store(out + i, v);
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

template <typename X = uint16_t, typename W = uint16_t>
__global__ void k_layer_norm_from_stats(const X* x, const float* mean, const float* inv, const W* weight, const W* bias, uint16_t* out,
                                        int64_t dim, int64_t n) {
  const int64_t i = FRT_INDEX();
  if (i >= n) return;
  const int64_t r = i / dim, d = i % dim;
  out[i] = bf16_store((load_f32(x[i]) - mean[r]) * inv[r] * load_f32(weight[d]) + load_f32(bias[d]));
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

// The same by 16-byte vectors along head_dim (head_dim % 16 == 0: a vector and its rotated partner stay within a half).
__global__ void k_rope_vec(const uint16_t* x, const uint16_t* cos, const uint16_t* sin, uint16_t* out, int64_t len, int64_t heads,
                           int64_t head_dim, int64_t vectors) {
  const int64_t j = FRT_INDEX();
  if (j >= vectors) return;
  const int64_t i = j * 8;
  const int64_t d = i % head_dim;
  const int64_t l = (i / (head_dim * heads)) % len;
  const int64_t b = i / (head_dim * heads * len);
  const int64_t half = head_dim / 2;
  const int64_t t = (b * len + l) * head_dim + d;
  float v[8], r[8], c[8], s[8];
  Vec16<uint16_t>::load(x + i, v);
  Vec16<uint16_t>::load(x + (d < half ? i + half : i - half), r);
  Vec16<uint16_t>::load(cos + t, c);
  Vec16<uint16_t>::load(sin + t, s);
  for (int k = 0; k < 8; ++k) v[k] = v[k] * c[k] + (d < half ? -r[k] : r[k]) * s[k];
  Vec16<uint16_t>::store(out + i, v);
}

// Masked softmax over rows t of z = bf16(logit * scale) in fp32, like PyTorch's float softmax: row max and count of
// allowed keys, then sum(exp(z - max)) over allowed keys, both chunked; outputs elementwise. A row with no allowed key
// yields the uniform distribution. The mask row of t is allowed[(b * q_len + q) * k_len ..] (query rows grouped as
// (position, head)).
constexpr float kLowestFloat = -3.4028235e38f;  // numeric_limits is host-only in device code

inline __host__ __device__ float scaled_logit(uint16_t logit, float scale) { return bf16_load(bf16_store(bf16_load(logit) * scale)); }
// fp32 logits (Step's fp32 attention scores): z = logit * scale in fp32, the rounding point of the host's fused
// attention kernels, which keep the scores in fp32 up to the softmax.
inline __host__ __device__ float scaled_logit(float logit, float scale) { return logit * scale; }

inline __host__ __device__ const uint8_t* mask_row(const uint8_t* allowed, int64_t t, int64_t q_len, int64_t heads, int64_t pitch) {
  const int64_t per_batch = q_len * heads;
  return allowed + ((t / per_batch) * q_len + (t % per_batch) / heads) * pitch;
}

// Softmax rows reduce over a fixed partition of the keys into kSoftmaxChunks sets: set c holds the keys
// kSegmentKeys * j + kLaneKeys * c + i (i < kLaneKeys), one 16-byte run of bf16 per 256-key segment, taken in key
// order; the set partials are combined in set order. The warp kernels give set c to lane c (a warp-wide load then
// covers 512 contiguous bytes); the long-row kernels below give it to a thread.
constexpr int64_t kSoftmaxChunks = 32;
constexpr int64_t kLaneKeys = 8;
constexpr int64_t kSegmentKeys = kSoftmaxChunks * kLaneKeys;  // 256

// Visits the keys of set c of a row of k_len keys in key order.
template <typename F>
__host__ __device__ __forceinline__ void for_softmax_set(int64_t c, int64_t k_len, F&& f) {
  for (int64_t begin = c * kLaneKeys; begin < k_len; begin += kSegmentKeys) {
    const int64_t end = begin + kLaneKeys < k_len ? begin + kLaneKeys : k_len;
    for (int64_t k = begin; k < end; ++k) f(k);
  }
}

// Row max and count of allowed keys of z = scaled_logit(logit, scale). TL: the logits' element type (uint16_t: bf16
// rows, float: fp32 rows), here and in the softmax kernels below.
template <typename TL>
struct SoftmaxMaxCount {
  static constexpr bool kCoop = false;
  static constexpr int kOut = 2;
  int64_t chunks, k_len, k_pitch, q_len, heads;
  const TL* logits;
  const uint8_t* allowed;
  float scale;
  float* row_max;
  float* row_count;
  __device__ void chunk(int64_t t, int64_t c, float* out) const {
    const TL* row = logits + t * k_pitch;
    const uint8_t* mask = allowed ? mask_row(allowed, t, q_len, heads, k_pitch) : nullptr;
    float max_z = kLowestFloat, count = 0.0f;
    for_softmax_set(c, k_len, [&](int64_t k) {
      const bool on = mask == nullptr || mask[k] != 0;
      const float z = scaled_logit(row[k], scale);
      max_z = (on && z > max_z) ? z : max_z;
      count += on ? 1.0f : 0.0f;
    });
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
template <typename TL>
struct SoftmaxExpSum {
  static constexpr bool kCoop = false;
  static constexpr int kOut = 1;
  int64_t chunks, k_len, k_pitch, q_len, heads;
  const TL* logits;
  const uint8_t* allowed;
  const float* row_max;
  float scale;
  float* row_sum;
  __device__ void chunk(int64_t t, int64_t c, float* out) const {
    const TL* row = logits + t * k_pitch;
    const uint8_t* mask = allowed ? mask_row(allowed, t, q_len, heads, k_pitch) : nullptr;
    const float max_z = row_max[t];
    float acc = 0.0f;
    for_softmax_set(c, k_len, [&](int64_t k) {
      const float e = std::exp(scaled_logit(row[k], scale) - max_z);
      acc += (mask == nullptr || mask[k] != 0) ? e : 0.0f;
    });
    out[0] = acc;
  }
  __device__ void finish(int64_t t, const float* parts) const { row_sum[t] = ordered_sum(*this, parts, 0); }
};

template <typename TL>
__global__ void k_softmax_out(const TL* logits, const uint8_t* allowed, const float* row_max, const float* row_count,
                              const float* row_sum, uint16_t* out, float scale, int64_t q_len, int64_t heads, int64_t k_len, int64_t k_pitch, int64_t n) {
  const int64_t i = FRT_INDEX();
  if (i >= n) return;
  const int64_t t = i / k_len, k = i % k_len, at = t * k_pitch + k;
  const bool on = allowed ? mask_row(allowed, t, q_len, heads, k_pitch)[k] != 0 : true;
  const uint16_t p = bf16_store(std::exp(scaled_logit(logits[at], scale) - row_max[t]) / row_sum[t]);
  const uint16_t uniform = bf16_store(1.0f / static_cast<float>(k_len));
  out[at] = row_count[t] == 0.0f ? uniform : (on ? p : static_cast<uint16_t>(0));
}

// Backward: p is the fp32 probability the forward produced before rounding (uniform for rows with no allowed key).
// dot = sum(p * dp) is chunked; as in eager, the fp32 softmax grad is rounded to bf16 at the cast back to the bf16
// scaled logits, then the bf16 `* scale` backward rounds again.
template <typename TL>
inline __host__ __device__ float softmax_prob(TL logit, float scale, float max_z, float count, float sum, int64_t k_len) {
  return count == 0.0f ? 1.0f / static_cast<float>(k_len) : std::exp(scaled_logit(logit, scale) - max_z) / sum;
}

// sum over keys of p * dp with p recomputed from the logits and the row statistics (softmax backward).
template <typename TL>
struct SoftmaxDot {
  static constexpr bool kCoop = false;
  static constexpr int kOut = 1;
  int64_t chunks, k_len, k_pitch, q_len, heads;
  const TL* logits;
  const uint8_t* allowed;
  const float* row_max;
  const float* row_count;
  const float* row_sum;
  const uint16_t* grad_probs;
  float scale;
  float* dot;
  __device__ void chunk(int64_t t, int64_t c, float* out) const {
    const bool empty = row_count[t] == 0.0f;
    const uint8_t* mask = allowed ? mask_row(allowed, t, q_len, heads, k_pitch) : nullptr;
    float acc = 0.0f;
    for_softmax_set(c, k_len, [&](int64_t k) {
      const bool on = empty || mask == nullptr || mask[k] != 0;
      const float p = softmax_prob(logits[t * k_pitch + k], scale, row_max[t], row_count[t], row_sum[t], k_len);
      acc = on ? std::fma(p, bf16_load(grad_probs[t * k_pitch + k]), acc) : acc;
    });
    out[0] = acc;
  }
  __device__ void finish(int64_t t, const float* parts) const { dot[t] = ordered_sum(*this, parts, 0); }
};

// The same from kept fp32 probabilities.
struct ProbsDot {
  static constexpr bool kCoop = false;
  static constexpr int kOut = 1;
  int64_t chunks, k_len, k_pitch, p_pitch, q_len, heads;
  const float* probs;
  const uint8_t* allowed;
  const uint16_t* grad_probs;
  float* dot;
  __device__ void chunk(int64_t t, int64_t c, float* out) const {
    const uint8_t* mask = allowed ? mask_row(allowed, t, q_len, heads, k_pitch) : nullptr;
    float acc = 0.0f;
    for_softmax_set(c, k_len, [&](int64_t k) {
      const float p = probs[t * p_pitch + k];
      const bool on = mask == nullptr || mask[k] != 0 || p != 0.0f;
      acc = on ? std::fma(p, bf16_load(grad_probs[t * k_pitch + k]), acc) : acc;
    });
    out[0] = acc;
  }
  __device__ void finish(int64_t t, const float* parts) const { dot[t] = ordered_sum(*this, parts, 0); }
};

template <typename TL>
__global__ void k_softmax_bwd_out(const TL* logits, const uint8_t* allowed, const float* row_max, const float* row_count,
                                  const float* row_sum, const float* row_dot, const uint16_t* grad_probs, uint16_t* grad_logits, float scale,
                                  int64_t q_len, int64_t heads, int64_t k_len, int64_t k_pitch, int64_t n) {
  const int64_t i = FRT_INDEX();
  if (i >= n) return;
  const int64_t t = i / k_len, k = i % k_len, at = t * k_pitch + k;
  const bool on = row_count[t] == 0.0f || allowed == nullptr || mask_row(allowed, t, q_len, heads, k_pitch)[k] != 0;
  const float p = softmax_prob(logits[at], scale, row_max[t], row_count[t], row_sum[t], k_len);
  const uint16_t g = bf16_store(bf16_load(bf16_store(p * (bf16_load(grad_probs[at]) - row_dot[t]))) * scale);
  grad_logits[at] = on ? g : static_cast<uint16_t>(0);
}

// k_softmax_out that also writes the fp32 probabilities it rounds: 0 for masked keys, uniform for rows without an
// allowed key. With those, a key takes part in the backward iff it is unmasked or its probability is nonzero, which is
// exactly the logits-based rule (empty rows are uniform, masked keys of other rows are 0).
template <typename TL>
__global__ void k_softmax_out_probs(const TL* logits, const uint8_t* allowed, const float* row_max, const float* row_count,
                                    const float* row_sum, uint16_t* out, float* probs, float scale, int64_t q_len, int64_t heads,
                                    int64_t k_len, int64_t k_pitch, int64_t p_pitch, int64_t n) {
  const int64_t i = FRT_INDEX();
  if (i >= n) return;
  const int64_t t = i / k_len, k = i % k_len, at = t * k_pitch + k;
  const bool on = allowed ? mask_row(allowed, t, q_len, heads, k_pitch)[k] != 0 : true;
  const bool empty = row_count[t] == 0.0f;
  const float p = std::exp(scaled_logit(logits[at], scale) - row_max[t]) / row_sum[t];
  const float uniform = 1.0f / static_cast<float>(k_len);
  probs[t * p_pitch + k] = empty ? uniform : (on ? p : 0.0f);
  out[at] = empty ? bf16_store(uniform) : (on ? bf16_store(p) : static_cast<uint16_t>(0));
}

__global__ void k_softmax_bwd_from_probs(const float* probs, const uint8_t* allowed, const float* row_dot, const uint16_t* grad_probs,
                                         uint16_t* grad_logits, float scale, int64_t q_len, int64_t heads, int64_t k_len, int64_t k_pitch,
                                         int64_t p_pitch, int64_t n) {
  const int64_t i = FRT_INDEX();
  if (i >= n) return;
  const int64_t t = i / k_len, k = i % k_len, at = t * k_pitch + k;
  const float p = probs[t * p_pitch + k];
  const bool on = allowed == nullptr || mask_row(allowed, t, q_len, heads, k_pitch)[k] != 0 || p != 0.0f;
  const uint16_t g = bf16_store(bf16_load(bf16_store(p * (bf16_load(grad_probs[at]) - row_dot[t]))) * scale);
  grad_logits[at] = on ? g : static_cast<uint16_t>(0);
}

// ---- warp softmax ---------------------------------------------------------------------------------
// Rows of at most kWarpSoftmaxMaxKeys keys: one warp per row, the whole masked softmax in one launch. Lane l owns key
// set l (for_softmax_set), keeps its scaled logits, mask bits and gradients in registers across the passes, forms its
// set partials in key order, and the row totals are combined in set order by every lane in lockstep through shuffles:
// the arithmetic of the long-row kernels. Rows are accessed by 16-byte runs where k_len and the bases allow
// (Align::k16: k_len % 8 == 0), by 4-byte pieces when k_len is even (Align::k4), else element by element; the key
// ownership is the same in every case.
constexpr int kSoftmaxWarps = 8;                            // rows per block
constexpr int64_t kWarpSoftmaxMaxKeys = 8 * kSegmentKeys;  // 2048
constexpr int kRun = static_cast<int>(kLaneKeys);

enum class Align { k16, k4, k2 };

// Keys of a lane's run that exist, given the run's first key.
__device__ __forceinline__ int run_keys(int64_t begin, int64_t k_len) {
  const int64_t n = k_len - begin;
  return n <= 0 ? 0 : (n < kLaneKeys ? static_cast<int>(n) : kRun);
}

template <Align A>
__device__ __forceinline__ void load_run_bf16(const uint16_t* p, int n, float* out) {
  if constexpr (A == Align::k16) {
    if (n == kRun) {
      Vec16<uint16_t>::load(p, out);
      return;
    }
  } else if constexpr (A == Align::k4) {
#pragma unroll
    for (int v = 0; v < kRun / 2; ++v) {
      if (2 * v < n) {
        const uint32_t w = *reinterpret_cast<const uint32_t*>(p + 2 * v);
        out[2 * v] = bf16_load(static_cast<uint16_t>(w & 0xffffu));
        out[2 * v + 1] = bf16_load(static_cast<uint16_t>(w >> 16));
      } else {
        out[2 * v] = out[2 * v + 1] = 0.0f;
      }
    }
    return;
  }
#pragma unroll
  for (int i = 0; i < kRun; ++i) out[i] = i < n ? bf16_load(p[i]) : 0.0f;
}

template <Align A>
__device__ __forceinline__ void store_run_bf16(uint16_t* p, int n, const float* v) {
  if constexpr (A == Align::k16) {
    if (n == kRun) {
      Vec16<uint16_t>::store(p, v);
      return;
    }
  } else if constexpr (A == Align::k4) {
#pragma unroll
    for (int w = 0; w < kRun / 2; ++w)
      if (2 * w < n)
        *reinterpret_cast<uint32_t*>(p + 2 * w) =
            static_cast<uint32_t>(bf16_store(v[2 * w])) | (static_cast<uint32_t>(bf16_store(v[2 * w + 1])) << 16);
    return;
  }
#pragma unroll
  for (int i = 0; i < kRun; ++i)
    if (i < n) p[i] = bf16_store(v[i]);
}

template <Align A>
__device__ __forceinline__ void load_run_f32(const float* p, int n, float* out) {
  if constexpr (A == Align::k16) {
    if (n == kRun) {
      const float4 a = *reinterpret_cast<const float4*>(p), b = *reinterpret_cast<const float4*>(p + 4);
      out[0] = a.x;
      out[1] = a.y;
      out[2] = a.z;
      out[3] = a.w;
      out[4] = b.x;
      out[5] = b.y;
      out[6] = b.z;
      out[7] = b.w;
      return;
    }
  } else if constexpr (A == Align::k4) {
#pragma unroll
    for (int v = 0; v < kRun / 2; ++v) {
      if (2 * v < n) {
        const float2 w = *reinterpret_cast<const float2*>(p + 2 * v);
        out[2 * v] = w.x;
        out[2 * v + 1] = w.y;
      } else {
        out[2 * v] = out[2 * v + 1] = 0.0f;
      }
    }
    return;
  }
#pragma unroll
  for (int i = 0; i < kRun; ++i) out[i] = i < n ? p[i] : 0.0f;
}

template <Align A>
__device__ __forceinline__ void store_run_f32(float* p, int n, const float* v) {
  if constexpr (A == Align::k16) {
    if (n == kRun) {
      *reinterpret_cast<float4*>(p) = make_float4(v[0], v[1], v[2], v[3]);
      *reinterpret_cast<float4*>(p + 4) = make_float4(v[4], v[5], v[6], v[7]);
      return;
    }
  } else if constexpr (A == Align::k4) {
#pragma unroll
    for (int w = 0; w < kRun / 2; ++w)
      if (2 * w < n) *reinterpret_cast<float2*>(p + 2 * w) = make_float2(v[2 * w], v[2 * w + 1]);
    return;
  }
#pragma unroll
  for (int i = 0; i < kRun; ++i)
    if (i < n) p[i] = v[i];
}

// Bit i set iff key i of the run exists and is allowed; a null mask allows every key.
template <Align A>
__device__ __forceinline__ uint32_t load_run_mask(const uint8_t* m, int n) {
  if (m == nullptr) return n >= kRun ? 0xffu : ((1u << n) - 1u);
  uint32_t bits = 0;
  if constexpr (A == Align::k16) {
    if (n == kRun) {
      const uint2 w = *reinterpret_cast<const uint2*>(m);
      const uint32_t h[2] = {w.x, w.y};
#pragma unroll
      for (int i = 0; i < kRun; ++i) bits |= (((h[i / 4] >> (8 * (i % 4))) & 0xffu) != 0u ? 1u : 0u) << i;
      return bits;
    }
  } else if constexpr (A == Align::k4) {
#pragma unroll
    for (int v = 0; v < kRun / 2; ++v)
      if (2 * v < n) {
        const uint32_t w = *reinterpret_cast<const uint16_t*>(m + 2 * v);
        bits |= ((w & 0xffu) != 0u ? 1u : 0u) << (2 * v);
        bits |= ((w >> 8) != 0u ? 1u : 0u) << (2 * v + 1);
      }
    return bits;
  }
#pragma unroll
  for (int i = 0; i < kRun; ++i) bits |= (i < n && m[i] != 0 ? 1u : 0u) << i;
  return bits;
}

struct WarpRowStats {
  float max_z, count, sum;
};

// Every lane returns the 32 lane partials added in lane order.
__device__ __forceinline__ float lane_ordered_sum(float part) {
  float acc = 0.0f;
#pragma unroll
  for (int l = 0; l < 32; ++l) acc += __shfl_sync(0xffffffffu, part, l);
  return acc;
}

// A run of logits of either element type (the fp32 rows share the bf16 rows' pitch, so a run's alignment class
// carries over: 16-byte runs of bf16 are 32-byte runs of fp32).
template <Align A>
__device__ __forceinline__ void load_run_logits(const uint16_t* p, int n, float* out) { load_run_bf16<A>(p, n, out); }
template <Align A>
__device__ __forceinline__ void load_run_logits(const float* p, int n, float* out) { load_run_f32<A>(p, n, out); }

// Loads the lane's share of a row (z = scaled_logit(logit, scale) per key: bf16(logit * scale) for bf16 rows, logit *
// scale in fp32 for fp32 rows; mask bits and key count per run) and returns the row's max and count of allowed keys
// (exact in any order) and its sum of exp(z - max) over the allowed keys in the stated order. On return `e` holds
// exp(z - max) per key (the output pass divides it by the sum: the same expf value, computed once); runs no key fills
// are skipped.
template <int kSeg, Align A, typename TL>
__device__ __forceinline__ WarpRowStats warp_softmax_load(const TL* row, const uint8_t* mask, float scale, int64_t k_len, int lane,
                                                          float (&e)[kSeg][kRun], uint32_t (&on)[kSeg], int (&n)[kSeg]) {
  float max_z = kLowestFloat, count = 0.0f;
#pragma unroll
  for (int j = 0; j < kSeg; ++j) {
    const int64_t begin = static_cast<int64_t>(j) * kSegmentKeys + lane * kLaneKeys;
    n[j] = run_keys(begin, k_len);
    if (n[j] > 0) {
      load_run_logits<A>(row + begin, n[j], e[j]);
      on[j] = load_run_mask<A>(mask ? mask + begin : nullptr, n[j]);
#pragma unroll
      for (int i = 0; i < kRun; ++i) {
        e[j][i] = std::is_same<TL, float>::value ? e[j][i] * scale : bf16_load(bf16_store(e[j][i] * scale));
        const bool o = (on[j] >> i) & 1u;
        max_z = (o && e[j][i] > max_z) ? e[j][i] : max_z;
        count += o ? 1.0f : 0.0f;
      }
    } else {
      on[j] = 0u;
#pragma unroll
      for (int i = 0; i < kRun; ++i) e[j][i] = 0.0f;
    }
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    const float m = __shfl_xor_sync(0xffffffffu, max_z, o);
    max_z = m > max_z ? m : max_z;
    count += __shfl_xor_sync(0xffffffffu, count, o);
  }
  float part = 0.0f;
#pragma unroll
  for (int j = 0; j < kSeg; ++j) {
    if (n[j] == 0) continue;
#pragma unroll
    for (int i = 0; i < kRun; ++i) {
      e[j][i] = std::exp(e[j][i] - max_z);
      part += ((on[j] >> i) & 1u) ? e[j][i] : 0.0f;
    }
  }
  return WarpRowStats{max_z, count, lane_ordered_sum(part)};
}

// Two blocks per SM at least (16 warps): the row's registers (up to 8 runs of 8 keys, their mask bits and gradients)
// would otherwise leave an SM with one block of these latency-bound warps.
// AP: the fp32 probabilities' alignment (their rows have their own pitch p_pitch). TL: the logits' element type.
template <int kSeg, Align A, Align AP, bool kProbs, typename TL>
__global__ void __launch_bounds__(32 * kSoftmaxWarps, 2) k_softmax_warp(const TL* logits, const uint8_t* allowed, uint16_t* out, float* probs,
                                                                        float scale, int64_t q_len, int64_t heads, int64_t k_len, int64_t k_pitch,
                                                                        int64_t p_pitch, int64_t rows) {
  const int lane = threadIdx.x & 31;
  const int64_t t = static_cast<int64_t>(blockIdx.x) * kSoftmaxWarps + threadIdx.x / 32;
  if (t >= rows) return;
  const uint8_t* mask = allowed ? mask_row(allowed, t, q_len, heads, k_pitch) : nullptr;
  float e[kSeg][kRun];
  uint32_t on[kSeg];
  int n[kSeg];
  const WarpRowStats st = warp_softmax_load<kSeg, A>(logits + t * k_pitch, mask, scale, k_len, lane, e, on, n);
  const bool empty = st.count == 0.0f;
  const float uniform = 1.0f / static_cast<float>(k_len);
#pragma unroll
  for (int j = 0; j < kSeg; ++j) {
    if (n[j] == 0) continue;
    const int64_t at = t * k_pitch + static_cast<int64_t>(j) * kSegmentKeys + lane * kLaneKeys;
    float p[kRun];
#pragma unroll
    for (int i = 0; i < kRun; ++i) {
      const float q = e[j][i] / st.sum;
      p[i] = empty ? uniform : (((on[j] >> i) & 1u) ? q : 0.0f);
    }
    if constexpr (kProbs) store_run_f32<AP>(probs + t * p_pitch + static_cast<int64_t>(j) * kSegmentKeys + lane * kLaneKeys, n[j], p);
    store_run_bf16<A>(out + at, n[j], p);
  }
}

// p: the lane's probabilities (recomputed from the logits, or the kept fp32 ones); on: whether the key takes part
// (k_softmax_bwd_out / k_softmax_bwd_from_probs's rule). dot = sum of p * dp over those keys in the stated order.
template <int kSeg, Align A, Align AP, bool kFromProbs, typename TL>
__global__ void __launch_bounds__(32 * kSoftmaxWarps, 2) k_softmax_bwd_warp(const TL* logits, const float* probs_in, const uint8_t* allowed,
                                                                            const uint16_t* grad_probs, uint16_t* grad_logits, float scale,
                                                                            int64_t q_len, int64_t heads, int64_t k_len, int64_t k_pitch,
                                                                            int64_t p_pitch, int64_t rows) {
  const int lane = threadIdx.x & 31;
  const int64_t t = static_cast<int64_t>(blockIdx.x) * kSoftmaxWarps + threadIdx.x / 32;
  if (t >= rows) return;
  const uint8_t* mask = allowed ? mask_row(allowed, t, q_len, heads, k_pitch) : nullptr;
  float p[kSeg][kRun];
  uint32_t on[kSeg];
  int n[kSeg];
  if constexpr (!kFromProbs) {
    const WarpRowStats st = warp_softmax_load<kSeg, A>(logits + t * k_pitch, mask, scale, k_len, lane, p, on, n);  // p: exp(z - max)
    const bool empty = st.count == 0.0f;
#pragma unroll
    for (int j = 0; j < kSeg; ++j) {
      if (empty || mask == nullptr) on[j] = load_run_mask<A>(nullptr, n[j]);
      if (n[j] == 0) continue;
#pragma unroll
      for (int i = 0; i < kRun; ++i) p[j][i] = empty ? 1.0f / static_cast<float>(k_len) : p[j][i] / st.sum;
    }
  } else {
    const float* prow = probs_in + t * p_pitch;
#pragma unroll
    for (int j = 0; j < kSeg; ++j) {
      const int64_t begin = static_cast<int64_t>(j) * kSegmentKeys + lane * kLaneKeys;
      n[j] = run_keys(begin, k_len);
      const int64_t off = n[j] > 0 ? begin : 0;
      load_run_f32<AP>(prow + off, n[j], p[j]);
      on[j] = load_run_mask<A>(mask ? mask + off : nullptr, n[j]);
#pragma unroll
      for (int i = 0; i < kRun; ++i) on[j] |= (i < n[j] && p[j][i] != 0.0f ? 1u : 0u) << i;
    }
  }
  const uint16_t* drow = grad_probs + t * k_pitch;
  float dp[kSeg][kRun];
#pragma unroll
  for (int j = 0; j < kSeg; ++j) {
    const int64_t begin = static_cast<int64_t>(j) * kSegmentKeys + lane * kLaneKeys;
    load_run_bf16<A>(drow + (n[j] > 0 ? begin : 0), n[j], dp[j]);
  }
  float part = 0.0f;
#pragma unroll
  for (int j = 0; j < kSeg; ++j)
#pragma unroll
    for (int i = 0; i < kRun; ++i) part = ((on[j] >> i) & 1u) ? std::fma(p[j][i], dp[j][i], part) : part;
  const float dot = lane_ordered_sum(part);
#pragma unroll
  for (int j = 0; j < kSeg; ++j) {
    if (n[j] == 0) continue;
    const int64_t at = t * k_pitch + static_cast<int64_t>(j) * kSegmentKeys + lane * kLaneKeys;
    float g[kRun];
#pragma unroll
    for (int i = 0; i < kRun; ++i) {
      const float v = bf16_load(bf16_store(bf16_load(bf16_store(p[j][i] * (dp[j][i] - dot))) * scale));
      g[i] = ((on[j] >> i) & 1u) ? v : 0.0f;
    }
    store_run_bf16<A>(grad_logits + at, n[j], g);
  }
}

template <typename K, typename... Args>
void launch_softmax_warp(const char* name, int64_t rows, int64_t k_len, K kernel, Args... args) {
  if (rows <= 0) return;
  const int64_t blocks = (rows + kSoftmaxWarps - 1) / kSoftmaxWarps;
  const ::flashrt_train::profile::Scope scope("op:", name, rows * k_len);
  kernel<<<static_cast<unsigned>(blocks), 32 * kSoftmaxWarps, 0, static_cast<cudaStream_t>(::flashrt_train::compute_stream())>>>(args..., rows);
  check_launch(name);
}
bool warp_softmax_fits(int64_t k_len) { return k_len <= kWarpSoftmaxMaxKeys; }

bool aligned_to(const void* p, size_t a) { return p == nullptr || reinterpret_cast<uintptr_t>(p) % a == 0; }

// Access width of softmax rows of the given pitch: the bf16 rows, the fp32 rows and the mask.
Align softmax_align(int64_t pitch, std::initializer_list<const void*> bf16_rows, std::initializer_list<const void*> f32_rows,
                    const void* mask) {
  const auto all = [](std::initializer_list<const void*> ps, size_t a) {
    for (const void* p : ps)
      if (!aligned_to(p, a)) return false;
    return true;
  };
  if (pitch % 8 == 0 && all(bf16_rows, 16) && all(f32_rows, 16) && aligned_to(mask, 8)) return Align::k16;
  if (pitch % 2 == 0 && all(bf16_rows, 4) && all(f32_rows, 8) && aligned_to(mask, 2)) return Align::k4;
  return Align::k2;
}

// Calls f(segments, align) with std::integral_constant arguments: the row's exact 256-key segment count (1..8; a lane
// then holds no register run that no key fills) and its Align.
template <typename F>
void softmax_dispatch(int64_t k_len, Align a, F&& f) {
  const auto with_align = [&](auto seg) {
    switch (a) {
      case Align::k16: f(seg, std::integral_constant<Align, Align::k16>{}); break;
      case Align::k4: f(seg, std::integral_constant<Align, Align::k4>{}); break;
      case Align::k2: f(seg, std::integral_constant<Align, Align::k2>{}); break;
    }
  };
  const int64_t segments = (k_len + kSegmentKeys - 1) / kSegmentKeys;
  switch (segments) {
    case 1: with_align(std::integral_constant<int, 1>{}); break;
    case 2: with_align(std::integral_constant<int, 2>{}); break;
    case 3: with_align(std::integral_constant<int, 3>{}); break;
    case 4: with_align(std::integral_constant<int, 4>{}); break;
    case 5: with_align(std::integral_constant<int, 5>{}); break;
    case 6: with_align(std::integral_constant<int, 6>{}); break;
    case 7: with_align(std::integral_constant<int, 7>{}); break;
    default: with_align(std::integral_constant<int, 8>{}); break;
  }
}

// f(segments, align, probs_align): the above with the fp32 probabilities' own alignment.
template <typename F>
void softmax_dispatch(int64_t k_len, Align a, Align ap, F&& f) {
  softmax_dispatch(k_len, a, [&](auto seg, auto al) {
    switch (ap) {
      case Align::k16: f(seg, al, std::integral_constant<Align, Align::k16>{}); break;
      case Align::k4: f(seg, al, std::integral_constant<Align, Align::k4>{}); break;
      case Align::k2: f(seg, al, std::integral_constant<Align, Align::k2>{}); break;
    }
  });
}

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

// The same permutations by 16-byte pieces of the contiguous head_dim runs (head_dim % 8 == 0, 16-byte aligned bases).
__global__ void k_permute_blhd_bhld_vec(const uint4* in, uint4* out, int64_t len, int64_t heads, int64_t pieces, int64_t n) {
  const int64_t i = FRT_INDEX();  // piece index in the [b, h, l, p] output
  if (i >= n) return;
  const int64_t p = i % pieces;
  const int64_t l = (i / pieces) % len;
  const int64_t h = (i / (pieces * len)) % heads;
  const int64_t b = i / (pieces * len * heads);
  out[i] = in[((b * len + l) * heads + h) * pieces + p];
}

__global__ void k_permute_bhld_blhd_vec(const uint4* in, uint4* out, int64_t len, int64_t heads, int64_t pieces, int64_t n) {
  const int64_t i = FRT_INDEX();  // piece index in the [b, l, h, p] output
  if (i >= n) return;
  const int64_t p = i % pieces;
  const int64_t h = (i / pieces) % heads;
  const int64_t l = (i / (pieces * heads)) % len;
  const int64_t b = i / (pieces * heads * len);
  out[i] = in[((b * heads + h) * len + l) * pieces + p];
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
template <typename T>
__global__ void k_embedding_gather(const T* table, const int64_t* ids, T* out, int64_t dim, int64_t n) {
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

__device__ __forceinline__ float gelu_tanh_bwd_elem(float v, float grad_out) {
  const float x_sq = v * v;
  const float t = std::tanh(kGeluBeta * (v + kGeluKappa * x_sq * v));
  const float left_derivative = 0.5f * (1.0f + t);
  const float right_derivative = 0.5f * v * (1.0f - t * t) * kGeluBeta * (1.0f + 3.0f * kGeluKappa * x_sq);
  return grad_out * (left_derivative + right_derivative);
}

__global__ void k_gelu_tanh_bwd(const uint16_t* x, const uint16_t* grad_out, uint16_t* grad_in, int64_t n) {
  const int64_t i = FRT_INDEX();
  if (i >= n) return;
  grad_in[i] = bf16_store(gelu_tanh_bwd_elem(bf16_load(x[i]), bf16_load(grad_out[i])));
}

// The same by 16-byte vectors (n % 8 == 0, aligned bases); grad_in may alias grad_out.
__global__ void k_gelu_tanh_bwd_vec(const uint16_t* x, const uint16_t* grad_out, uint16_t* grad_in, int64_t vectors) {
  const int64_t j = FRT_INDEX();
  if (j >= vectors) return;
  float v[8], d[8];
  Vec16<uint16_t>::load(x + j * 8, v);
  Vec16<uint16_t>::load(grad_out + j * 8, d);
  for (int i = 0; i < 8; ++i) v[i] = gelu_tanh_bwd_elem(v[i], d[i]);
  Vec16<uint16_t>::store(grad_in + j * 8, v);
}

// GeGLU product gelu_tanh(gate) * up and its backward in one pass each, with exactly the per-element arithmetic and
// bf16 rounding points of gelu_tanh_bf16 -> mul_bf16 (forward) and mul_bf16, mul_bf16 -> gelu_tanh_backward_bf16
// (backward), so no gelu output tensor is kept.
__device__ __forceinline__ float geglu_elem(float x, float u) {
  const float inner = 0.7978845608028654f * (x + 0.044715f * (x * x * x));
  const uint16_t act = bf16_store(0.5f * x * (1.0f + std::tanh(inner)));
  return bf16_load(act) * u;
}

__global__ void k_geglu(const uint16_t* gate, const uint16_t* up, uint16_t* out, int64_t n) {
  const int64_t i = FRT_INDEX();
  if (i >= n) return;
  out[i] = bf16_store(geglu_elem(bf16_load(gate[i]), bf16_load(up[i])));
}

__global__ void k_geglu_vec(const uint16_t* gate, const uint16_t* up, uint16_t* out, int64_t vectors) {
  const int64_t j = FRT_INDEX();
  if (j >= vectors) return;
  float x[8], u[8];
  Vec16<uint16_t>::load(gate + j * 8, x);
  Vec16<uint16_t>::load(up + j * 8, u);
  for (int i = 0; i < 8; ++i) x[i] = bf16_load(bf16_store(geglu_elem(x[i], u[i])));
  Vec16<uint16_t>::store(out + j * 8, x);
}

// grad_up = d * gelu(x) and grad_gate = gelu'(x) * (d * u), with the forward's rounding points.
__device__ __forceinline__ void geglu_bwd_elem(float x, float u, float d, float& g_up, float& g_gate) {
  const float inner = 0.7978845608028654f * (x + 0.044715f * (x * x * x));
  const uint16_t act = bf16_store(0.5f * x * (1.0f + std::tanh(inner)));
  g_up = d * bf16_load(act);
  const uint16_t d_act = bf16_store(d * u);
  const float x_sq = x * x;
  const float t = std::tanh(kGeluBeta * (x + kGeluKappa * x_sq * x));
  const float left_derivative = 0.5f * (1.0f + t);
  const float right_derivative = 0.5f * x * (1.0f - t * t) * kGeluBeta * (1.0f + 3.0f * kGeluKappa * x_sq);
  g_gate = bf16_load(d_act) * (left_derivative + right_derivative);
}

__global__ void k_geglu_bwd(const uint16_t* gate, const uint16_t* up, const uint16_t* grad_out, uint16_t* grad_up, uint16_t* grad_gate,
                            int64_t n) {
  const int64_t i = FRT_INDEX();
  if (i >= n) return;
  // All inputs are read before any output is written, so grad_up may alias up and grad_gate may alias gate or grad_out.
  float g_up, g_gate;
  geglu_bwd_elem(bf16_load(gate[i]), bf16_load(up[i]), bf16_load(grad_out[i]), g_up, g_gate);
  grad_up[i] = bf16_store(g_up);
  grad_gate[i] = bf16_store(g_gate);
}

__global__ void k_geglu_bwd_vec(const uint16_t* gate, const uint16_t* up, const uint16_t* grad_out, uint16_t* grad_up, uint16_t* grad_gate,
                                int64_t vectors) {
  const int64_t j = FRT_INDEX();
  if (j >= vectors) return;
  float x[8], u[8], d[8], g_up[8], g_gate[8];
  Vec16<uint16_t>::load(gate + j * 8, x);
  Vec16<uint16_t>::load(up + j * 8, u);
  Vec16<uint16_t>::load(grad_out + j * 8, d);
  for (int i = 0; i < 8; ++i) geglu_bwd_elem(x[i], u[i], d[i], g_up[i], g_gate[i]);
  Vec16<uint16_t>::store(grad_up + j * 8, g_up);
  Vec16<uint16_t>::store(grad_gate + j * 8, g_gate);
}

// Strided-row forms: rows of `width` (elements or 16-byte vectors) with their own strides.
__global__ void k_geglu_rows(const uint16_t* gate, const uint16_t* up, int64_t in_stride, uint16_t* out, int64_t out_stride, int64_t width, int64_t n) {
  const int64_t i = FRT_INDEX();
  if (i >= n) return;
  const int64_t r = i / width, c = i % width, at = r * in_stride + c;
  out[r * out_stride + c] = bf16_store(geglu_elem(bf16_load(gate[at]), bf16_load(up[at])));
}

__global__ void k_geglu_rows_vec(const uint16_t* gate, const uint16_t* up, int64_t in_stride, uint16_t* out, int64_t out_stride, int64_t vec_width,
                                 int64_t vectors) {
  const int64_t j = FRT_INDEX();
  if (j >= vectors) return;
  const int64_t r = j / vec_width, c = (j % vec_width) * 8, at = r * in_stride + c;
  float x[8], u[8];
  Vec16<uint16_t>::load(gate + at, x);
  Vec16<uint16_t>::load(up + at, u);
  for (int i = 0; i < 8; ++i) x[i] = bf16_load(bf16_store(geglu_elem(x[i], u[i])));
  Vec16<uint16_t>::store(out + r * out_stride + c, x);
}

__global__ void k_geglu_bwd_rows(const uint16_t* gate, const uint16_t* up, int64_t in_stride, const uint16_t* grad_out, int64_t grad_out_stride,
                                 uint16_t* grad_up, uint16_t* grad_gate, int64_t grad_stride, int64_t width, int64_t n) {
  const int64_t i = FRT_INDEX();
  if (i >= n) return;
  const int64_t r = i / width, c = i % width, at = r * in_stride + c;
  float g_up, g_gate;
  geglu_bwd_elem(bf16_load(gate[at]), bf16_load(up[at]), bf16_load(grad_out[r * grad_out_stride + c]), g_up, g_gate);
  grad_up[r * grad_stride + c] = bf16_store(g_up);
  grad_gate[r * grad_stride + c] = bf16_store(g_gate);
}

__global__ void k_geglu_bwd_rows_vec(const uint16_t* gate, const uint16_t* up, int64_t in_stride, const uint16_t* grad_out, int64_t grad_out_stride,
                                     uint16_t* grad_up, uint16_t* grad_gate, int64_t grad_stride, int64_t vec_width, int64_t vectors) {
  const int64_t j = FRT_INDEX();
  if (j >= vectors) return;
  const int64_t r = j / vec_width, c = (j % vec_width) * 8, at = r * in_stride + c;
  float x[8], u[8], d[8], g_up[8], g_gate[8];
  Vec16<uint16_t>::load(gate + at, x);
  Vec16<uint16_t>::load(up + at, u);
  Vec16<uint16_t>::load(grad_out + r * grad_out_stride + c, d);
  for (int i = 0; i < 8; ++i) geglu_bwd_elem(x[i], u[i], d[i], g_up[i], g_gate[i]);
  Vec16<uint16_t>::store(grad_up + r * grad_stride + c, g_up);
  Vec16<uint16_t>::store(grad_gate + r * grad_stride + c, g_gate);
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
template <typename S, typename X = uint16_t, typename GO = uint16_t, typename GX = uint16_t>
__global__ void k_rms_bwd_dx(const X* x, const float* inv, const S* scale, const GO* grad_out, const float* sum_gx,
                             GX* grad_x, int64_t len, int64_t dim, int64_t n) {
  const int64_t i = FRT_INDEX();
  if (i >= n) return;
  const int64_t r = i / dim, d = i % dim;
  const S* sc = len > 0 ? scale + (r / len) * 3 * dim : scale;
  const float rr = inv[r];
  const float g = load_f32(grad_out[i]) * (1.0f + load_f32(sc[d]));
  const float coef = rr * rr * rr / static_cast<float>(dim) * sum_gx[r];
  grad_x[i] = store_as<GX>(std::fma(rr, g, -(coef * load_f32(x[i]))));  // the contraction written out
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
template <typename X = uint16_t, typename W = uint16_t, typename GO = uint16_t, typename GX = uint16_t>
__global__ void k_ln_bwd_dx(const X* x, const float* mean, const float* inv, const W* weight, const GO* grad_out,
                            const float* sum_g, const float* sum_gx, GX* grad_x, int64_t dim, int64_t n) {
  const int64_t i = FRT_INDEX();
  if (i >= n) return;
  const int64_t r = i / dim, d = i % dim;
  const float g = load_f32(grad_out[i]) * load_f32(weight[d]);
  const float x_hat = (load_f32(x[i]) - mean[r]) * inv[r];
  const float mean_g = sum_g[r] / static_cast<float>(dim), mean_gx = sum_gx[r] / static_cast<float>(dim);
  grad_x[i] = store_as<GX>(inv[r] * std::fma(-x_hat, mean_gx, g - mean_g));  // the contraction written out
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

__global__ void k_rope_bwd_vec(const uint16_t* grad_out, const uint16_t* cos, const uint16_t* sin, uint16_t* grad_in, int64_t len,
                               int64_t heads, int64_t head_dim, int64_t vectors) {
  const int64_t j = FRT_INDEX();
  if (j >= vectors) return;
  const int64_t i = j * 8;
  const int64_t d = i % head_dim;
  const int64_t l = (i / (head_dim * heads)) % len;
  const int64_t b = i / (head_dim * heads * len);
  const int64_t half = head_dim / 2;
  const int64_t t = (b * len + l) * head_dim;
  const bool low = d < half;
  float g[8], gr[8], c[8], s[8];
  Vec16<uint16_t>::load(grad_out + i, g);
  Vec16<uint16_t>::load(grad_out + (low ? i + half : i - half), gr);
  Vec16<uint16_t>::load(cos + t + d, c);
  Vec16<uint16_t>::load(sin + t + (low ? d + half : d - half), s);
  for (int k = 0; k < 8; ++k) {
    const float direct = g[k] * c[k];
    const float rotated = low ? gr[k] * s[k] : -gr[k] * s[k];
    g[k] = direct + rotated;
  }
  Vec16<uint16_t>::store(grad_in + i, g);
}

// k_rope_bwd_vec over tokens [first, first + count) of every sample (the same loads, products and sum per element)
__global__ void k_rope_bwd_tokens_vec(const uint16_t* grad_out, const uint16_t* cos, const uint16_t* sin, uint16_t* grad_in, int64_t len,
                                      int64_t heads, int64_t head_dim, int64_t first, int64_t count, int64_t vectors) {
  const int64_t j = FRT_INDEX();
  if (j >= vectors) return;
  const int64_t per_token = heads * head_dim, per_sample = count * per_token;
  const int64_t b = (j * 8) / per_sample, within = (j * 8) % per_sample;
  const int64_t l = first + within / per_token;
  const int64_t i = (b * len + l) * per_token + within % per_token;
  const int64_t d = i % head_dim;
  const int64_t half = head_dim / 2;
  const int64_t t = (b * len + l) * head_dim;
  const bool low = d < half;
  float g[8], gr[8], c[8], s[8];
  Vec16<uint16_t>::load(grad_out + i, g);
  Vec16<uint16_t>::load(grad_out + (low ? i + half : i - half), gr);
  Vec16<uint16_t>::load(cos + t + d, c);
  Vec16<uint16_t>::load(sin + t + (low ? d + half : d - half), s);
  for (int k = 0; k < 8; ++k) {
    const float direct = g[k] * c[k];
    const float rotated = low ? gr[k] * s[k] : -gr[k] * s[k];
    g[k] = direct + rotated;
  }
  Vec16<uint16_t>::store(grad_in + i, g);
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

template <typename T>
__global__ void k_embedding_bwd(const T* grad, const int64_t* unique_ids, const int64_t* offsets, const int64_t* order,
                                const int64_t* unique_count, T* table_grad, int64_t dim, int64_t n) {
  const int64_t i = FRT_INDEX();
  if (i >= n) return;
  const int64_t u = i / dim, d = i % dim;
  if (u >= unique_count[0]) return;
  double acc = 0.0;
  for (int64_t j = offsets[u]; j < offsets[u + 1]; ++j) acc += load_f32(grad[order[j] * dim + d]);
  const int64_t e = unique_ids[u] * dim + d;
  table_grad[e] = store_as<T>(static_cast<float>(load_f32(table_grad[e]) + acc));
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

// Weighted: d (sum(l * w) / count) / d pi = 2 * (w / count) * (pi - target), the host's (1 / mask.sum()) * mask then
// the squared error's backward.
template <typename P, typename A, typename W>
__global__ void k_squared_error_bwd_w(const P* pi, const A* actions, const float* noise, int target, const float* count, const W* w, P* grad,
                                      int64_t n) {
  const int64_t i = FRT_INDEX();
  if (i >= n) return;
  const float a = load_f32(actions[i]);
  const float ref = target == 0 ? a : noise[i] - a;
  const float g = load_f32(w[i]) / count[0];
  grad[i] = store_as<P>((2.0f * g) * (load_f32(pi[i]) - ref));
}

// count[0] = max(bf16(sum(w)), 1) by one block: the mask's sum is exact in fp32 for 0/1 weights, then rounds to bf16 as
// the host's bf16 tensor sum does.
template <typename W>
__global__ void k_loss_mask_count(const W* w, int64_t n, float* count) {
  __shared__ float part[256];
  float acc = 0.0f;
  for (int64_t i = threadIdx.x; i < n; i += 256) acc += load_f32(w[i]);
  part[threadIdx.x] = acc;
  __syncthreads();
  for (int stride = 128; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) part[threadIdx.x] += part[threadIdx.x + stride];
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    const float rounded = bf16_load(bf16_store(part[0]));
    count[0] = rounded < 1.0f ? 1.0f : rounded;
  }
}

// ---- optimizer -----------------------------------------------------------------------------------------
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
  bool scale_in_f32 = false;  // the scaled gradient stays fp32 (an fp32 gradient copy), else it is a bf16 tensor
  // p, m, v: the element's current values (fp32 of the bf16 codes), updated in place; g_raw the unscaled gradient.
  __device__ __forceinline__ void operator()(float& p, float g_raw, float& m, float& v) const {
    const float g = scale_in_f32 ? g_raw * grad_scale : bf16_load(bf16_store(g_raw * grad_scale));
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

// A bf16 parameter with an fp32 master copy and fp32 moments (a ZeRO-style optimizer over a bf16 model): the gradient
// is the bf16 one widened, the fused fp32 math runs on the master, and the parameter is the master rounded to bf16.
// One 16-byte vector of the bf16 gradient / parameter (8 elements) and two of each fp32 buffer per thread.
template <typename Update>
__global__ void k_adamw_master_vec(uint16_t* param, const uint16_t* grad, float* master, float* exp_avg, float* exp_avg_sq, Update update,
                                   int64_t vectors) {
  const int64_t j = FRT_INDEX();
  if (j >= vectors) return;
  const int64_t o = j * 8;
  float p[8], g[8], m[8], v[8];
  Vec16<uint16_t>::load(grad + o, g);
  Vec16<float>::load(master + o, p);
  Vec16<float>::load(master + o + 4, p + 4);
  Vec16<float>::load(exp_avg + o, m);
  Vec16<float>::load(exp_avg + o + 4, m + 4);
  Vec16<float>::load(exp_avg_sq + o, v);
  Vec16<float>::load(exp_avg_sq + o + 4, v + 4);
  for (int i = 0; i < 8; ++i) update(p[i], g[i], m[i], v[i]);
  Vec16<float>::store(master + o, p);
  Vec16<float>::store(master + o + 4, p + 4);
  Vec16<float>::store(exp_avg + o, m);
  Vec16<float>::store(exp_avg + o + 4, m + 4);
  Vec16<float>::store(exp_avg_sq + o, v);
  Vec16<float>::store(exp_avg_sq + o + 4, v + 4);
  Vec16<uint16_t>::store(param + o, p);
}

template <typename Update>
__global__ void k_adamw_master_elem(uint16_t* param, const uint16_t* grad, float* master, float* exp_avg, float* exp_avg_sq, Update update,
                                    int64_t n) {
  const int64_t i = FRT_INDEX();
  if (i >= n) return;
  float p = master[i], m = exp_avg[i], v = exp_avg_sq[i];
  update(p, bf16_load(grad[i]), m, v);
  master[i] = p;
  exp_avg[i] = m;
  exp_avg_sq[i] = v;
  param[i] = bf16_store(p);
}

// An fp32 parameter under the fp32-master optimizer: the parameter is its own master (no rounding on the store), the
// gradient fp32, the same fused math. One 16-byte vector (4 elements) of each buffer per thread.
template <typename Update>
__global__ void k_adamw_master_f32_vec(float* param, const float* grad, float* exp_avg, float* exp_avg_sq, Update update, int64_t vectors) {
  const int64_t j = FRT_INDEX();
  if (j >= vectors) return;
  const int64_t o = j * 4;
  float p[4], g[4], m[4], v[4];
  Vec16<float>::load(param + o, p);
  Vec16<float>::load(grad + o, g);
  Vec16<float>::load(exp_avg + o, m);
  Vec16<float>::load(exp_avg_sq + o, v);
  for (int i = 0; i < 4; ++i) update(p[i], g[i], m[i], v[i]);
  Vec16<float>::store(param + o, p);
  Vec16<float>::store(exp_avg + o, m);
  Vec16<float>::store(exp_avg_sq + o, v);
}

template <typename Update>
__global__ void k_adamw_master_f32_elem(float* param, const float* grad, float* exp_avg, float* exp_avg_sq, Update update, int64_t n) {
  const int64_t i = FRT_INDEX();
  if (i >= n) return;
  float p = param[i], m = exp_avg[i], v = exp_avg_sq[i];
  update(p, grad[i], m, v);
  param[i] = p;
  exp_avg[i] = m;
  exp_avg_sq[i] = v;
}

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

void adamw_step_fused_master(uint16_t* param, const uint16_t* grad, float* master, float* exp_avg, float* exp_avg_sq, int64_t n, float grad_scale,
                             double lr, double beta1, double beta2, double eps, double weight_decay, double bias_correction1,
                             double bias_correction2_sqrt) {
  const float bc1 = static_cast<float>(bias_correction1), bc2_sqrt = static_cast<float>(bias_correction2_sqrt);
  const float step_size = static_cast<float>(lr / bc1);
  const double lr_weight_decay = lr * weight_decay;
  const bool decay = !(std::fabs(lr_weight_decay) < 0x1p-27);
  FusedAdamW update{grad_scale, decay, lr_weight_decay, beta1, 1 - beta1, beta2, 1 - beta2, eps, step_size, bc2_sqrt};
  update.scale_in_f32 = true;
  const bool aligned = (reinterpret_cast<uintptr_t>(param) | reinterpret_cast<uintptr_t>(grad) | reinterpret_cast<uintptr_t>(master) |
                        reinterpret_cast<uintptr_t>(exp_avg) | reinterpret_cast<uintptr_t>(exp_avg_sq)) % 16 == 0;
  const int64_t vectors = aligned ? n / 8 : 0;
  FRT_LAUNCH((k_adamw_master_vec<FusedAdamW>), vectors, param, grad, master, exp_avg, exp_avg_sq, update);
  const int64_t done = vectors * 8;
  FRT_LAUNCH((k_adamw_master_elem<FusedAdamW>), n - done, param + done, grad + done, master + done, exp_avg + done, exp_avg_sq + done, update);
}

void adamw_step_fused_master_f32(float* param, const float* grad, float* exp_avg, float* exp_avg_sq, int64_t n, float grad_scale, double lr,
                                 double beta1, double beta2, double eps, double weight_decay, double bias_correction1,
                                 double bias_correction2_sqrt) {
  const float bc1 = static_cast<float>(bias_correction1), bc2_sqrt = static_cast<float>(bias_correction2_sqrt);
  const float step_size = static_cast<float>(lr / bc1);
  const double lr_weight_decay = lr * weight_decay;
  const bool decay = !(std::fabs(lr_weight_decay) < 0x1p-27);
  FusedAdamW update{grad_scale, decay, lr_weight_decay, beta1, 1 - beta1, beta2, 1 - beta2, eps, step_size, bc2_sqrt};
  update.scale_in_f32 = true;
  const bool aligned = (reinterpret_cast<uintptr_t>(param) | reinterpret_cast<uintptr_t>(grad) | reinterpret_cast<uintptr_t>(exp_avg) |
                        reinterpret_cast<uintptr_t>(exp_avg_sq)) % 16 == 0;
  const int64_t vectors = aligned ? n / 4 : 0;
  FRT_LAUNCH((k_adamw_master_f32_vec<FusedAdamW>), vectors, param, grad, exp_avg, exp_avg_sq, update);
  const int64_t done = vectors * 4;
  FRT_LAUNCH((k_adamw_master_f32_elem<FusedAdamW>), n - done, param + done, grad + done, exp_avg + done, exp_avg_sq + done, update);
}

void gelu_tanh_backward_bf16(const uint16_t* x, const uint16_t* grad_out, uint16_t* grad_in, int64_t n) {
  if (n % 8 == 0 && aligned_to(x, 16) && aligned_to(grad_out, 16) && aligned_to(grad_in, 16)) {
    FRT_LAUNCH(k_gelu_tanh_bwd_vec, n / 8, x, grad_out, grad_in);
    return;
  }
  FRT_LAUNCH(k_gelu_tanh_bwd, n, x, grad_out, grad_in);
}

void geglu_bf16(const uint16_t* gate, const uint16_t* up, uint16_t* out, int64_t n) {
  if (vectorizable<uint16_t>(n, gate, up, out)) {
    FRT_LAUNCH(k_geglu_vec, n / 8, gate, up, out);
  } else {
    FRT_LAUNCH(k_geglu, n, gate, up, out);
  }
}

void geglu_rows_bf16(const uint16_t* gate, const uint16_t* up, int64_t in_stride, uint16_t* out, int64_t out_stride, int64_t rows, int64_t width) {
  if (width % 8 == 0 && in_stride % 8 == 0 && out_stride % 8 == 0 && aligned_to(gate, 16) && aligned_to(up, 16) && aligned_to(out, 16)) {
    FRT_LAUNCH(k_geglu_rows_vec, rows * (width / 8), gate, up, in_stride, out, out_stride, width / 8);
  } else {
    FRT_LAUNCH(k_geglu_rows, rows * width, gate, up, in_stride, out, out_stride, width);
  }
}

void geglu_backward_rows_bf16(const uint16_t* gate, const uint16_t* up, int64_t in_stride, const uint16_t* grad_out, int64_t grad_out_stride,
                              uint16_t* grad_up, uint16_t* grad_gate, int64_t grad_stride, int64_t rows, int64_t width) {
  if (width % 8 == 0 && in_stride % 8 == 0 && grad_out_stride % 8 == 0 && grad_stride % 8 == 0 && aligned_to(gate, 16) && aligned_to(up, 16) &&
      aligned_to(grad_out, 16) && aligned_to(grad_up, 16) && aligned_to(grad_gate, 16)) {
    FRT_LAUNCH(k_geglu_bwd_rows_vec, rows * (width / 8), gate, up, in_stride, grad_out, grad_out_stride, grad_up, grad_gate, grad_stride, width / 8);
  } else {
    FRT_LAUNCH(k_geglu_bwd_rows, rows * width, gate, up, in_stride, grad_out, grad_out_stride, grad_up, grad_gate, grad_stride, width);
  }
}

void geglu_backward_bf16(const uint16_t* gate, const uint16_t* up, const uint16_t* grad_out, uint16_t* grad_up, uint16_t* grad_gate,
                         int64_t n) {
  if (vectorizable<uint16_t>(n, gate, up, grad_out, grad_up, grad_gate)) {
    FRT_LAUNCH(k_geglu_bwd_vec, n / 8, gate, up, grad_out, grad_up, grad_gate);
  } else {
    FRT_LAUNCH(k_geglu_bwd, n, gate, up, grad_out, grad_up, grad_gate);
  }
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
enum ScratchSlot { kRowA, kRowB, kRowC, kRowD, kStatsA, kStatsB, kColParts, kScratchSlots };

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

// Column reduction over `cols` columns: partials into scratch, combined in chunk order.
template <typename Fn>
void col_reduce(const char* name, int64_t cols, const Fn& fn) {
  if (cols <= 0 || fn.chunks <= 0) return;
  float* parts = scratch(kColParts, static_cast<int64_t>(Fn::kOut) * cols * fn.chunks);
  {
    const ::flashrt_train::profile::Scope scope("op:", name, cols * fn.chunks);
    const dim3 grid(static_cast<unsigned>((cols + kColLanes - 1) / kColLanes), static_cast<unsigned>((fn.chunks + kColGroups - 1) / kColGroups));
    k_col_partials<Fn><<<grid, kColLanes * kColGroups, 0, static_cast<cudaStream_t>(::flashrt_train::compute_stream())>>>(fn, cols, parts);
    check_launch(name);
  }
  FRT_LAUNCH((k_col_combine<Fn>), cols, fn, parts);
}

// Launches k_row_reduce<Fn> over `rows` rows with fn.chunks partials of Fn::kOut values each.
template <typename Fn>
void row_reduce(const char* name, int64_t rows, const Fn& fn) {
  if (rows <= 0) return;
  const size_t shared = static_cast<size_t>(Fn::kOut) * static_cast<size_t>(fn.chunks) * sizeof(float);
  const auto allow_shared = [&](const void* kernel, auto attribute_target) {
    if (shared <= size_t{48} << 10) return;
    static std::map<const void*, bool> raised;  // one attribute call per instantiation
    if (!raised[kernel]) {
      if (cudaFuncSetAttribute(attribute_target, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(shared)) != cudaSuccess) {
        throw std::runtime_error(std::string(name) + ": reduction needs " + std::to_string(shared) + " bytes of shared memory");
      }
      raised[kernel] = true;
    }
  };
  if constexpr (Fn::kCoop) {
    if (fn.chunks * kRowLanes <= 1024) {
      const int64_t threads = (fn.chunks * kRowLanes + 31) / 32 * 32;
      const bool vec = fn.dim % kRowRun == 0 && fn.aligned();
      allow_shared(reinterpret_cast<const void*>(&k_row_reduce_coop<Fn>), k_row_reduce_coop<Fn>);
      const ::flashrt_train::profile::Scope scope("op:", name, rows * fn.chunks);
      k_row_reduce_coop<Fn><<<static_cast<unsigned>(rows), static_cast<unsigned>(threads), shared, static_cast<cudaStream_t>(::flashrt_train::compute_stream())>>>(fn, vec);
      check_launch(name);
      return;
    }
  }
  const int64_t threads = std::min<int64_t>(1024, (fn.chunks + 31) / 32 * 32);
  allow_shared(reinterpret_cast<const void*>(&k_row_reduce<Fn>), k_row_reduce<Fn>);
  const ::flashrt_train::profile::Scope scope("op:", name, rows * fn.chunks);
  k_row_reduce<Fn><<<static_cast<unsigned>(rows), static_cast<unsigned>(threads), shared, static_cast<cudaStream_t>(::flashrt_train::compute_stream())>>>(fn);
  check_launch(name);
}

template <typename TL>
SoftmaxStats softmax_stats(const TL* logits, const uint8_t* allowed, float scale, int64_t rows, int64_t q_len, int64_t heads,
                           int64_t k_len, int64_t k_pitch) {
  const int64_t chunks = kSoftmaxChunks;
  const SoftmaxStats s{scratch(kRowA, rows), scratch(kRowB, rows), scratch(kRowC, rows)};
  row_reduce("softmax.max_count", rows, SoftmaxMaxCount<TL>{chunks, k_len, k_pitch, q_len, heads, logits, allowed, scale, s.max_z, s.count});
  row_reduce("softmax.expsum", rows, SoftmaxExpSum<TL>{chunks, k_len, k_pitch, q_len, heads, logits, allowed, s.max_z, scale, s.sum});
  return s;
}

// Alignment class of softmax rows whose logits are of type TL: bf16 logits share the bf16 rows' requirement, fp32
// logits are checked as fp32 rows (the same pitch, 16-byte runs at twice the bytes).
template <typename TL>
Align logits_align(int64_t pitch, const TL* logits, std::initializer_list<const void*> bf16_rows, const void* mask) {
  const Align rows = softmax_align(pitch, bf16_rows, {}, mask);
  const Align lg = std::is_same<TL, float>::value ? softmax_align(pitch, {}, {logits}, nullptr) : softmax_align(pitch, {logits}, {}, nullptr);
  return static_cast<int>(lg) > static_cast<int>(rows) ? lg : rows;  // the narrower access width of the two
}

// The masked softmax forward, the forward keeping its fp32 probabilities, and the backward recomputing them from the
// logits, for either logit type; the public functions below instantiate them.
template <typename TL>
void masked_softmax_impl(const TL* logits, const uint8_t* allowed, uint16_t* out, float scale, int64_t batch, int64_t q_len, int64_t heads,
                         int64_t k_len, int64_t k_pitch) {
  k_pitch = k_pitch > 0 ? k_pitch : k_len;
  const int64_t rows = batch * q_len * heads;
  if (warp_softmax_fits(k_len)) {
    softmax_dispatch(k_len, logits_align(k_pitch, logits, {out}, allowed), [&](auto seg, auto al) {
      launch_softmax_warp("softmax_warp", rows, k_len, k_softmax_warp<decltype(seg)::value, decltype(al)::value, decltype(al)::value, false, TL>,
                          logits, allowed, out, static_cast<float*>(nullptr), scale, q_len, heads, k_len, k_pitch, k_pitch);
    });
    return;
  }
  const SoftmaxStats s = softmax_stats(logits, allowed, scale, rows, q_len, heads, k_len, k_pitch);
  FRT_LAUNCH(k_softmax_out<TL>, rows * k_len, logits, allowed, s.max_z, s.count, s.sum, out, scale, q_len, heads, k_len, k_pitch);
}

template <typename TL>
void masked_softmax_with_probs_impl(const TL* logits, const uint8_t* allowed, uint16_t* out, float* probs, float scale, int64_t batch,
                                    int64_t q_len, int64_t heads, int64_t k_len, int64_t k_pitch, int64_t probs_pitch) {
  k_pitch = k_pitch > 0 ? k_pitch : k_len;
  probs_pitch = probs_pitch > 0 ? probs_pitch : k_pitch;
  const int64_t rows = batch * q_len * heads;
  if (warp_softmax_fits(k_len)) {
    softmax_dispatch(k_len, logits_align(k_pitch, logits, {out}, allowed), softmax_align(probs_pitch, {}, {probs}, nullptr),
                     [&](auto seg, auto al, auto alp) {
                       launch_softmax_warp("softmax_warp_probs", rows, k_len,
                                           k_softmax_warp<decltype(seg)::value, decltype(al)::value, decltype(alp)::value, true, TL>, logits, allowed,
                                           out, probs, scale, q_len, heads, k_len, k_pitch, probs_pitch);
                     });
    return;
  }
  const SoftmaxStats s = softmax_stats(logits, allowed, scale, rows, q_len, heads, k_len, k_pitch);
  FRT_LAUNCH(k_softmax_out_probs<TL>, rows * k_len, logits, allowed, s.max_z, s.count, s.sum, out, probs, scale, q_len, heads, k_len, k_pitch,
             probs_pitch);
}

template <typename TL>
void masked_softmax_backward_impl(const TL* logits, const uint8_t* allowed, const uint16_t* grad_probs, uint16_t* grad_logits, float scale,
                                  int64_t batch, int64_t q_len, int64_t heads, int64_t k_len, int64_t k_pitch) {
  k_pitch = k_pitch > 0 ? k_pitch : k_len;
  const int64_t rows = batch * q_len * heads, chunks = kSoftmaxChunks;
  if (warp_softmax_fits(k_len)) {
    softmax_dispatch(k_len, logits_align(k_pitch, logits, {grad_probs, grad_logits}, allowed), [&](auto seg, auto al) {
      launch_softmax_warp("softmax_bwd_warp", rows, k_len,
                          k_softmax_bwd_warp<decltype(seg)::value, decltype(al)::value, decltype(al)::value, false, TL>, logits,
                          static_cast<const float*>(nullptr), allowed, grad_probs, grad_logits, scale, q_len, heads, k_len, k_pitch, k_pitch);
    });
    return;
  }
  const SoftmaxStats s = softmax_stats(logits, allowed, scale, rows, q_len, heads, k_len, k_pitch);
  float* dot = scratch(kRowD, rows);
  row_reduce("softmax.dot", rows,
             SoftmaxDot<TL>{chunks, k_len, k_pitch, q_len, heads, logits, allowed, s.max_z, s.count, s.sum, grad_probs, scale, dot});
  FRT_LAUNCH(k_softmax_bwd_out<TL>, rows * k_len, logits, allowed, s.max_z, s.count, s.sum, dot, grad_probs, grad_logits, scale, q_len, heads, k_len,
             k_pitch);
}

}  // namespace

void row_inv_rms(const uint16_t* x, float* inv, float eps, int64_t rows, int64_t dim) {
  row_reduce("row_inv_rms", rows, RowInvRms<uint16_t>{reduce_chunks(dim), dim, x, inv, eps});
}
void row_inv_rms_f32(const float* x, float* inv, float eps, int64_t rows, int64_t dim) {
  row_reduce("row_inv_rms", rows, RowInvRms<float>{reduce_chunks(dim), dim, x, inv, eps});
}

namespace {

const char* require_param_dtype(const DTensor& t, const char* what) {
  if (t.dtype != DType::BF16 && t.dtype != DType::F32) throw std::runtime_error(std::string(what) + " must be bf16 or f32");
  return what;
}

template <typename W, typename G, typename X, typename GO, typename GX>
void rms_norm_backward_impl(const X* x, const float* inv, const W* weight, const GO* grad_out, GX* grad_x, G* grad_weight,
                            int64_t rows, int64_t dim, bool accumulate) {
  col_reduce("rms_norm.dw", dim, RmsDwAccumulate<G, X, GO>{reduce_chunks(rows), rows, dim, x, inv, grad_out, grad_weight, accumulate});
  float* sum_gx = scratch(kRowA, rows);
  row_reduce("rms_norm.gx", rows, RowRmsGx<W, X, GO>{reduce_chunks(dim), dim, 0, x, weight, grad_out, sum_gx});
  FRT_LAUNCH((k_rms_bwd_dx<W, X, GO, GX>), rows * dim, x, inv, weight, grad_out, sum_gx, grad_x, int64_t{0}, dim);
}

template <typename X, typename W, typename GO, typename GX, typename G>
void layer_norm_backward_impl(const X* x, const float* mean, const float* inv, const W* weight, const GO* grad_out, GX* grad_x, G* grad_weight,
                              G* grad_bias, int64_t rows, int64_t dim, bool accumulate) {
  col_reduce("layer_norm.dw_db", dim, LnWbAccumulate<X, GO, G>{reduce_chunks(rows), rows, dim, x, mean, inv, grad_out, grad_weight, grad_bias, accumulate});
  float* sum_g = scratch(kRowA, rows);
  float* sum_gx = scratch(kRowB, rows);
  row_reduce("layer_norm.sums", rows, RowLnSums<X, W, GO>{reduce_chunks(dim), dim, x, mean, inv, weight, grad_out, sum_g, sum_gx});
  FRT_LAUNCH((k_ln_bwd_dx<X, W, GO, GX>), rows * dim, x, mean, inv, weight, grad_out, sum_g, sum_gx, grad_x, dim);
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
                            uint16_t* grad_x, uint16_t* grad_weight, int64_t rows, int64_t dim, bool accumulate) {
  rms_norm_backward_impl(x, inv, weight, grad_out, grad_x, grad_weight, rows, dim, accumulate);
}

void rms_norm_backward_bf16(const uint16_t* x, const float* inv, const DTensor& weight, const uint16_t* grad_out, uint16_t* grad_x,
                            const DTensor& grad_weight, int64_t rows, int64_t dim, bool accumulate) {
  require_param_dtype(weight, "rms_norm weight");
  if (grad_weight.dtype != weight.dtype) throw std::runtime_error("rms_norm_backward: grad_weight dtype must match the weight");
  if (weight.dtype == DType::F32) {
    rms_norm_backward_impl(x, inv, weight.as<float>(), grad_out, grad_x, grad_weight.as<float>(), rows, dim, accumulate);
  } else {
    rms_norm_backward_impl(x, inv, weight.as<uint16_t>(), grad_out, grad_x, grad_weight.as<uint16_t>(), rows, dim, accumulate);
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
  row_reduce("row_mean", rows, RowMean<uint16_t>{chunks, dim, x, mean});
  row_reduce("row_centered_inv_std", rows, RowCenteredInvStd<uint16_t>{chunks, dim, x, mean, inv, eps});
}
void row_mean_inv_std_f32(const float* x, float* mean, float* inv, float eps, int64_t rows, int64_t dim) {
  const int64_t chunks = reduce_chunks(dim);
  row_reduce("row_mean", rows, RowMean<float>{chunks, dim, x, mean});
  row_reduce("row_centered_inv_std", rows, RowCenteredInvStd<float>{chunks, dim, x, mean, inv, eps});
}

void layer_norm_backward_bf16(const uint16_t* x, const float* mean, const float* inv, const uint16_t* weight,
                              const uint16_t* grad_out, uint16_t* grad_x, uint16_t* grad_weight, uint16_t* grad_bias,
                              int64_t rows, int64_t dim, bool accumulate) {
  layer_norm_backward_impl(x, mean, inv, weight, grad_out, grad_x, grad_weight, grad_bias, rows, dim, accumulate);
}

void layer_norm_backward_f32(const float* x, const float* mean, const float* inv, const float* weight, const float* grad_out, float* grad_x,
                             float* grad_weight, float* grad_bias, int64_t rows, int64_t dim, bool accumulate) {
  layer_norm_backward_impl(x, mean, inv, weight, grad_out, grad_x, grad_weight, grad_bias, rows, dim, accumulate);
}

void rms_norm_backward_f32(const float* x, const float* inv, const float* weight, const float* grad_out, float* grad_x, float* grad_weight,
                           int64_t rows, int64_t dim, bool accumulate) {
  rms_norm_backward_impl(x, inv, weight, grad_out, grad_x, grad_weight, rows, dim, accumulate);
}

void rope_backward_bf16(const uint16_t* grad_out, const uint16_t* cos, const uint16_t* sin, uint16_t* grad_in, int64_t batch,
                        int64_t len, int64_t heads, int64_t head_dim) {
  if (head_dim % 16 == 0 && aligned_to(grad_out, 16) && aligned_to(cos, 16) && aligned_to(sin, 16) && aligned_to(grad_in, 16)) {
    FRT_LAUNCH(k_rope_bwd_vec, batch * len * heads * head_dim / 8, grad_out, cos, sin, grad_in, len, heads, head_dim);
    return;
  }
  FRT_LAUNCH(k_rope_bwd, batch * len * heads * head_dim, grad_out, cos, sin, grad_in, len, heads, head_dim);
}

void rope_backward_tokens_bf16(const uint16_t* grad_out, const uint16_t* cos, const uint16_t* sin, uint16_t* grad_in, int64_t batch, int64_t len,
                               int64_t heads, int64_t head_dim, int64_t first, int64_t count) {
  if (first < 0 || count < 0 || first + count > len) throw std::runtime_error("rope_backward_tokens_bf16: tokens outside the sequence");
  if (head_dim % 16 == 0 && aligned_to(grad_out, 16) && aligned_to(cos, 16) && aligned_to(sin, 16) && aligned_to(grad_in, 16)) {
    FRT_LAUNCH(k_rope_bwd_tokens_vec, batch * count * heads * head_dim / 8, grad_out, cos, sin, grad_in, len, heads, head_dim, first, count);
    return;
  }
  rope_backward_bf16(grad_out, cos, sin, grad_in, batch, len, heads, head_dim);  // every token: the ones asked for among them
}

void masked_softmax_backward_bf16(const uint16_t* logits, const uint8_t* allowed, const uint16_t* grad_probs,
                                  uint16_t* grad_logits, float scale, int64_t batch, int64_t q_len, int64_t heads,
                                  int64_t k_len, int64_t k_pitch) {
  masked_softmax_backward_impl(logits, allowed, grad_probs, grad_logits, scale, batch, q_len, heads, k_len, k_pitch);
}

void masked_softmax_backward_f32_logits(const float* logits, const uint8_t* allowed, const uint16_t* grad_probs, uint16_t* grad_logits,
                                        float scale, int64_t batch, int64_t q_len, int64_t heads, int64_t k_len, int64_t k_pitch) {
  masked_softmax_backward_impl(logits, allowed, grad_probs, grad_logits, scale, batch, q_len, heads, k_len, k_pitch);
}

void masked_softmax_backward_from_probs_bf16(const float* probs, const uint8_t* allowed, const uint16_t* grad_probs, uint16_t* grad_logits,
                                             float scale, int64_t batch, int64_t q_len, int64_t heads, int64_t k_len, int64_t k_pitch,
                                             int64_t probs_pitch) {
  k_pitch = k_pitch > 0 ? k_pitch : k_len;
  probs_pitch = probs_pitch > 0 ? probs_pitch : k_pitch;
  const int64_t rows = batch * q_len * heads, chunks = kSoftmaxChunks;
  if (warp_softmax_fits(k_len)) {
    softmax_dispatch(k_len, softmax_align(k_pitch, {grad_probs, grad_logits}, {}, allowed), softmax_align(probs_pitch, {}, {probs}, nullptr),
                     [&](auto seg, auto al, auto alp) {
                       launch_softmax_warp("softmax_bwd_warp_probs", rows, k_len,
                                           k_softmax_bwd_warp<decltype(seg)::value, decltype(al)::value, decltype(alp)::value, true, uint16_t>,
                                           static_cast<const uint16_t*>(nullptr), probs, allowed, grad_probs, grad_logits, scale, q_len, heads, k_len,
                                           k_pitch, probs_pitch);
                     });
    return;
  }
  float* dot = scratch(kRowD, rows);
  row_reduce("softmax.probs_dot", rows, ProbsDot{chunks, k_len, k_pitch, probs_pitch, q_len, heads, probs, allowed, grad_probs, dot});
  FRT_LAUNCH(k_softmax_bwd_from_probs, rows * k_len, probs, allowed, dot, grad_probs, grad_logits, scale, q_len, heads, k_len, k_pitch, probs_pitch);
}

void gated_residual_backward_bf16(const uint16_t* grad_out, const uint16_t* y, const uint16_t* gate, uint16_t* grad_y,
                                  uint16_t* grad_gate, int64_t batch, int64_t len, int64_t dim) {
  // gate first: grad_y may alias grad_out
  FRT_LAUNCH(k_gated_residual_bwd_gate, batch * dim, grad_out, y, grad_gate, len, dim);
  FRT_LAUNCH(k_gated_residual_bwd_y, batch * len * dim, grad_out, gate, grad_y, len, dim);
}

namespace {
template <typename T>
void sum_rows_accumulate_impl(const T* grad, T* accum, int64_t rows, int64_t cols, bool accumulate) {
  col_reduce("sum_rows_accumulate", cols, ColSumAccumulate<T>{reduce_chunks(rows), rows, cols, grad, accum, accumulate});
}
}  // namespace

void sum_rows_accumulate_bf16(const uint16_t* grad, uint16_t* accum, int64_t rows, int64_t cols, bool accumulate) {
  sum_rows_accumulate_impl(grad, accum, rows, cols, accumulate);
}

void sum_rows_accumulate(const DTensor& grad, const DTensor& accum, int64_t rows, int64_t cols, bool accumulate) {
  require_param_dtype(grad, "sum_rows_accumulate grad");
  if (accum.dtype != grad.dtype) throw std::runtime_error("sum_rows_accumulate: accum dtype must match grad");
  if (grad.dtype == DType::F32) {
    sum_rows_accumulate_impl(grad.as<float>(), accum.as<float>(), rows, cols, accumulate);
  } else {
    sum_rows_accumulate_impl(grad.as<uint16_t>(), accum.as<uint16_t>(), rows, cols, accumulate);
  }
}

void embedding_backward_accumulate_bf16(const uint16_t* grad, const int64_t* unique_ids, const int64_t* offsets,
                                        const int64_t* order, uint16_t* table_grad, const int64_t* unique_count, int64_t max_unique,
                                        int64_t dim) {
  FRT_LAUNCH(k_embedding_bwd<uint16_t>, max_unique * dim, grad, unique_ids, offsets, order, unique_count, table_grad, dim);
}

void embedding_backward_accumulate_f32(const float* grad, const int64_t* unique_ids, const int64_t* offsets, const int64_t* order,
                                       float* table_grad, const int64_t* unique_count, int64_t max_unique, int64_t dim) {
  FRT_LAUNCH(k_embedding_bwd<float>, max_unique * dim, grad, unique_ids, offsets, order, unique_count, table_grad, dim);
}

void copy_rows(void* dst, int64_t dst_pitch, const void* src, int64_t src_pitch, int64_t width, int64_t rows) {
  if (width <= 0 || rows <= 0) return;
  if (width % 16 == 0 && dst_pitch % 16 == 0 && src_pitch % 16 == 0 && aligned_to(dst, 16) && aligned_to(src, 16)) {
    FRT_LAUNCH(k_copy_rows_vec, rows * (width / 16), static_cast<const uint4*>(src), src_pitch / 16, static_cast<uint4*>(dst), dst_pitch / 16, width / 16);
    return;
  }
  FRT_LAUNCH(k_copy_rows_bytes, rows * width, static_cast<const uint8_t*>(src), src_pitch, static_cast<uint8_t*>(dst), dst_pitch, width);
}

struct ColumnPieces {
  uint16_t* dst[4];
  int64_t first[5];  // the pieces' first columns, and the total
};

__global__ void k_split_columns(const uint16_t* src, ColumnPieces pieces, int64_t n) {
  const int64_t i = FRT_INDEX();
  if (i >= n) return;
  const int64_t total = pieces.first[4], r = i / total, c = i % total;
  int p = 0;
  while (c >= pieces.first[p + 1]) ++p;
  pieces.dst[p][r * (pieces.first[p + 1] - pieces.first[p]) + (c - pieces.first[p])] = src[i];
}

// The same in 16-byte vectors (8 elements): the pieces' first columns and the total in vectors.
__global__ void k_split_columns_vec(const uint4* src, ColumnPieces pieces, int64_t n) {
  const int64_t i = FRT_INDEX();
  if (i >= n) return;
  const int64_t total = pieces.first[4], r = i / total, c = i % total;
  int p = 0;
  while (c >= pieces.first[p + 1]) ++p;
  reinterpret_cast<uint4*>(pieces.dst[p])[r * (pieces.first[p + 1] - pieces.first[p]) + (c - pieces.first[p])] = src[i];
}

void split_columns_bf16(const uint16_t* src, int64_t rows, uint16_t* const dst[4], const int64_t width[4]) {
  ColumnPieces pieces;
  pieces.first[0] = 0;
  bool vectors = aligned_to(src, 16);
  for (int i = 0; i < 4; ++i) {
    pieces.dst[i] = dst[i];
    pieces.first[i + 1] = pieces.first[i] + width[i];
    vectors = vectors && width[i] % 8 == 0 && (width[i] == 0 || aligned_to(dst[i], 16));
  }
  if (vectors) {
    for (int i = 1; i <= 4; ++i) pieces.first[i] /= 8;
    FRT_LAUNCH(k_split_columns_vec, rows * pieces.first[4], reinterpret_cast<const uint4*>(src), pieces);
    return;
  }
  FRT_LAUNCH(k_split_columns, rows * pieces.first[4], src, pieces);
}

__global__ void k_zero_row_tail(uint16_t* buf, int64_t k_len, int64_t k_pitch, int64_t n) {
  const int64_t i = FRT_INDEX();
  if (i >= n) return;
  const int64_t tail = k_pitch - k_len, r = i / tail, c = i % tail;
  buf[r * k_pitch + k_len + c] = 0;
}

void zero_row_tail_bf16(uint16_t* buf, int64_t rows, int64_t k_len, int64_t k_pitch) {
  if (k_pitch <= k_len) return;
  FRT_LAUNCH(k_zero_row_tail, rows * (k_pitch - k_len), buf, k_len, k_pitch);
}

void zero_bytes(void* dst, int64_t nbytes) {
  const int64_t vectors = reinterpret_cast<uintptr_t>(dst) % 16 == 0 ? nbytes / 16 : 0;
  FRT_LAUNCH(k_zero_vec, vectors, static_cast<uint4*>(dst));
  const int64_t rest = nbytes - vectors * 16, words = rest / 4;
  auto* tail = static_cast<uint8_t*>(dst) + vectors * 16;
  FRT_LAUNCH(k_zero_words, words, reinterpret_cast<uint32_t*>(tail));
  FRT_LAUNCH(k_zero_bytes, rest - words * 4, tail + words * 4);
}

void cast_bf16_to_f32(const uint16_t* in, float* out, int64_t n) { FRT_LAUNCH(k_cast_bf16_f32, n, in, out); }
void cast_f32_to_bf16(const float* in, uint16_t* out, int64_t n) { FRT_LAUNCH(k_cast_f32_bf16, n, in, out); }
void cast_f32_to_bf16_rows(const float* in, int64_t in_pitch, uint16_t* out, int64_t out_pitch, int64_t rows, int64_t width) {
  FRT_LAUNCH(k_cast_f32_bf16_rows, rows * width, in, in_pitch, out, out_pitch, width);
}
void add_bf16(const uint16_t* a, const uint16_t* b, uint16_t* out, int64_t n) {
  if (vectorizable<uint16_t>(n, a, b, out)) {
    FRT_LAUNCH(k_add_vec, n / 8, a, b, out);
  } else {
    FRT_LAUNCH(k_add, n, a, b, out);
  }
}
void mul_bf16(const uint16_t* a, const uint16_t* b, uint16_t* out, int64_t n) { FRT_LAUNCH(k_mul, n, a, b, out); }
void scale_bf16(const uint16_t* in, uint16_t* out, float scale, int64_t n) { FRT_LAUNCH(k_scale, n, in, out, scale); }
void gelu_tanh_bf16(const uint16_t* in, uint16_t* out, int64_t n) {
  if (n % 8 == 0 && aligned_to(in, 16) && aligned_to(out, 16)) {
    FRT_LAUNCH(k_gelu_tanh_vec, n / 8, in, out);
    return;
  }
  FRT_LAUNCH(k_gelu_tanh, n, in, out);
}
void silu_bf16(const uint16_t* in, uint16_t* out, int64_t n) { FRT_LAUNCH(k_silu<uint16_t>, n, in, out); }
void silu_mul_bf16(const uint16_t* gate, const uint16_t* up, uint16_t* out, int64_t n) { FRT_LAUNCH(k_silu_mul, n, gate, up, out); }
void silu_f32(const float* in, float* out, int64_t n) { FRT_LAUNCH(k_silu<float>, n, in, out); }

void add_broadcast_rows_bf16(const uint16_t* x, const uint16_t* table, uint16_t* out, int64_t rows, int64_t row_len,
                             int64_t dim) {
  FRT_LAUNCH(k_add_broadcast_rows<uint16_t>, rows * row_len * dim, x, table, out, row_len * dim);
}

void exp_f32(const float* in, float* out, int64_t n) { FRT_LAUNCH(k_exp_f32, n, in, out); }

void add_broadcast_rows_f32(const float* x, const float* table, float* out, int64_t rows, int64_t row_len, int64_t dim) {
  FRT_LAUNCH(k_add_broadcast_rows<float>, rows * row_len * dim, x, table, out, row_len * dim);
}
void add_broadcast_rows_bf16_f32(const uint16_t* x, const float* table, float* out, int64_t rows, int64_t row_len, int64_t dim) {
  FRT_LAUNCH(k_add_broadcast_rows_bf16_f32, rows * row_len * dim, x, table, out, row_len * dim);
}
void add_f32_bf16(const float* a, const uint16_t* b, float* out, int64_t n) { FRT_LAUNCH(k_add_f32_bf16, n, a, b, out); }
void add_bf16_rows(const uint16_t* a, const uint16_t* b, uint16_t* out, int64_t rows, int64_t width, int64_t a_stride, int64_t b_stride,
                   int64_t out_stride) {
  FRT_LAUNCH(k_add_bf16_rows, rows * width, a, b, out, width, a_stride, b_stride, out_stride);
}
void add_f32(const float* a, const float* b, float* out, int64_t n) { FRT_LAUNCH(k_add_f32, n, a, b, out); }
void add_rows_f32(float* dst, const float* rows, int64_t count, int64_t width) { FRT_LAUNCH(k_add_rows_f32, width, dst, rows, count); }
void add_bf16_into_f32(const uint16_t* src, float* dst, int64_t n, bool accumulate) { FRT_LAUNCH(k_add_bf16_into_f32, n, src, dst, accumulate); }
void scale_f32(const float* in, float* out, float scale, int64_t n) { FRT_LAUNCH(k_scale_f32, n, in, out, scale); }
void add_scaled_f32_into_bf16(const float* src, float scale, uint16_t* dst, int64_t n) { FRT_LAUNCH(k_add_scaled_f32_into_bf16, n, src, scale, dst); }
void add_scaled_f32(const float* src, float scale, float* dst, int64_t n) { FRT_LAUNCH(k_add_scaled_f32, n, src, scale, dst); }
void add_rounded_f32_into_bf16(const float* src, uint16_t* dst, int64_t n) { FRT_LAUNCH(k_add_rounded_f32_into_bf16, n, src, dst); }
void policy_step_f32(const float* x, const float* v, const float* eps, float dt, float sigma, float* out, int64_t n) {
  FRT_LAUNCH(k_policy_step_f32, n, x, v, eps, dt, sigma, out);
}
void policy_step_affine_f32(const float* x, const float* v, const float* eps, float a, float b, float sigma, float* out, int64_t n) {
  FRT_LAUNCH(k_policy_step_affine_f32, n, x, v, eps, a, b, sigma, out);
}
void masked_mean_tokens_bf16(const uint16_t* x, const uint8_t* valid, float* out, int64_t batch, int64_t tokens, int64_t dim) {
  FRT_LAUNCH(k_masked_mean_tokens, batch * dim, x, valid, out, tokens, dim);
}
void policy_step_sigma_f32(const float* x, const float* v, const float* eps, float dt, const float* sigma, float* out, int64_t n) {
  FRT_LAUNCH(k_policy_step_sigma_f32, n, x, v, eps, dt, sigma, out);
}
void cast_ranges_f32_to_bf16(const float* src, uint16_t* dst, const int64_t* begin, const int64_t* end, int64_t tasks) {
  if (tasks <= 0) return;
  const ::flashrt_train::profile::Scope scope("op:", "cast_ranges_f32_bf16", tasks);
  k_cast_ranges_f32_bf16<<<static_cast<unsigned>(tasks * kCastChunks), 256, 0, static_cast<cudaStream_t>(::flashrt_train::compute_stream())>>>(
      src, dst, begin, end, tasks);
  check_launch("cast_ranges_f32_to_bf16");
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
  if (dim % 8 == 0 && aligned_to(x, 16) && aligned_to(weight, 16) && aligned_to(out, 16)) {
    FRT_LAUNCH(k_rms_norm_from_inv_vec, rows * dim / 8, x, inv, weight, out, dim);
    return;
  }
  FRT_LAUNCH(k_rms_norm_from_inv<uint16_t>, rows * dim, x, inv, weight, out, dim);
}

void rms_norm_from_inv_f32_to_bf16(const float* x, const float* inv, const float* weight, uint16_t* out, int64_t rows, int64_t dim) {
  FRT_LAUNCH((k_rms_norm_from_inv<float, float>), rows * dim, x, inv, weight, out, dim);
}

void rms_norm_from_inv_bf16(const uint16_t* x, const float* inv, const DTensor& weight, uint16_t* out, int64_t rows, int64_t dim) {
  require_param_dtype(weight, "rms_norm weight");
  if (weight.dtype == DType::F32) {
    FRT_LAUNCH(k_rms_norm_from_inv<float>, rows * dim, x, inv, weight.as<float>(), out, dim);
  } else {
    rms_norm_from_inv_bf16(x, inv, weight.as<const uint16_t>(), out, rows, dim);  // the vector path when the shapes allow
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
  FRT_LAUNCH((k_layer_norm_from_stats<uint16_t, uint16_t>), rows * dim, x, mean, inv, weight, bias, out, dim);
}

bool row_norm_fits(int64_t dim) { return reduce_chunks(dim) * kRowLanes <= 1024; }

namespace {
// A block per row, a lane per run of kRowRun elements; shared memory: a partial per chunk.
template <typename Kernel, typename... Args>
void launch_row_norm(const char* name, Kernel kernel, int64_t rows, int64_t dim, Args... args) {
  const int64_t chunks = reduce_chunks(dim);
  const unsigned threads = static_cast<unsigned>((chunks * kRowLanes + 31) / 32 * 32);
  const size_t shared = static_cast<size_t>(chunks) * sizeof(float);
  const ::flashrt_train::profile::Scope scope("op:", name, rows * chunks);
  kernel<<<static_cast<unsigned>(rows), threads, shared, static_cast<cudaStream_t>(::flashrt_train::compute_stream())>>>(args...);
  check_launch(name);
}
}  // namespace

void rms_norm_rows_bf16(const uint16_t* x, const DTensor& weight, uint16_t* out, float* inv, float eps, int64_t rows, int64_t dim) {
  require_param_dtype(weight, "rms_norm weight");
  if (rows <= 0) return;
  if (!row_norm_fits(dim)) {  // the two launches
    row_inv_rms(x, inv, eps, rows, dim);
    rms_norm_from_inv_bf16(x, inv, weight, out, rows, dim);
    return;
  }
  const RowInvRms<uint16_t> fn{reduce_chunks(dim), dim, x, inv, eps};
  const bool vec = dim % kRowRun == 0 && aligned_to(x, 16) && aligned_to(out, 16);
  if (weight.dtype == DType::F32) {
    launch_row_norm("rms_norm_rows", k_rms_norm_rows<float>, rows, dim, fn, weight.as<const float>(), out, vec);
  } else {
    launch_row_norm("rms_norm_rows", k_rms_norm_rows<uint16_t>, rows, dim, fn, weight.as<const uint16_t>(), out, vec);
  }
}

void layer_norm_rows_bf16(const uint16_t* x, const uint16_t* weight, const uint16_t* bias, uint16_t* out, float* mean, float* inv, float eps,
                          int64_t rows, int64_t dim) {
  if (rows <= 0) return;
  if (!row_norm_fits(dim)) {  // the three launches
    row_mean_inv_std(x, mean, inv, eps, rows, dim);
    layer_norm_from_stats_bf16(x, mean, inv, weight, bias, out, rows, dim);
    return;
  }
  const int64_t chunks = reduce_chunks(dim);
  const RowMean<uint16_t> mean_fn{chunks, dim, x, mean};
  const RowCenteredInvStd<uint16_t> std_fn{chunks, dim, x, mean, inv, eps};
  const bool vec = dim % kRowRun == 0 && aligned_to(x, 16) && aligned_to(out, 16);
  launch_row_norm("layer_norm_rows", k_layer_norm_rows<uint16_t>, rows, dim, mean_fn, std_fn, weight, bias, out, vec);
}

void layer_norm_from_stats_f32_to_bf16(const float* x, const float* mean, const float* inv, const float* weight, const float* bias, uint16_t* out,
                                       int64_t rows, int64_t dim) {
  FRT_LAUNCH((k_layer_norm_from_stats<float, float>), rows * dim, x, mean, inv, weight, bias, out, dim);
}

void layer_norm_f32_to_bf16(const float* x, const float* weight, const float* bias, uint16_t* out, float eps, int64_t rows, int64_t dim) {
  float* mean = scratch(kStatsA, rows);
  float* inv = scratch(kStatsB, rows);
  row_mean_inv_std_f32(x, mean, inv, eps, rows, dim);
  layer_norm_from_stats_f32_to_bf16(x, mean, inv, weight, bias, out, rows, dim);
}

void rope_bf16(const uint16_t* x, const uint16_t* cos, const uint16_t* sin, uint16_t* out, int64_t batch, int64_t len,
               int64_t heads, int64_t head_dim) {
  if (head_dim % 16 == 0 && aligned_to(x, 16) && aligned_to(cos, 16) && aligned_to(sin, 16) && aligned_to(out, 16)) {
    FRT_LAUNCH(k_rope_vec, batch * len * heads * head_dim / 8, x, cos, sin, out, len, heads, head_dim);
    return;
  }
  FRT_LAUNCH(k_rope, batch * len * heads * head_dim, x, cos, sin, out, len, heads, head_dim);
}


void masked_softmax_bf16(const uint16_t* logits, const uint8_t* allowed, uint16_t* out, float scale, int64_t batch,
                         int64_t q_len, int64_t heads, int64_t k_len, int64_t k_pitch) {
  masked_softmax_impl(logits, allowed, out, scale, batch, q_len, heads, k_len, k_pitch);
}

void masked_softmax_f32_logits(const float* logits, const uint8_t* allowed, uint16_t* out, float scale, int64_t batch, int64_t q_len,
                               int64_t heads, int64_t k_len, int64_t k_pitch) {
  masked_softmax_impl(logits, allowed, out, scale, batch, q_len, heads, k_len, k_pitch);
}

void masked_softmax_with_probs_bf16(const uint16_t* logits, const uint8_t* allowed, uint16_t* out, float* probs, float scale, int64_t batch,
                                    int64_t q_len, int64_t heads, int64_t k_len, int64_t k_pitch, int64_t probs_pitch) {
  masked_softmax_with_probs_impl(logits, allowed, out, probs, scale, batch, q_len, heads, k_len, k_pitch, probs_pitch);
}

void masked_softmax_with_probs_f32_logits(const float* logits, const uint8_t* allowed, uint16_t* out, float* probs, float scale, int64_t batch,
                                          int64_t q_len, int64_t heads, int64_t k_len, int64_t k_pitch, int64_t probs_pitch) {
  masked_softmax_with_probs_impl(logits, allowed, out, probs, scale, batch, q_len, heads, k_len, k_pitch, probs_pitch);
}

void permute_blhd_to_bhld_bf16(const uint16_t* in, uint16_t* out, int64_t batch, int64_t len, int64_t heads,
                               int64_t head_dim) {
  if (head_dim % 8 == 0 && aligned_to(in, 16) && aligned_to(out, 16)) {
    const int64_t pieces = head_dim / 8;
    FRT_LAUNCH(k_permute_blhd_bhld_vec, batch * len * heads * pieces, reinterpret_cast<const uint4*>(in), reinterpret_cast<uint4*>(out), len,
               heads, pieces);
    return;
  }
  FRT_LAUNCH(k_permute_blhd_bhld, batch * len * heads * head_dim, in, out, len, heads, head_dim);
}

void permute_bhld_to_blhd_bf16(const uint16_t* in, uint16_t* out, int64_t batch, int64_t len, int64_t heads,
                               int64_t head_dim) {
  if (head_dim % 8 == 0 && aligned_to(in, 16) && aligned_to(out, 16)) {
    const int64_t pieces = head_dim / 8;
    FRT_LAUNCH(k_permute_bhld_blhd_vec, batch * len * heads * pieces, reinterpret_cast<const uint4*>(in), reinterpret_cast<uint4*>(out), len,
               heads, pieces);
    return;
  }
  FRT_LAUNCH(k_permute_bhld_blhd, batch * len * heads * head_dim, in, out, len, heads, head_dim);
}

void embedding_gather_bf16(const uint16_t* table, const int64_t* ids, uint16_t* out, int64_t count, int64_t dim) {
  FRT_LAUNCH(k_embedding_gather<uint16_t>, count * dim, table, ids, out, dim);
}
void embedding_gather_f32(const float* table, const int64_t* ids, float* out, int64_t count, int64_t dim) {
  FRT_LAUNCH(k_embedding_gather<float>, count * dim, table, ids, out, dim);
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

template <typename P, typename A>
void squared_error_backward_w_impl2(const P* pi, const A* actions, const float* noise, int target, const DTensor& weights, const float* count, P* grad,
                                    int64_t n) {
  if (weights.numel() != n) throw std::runtime_error("squared_error_backward: weights must match the loss elements");
  if (weights.dtype == DType::F32) {
    FRT_LAUNCH((k_squared_error_bwd_w<P, A, float>), n, pi, actions, noise, target, count, weights.as<float>(), grad);
  } else if (weights.dtype == DType::BF16) {
    FRT_LAUNCH((k_squared_error_bwd_w<P, A, uint16_t>), n, pi, actions, noise, target, count, weights.as<uint16_t>(), grad);
  } else {
    throw std::runtime_error("squared_error_backward: weights must be bf16 or f32");
  }
}

template <typename P>
void squared_error_backward_w_impl(const P* pi, const DTensor& actions, const float* noise, int target, const DTensor& weights, const float* count, P* grad,
                                   int64_t n) {
  if (actions.dtype == DType::F32) {
    squared_error_backward_w_impl2<P, float>(pi, actions.as<float>(), noise, target, weights, count, grad, n);
  } else {
    squared_error_backward_w_impl2<P, uint16_t>(pi, actions.as<uint16_t>(), noise, target, weights, count, grad, n);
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

void squared_error_backward_bf16(const uint16_t* pi, const DTensor& actions, const float* noise, Target target, const DTensor& weights,
                                 const float* count, uint16_t* grad, int64_t n) {
  squared_error_backward_w_impl(pi, actions, noise, target == Target::kActions ? 0 : 1, weights, count, grad, n);
}

void squared_error_backward(const DTensor& pi, const DTensor& actions, const float* noise, Target target, const DTensor& weights, const float* count,
                            const DTensor& grad) {
  require_param_dtype(pi, "squared_error pi");
  if (grad.dtype != pi.dtype) throw std::runtime_error("squared_error_backward: grad dtype must match pi");
  const int t = target == Target::kActions ? 0 : 1;
  if (pi.dtype == DType::F32) {
    squared_error_backward_w_impl(pi.as<float>(), actions, noise, t, weights, count, grad.as<float>(), pi.numel());
  } else {
    squared_error_backward_w_impl(pi.as<uint16_t>(), actions, noise, t, weights, count, grad.as<uint16_t>(), pi.numel());
  }
}

void loss_mask_count(const DTensor& weights, float* count) {
  cudaStream_t stream = static_cast<cudaStream_t>(compute_stream());
  if (weights.dtype == DType::F32) {
    k_loss_mask_count<float><<<1, 256, 0, stream>>>(weights.as<float>(), weights.numel(), count);
  } else if (weights.dtype == DType::BF16) {
    k_loss_mask_count<uint16_t><<<1, 256, 0, stream>>>(weights.as<uint16_t>(), weights.numel(), count);
  } else {
    throw std::runtime_error("loss_mask_count: weights must be bf16 or f32");
  }
  check_launch("loss_mask_count");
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

// ---- image history (MEM space-time SigLIP) -----------------------------------------------------------
namespace {
__global__ void k_temporal_posemb_bf16(uint16_t* out, int64_t frames, int64_t dim, int64_t n) {
  const int64_t i = FRT_INDEX();
  if (i >= n) return;
  const int64_t d = i % dim, f = i / dim, half = dim / 2;
  const int64_t j = d < half ? d : d - half;
  // the host: omega = 1 / temperature ** (arange(half) / half), angles = outer(t, omega), [sin, cos] - [sin 0, cos 0]
  const float omega = 1.0f / powf(10000.0f, static_cast<float>(j) / static_cast<float>(half));
  const float angle = static_cast<float>(f - (frames - 1)) * omega;
  out[i] = bf16_store(d < half ? sinf(angle) : cosf(angle) - 1.0f);
}
__global__ void k_add_frame_table_bf16(uint16_t* x, const uint16_t* pe, int64_t frames, int64_t tokens, int64_t dim, int64_t n) {
  const int64_t i = FRT_INDEX();
  if (i >= n) return;
  const int64_t d = i % dim, f = (i / (dim * tokens)) % frames;
  x[i] = bf16_store(bf16_load(x[i]) + bf16_load(pe[f * dim + d]));
}
// pieces of 8 bf16 (16 bytes) along the head dimension
__global__ void k_frames_to_time_major_vec(const uint4* in, uint4* out, int64_t frames, int64_t tokens, int64_t heads, int64_t pieces, int64_t n) {
  const int64_t i = FRT_INDEX();  // piece index in the [(s, t, h), f, p] output
  if (i >= n) return;
  const int64_t p = i % pieces;
  const int64_t f = (i / pieces) % frames;
  const int64_t h = (i / (pieces * frames)) % heads;
  const int64_t t = (i / (pieces * frames * heads)) % tokens;
  const int64_t s = i / (pieces * frames * heads * tokens);
  out[i] = in[(((s * frames + f) * tokens + t) * heads + h) * pieces + p];
}
__global__ void k_time_major_to_frames_vec(const uint4* in, uint4* out, int64_t frames, int64_t tokens, int64_t heads, int64_t pieces, int64_t n) {
  const int64_t i = FRT_INDEX();  // piece index in the [s, f, t, h, p] output
  if (i >= n) return;
  const int64_t p = i % pieces;
  const int64_t h = (i / pieces) % heads;
  const int64_t t = (i / (pieces * heads)) % tokens;
  const int64_t f = (i / (pieces * heads * tokens)) % frames;
  const int64_t s = i / (pieces * heads * tokens * frames);
  out[i] = in[(((s * tokens + t) * heads + h) * frames + f) * pieces + p];
}
__global__ void k_causal_mask(uint8_t* allowed, int64_t len, int64_t n) {
  const int64_t i = FRT_INDEX();
  if (i >= n) return;
  const int64_t k = i % len, q = (i / len) % len;
  allowed[i] = k <= q ? 1 : 0;
}
}  // namespace

void temporal_posemb_bf16(uint16_t* out, int64_t frames, int64_t dim) {
  if (dim % 2 != 0) throw std::runtime_error("temporal_posemb_bf16: dim must be even");
  FRT_LAUNCH(k_temporal_posemb_bf16, frames * dim, out, frames, dim);
}
void add_frame_table_bf16(uint16_t* x, const uint16_t* pe, int64_t sequences, int64_t frames, int64_t tokens, int64_t dim) {
  FRT_LAUNCH(k_add_frame_table_bf16, sequences * frames * tokens * dim, x, pe, frames, tokens, dim);
}
void frames_to_time_major_bf16(const uint16_t* in, uint16_t* out, int64_t sequences, int64_t frames, int64_t tokens, int64_t heads,
                               int64_t head_dim) {
  if (head_dim % 8 != 0 || !aligned_to(in, 16) || !aligned_to(out, 16)) throw std::runtime_error("frames_to_time_major_bf16: 16-byte head rows required");
  const int64_t pieces = head_dim / 8;
  FRT_LAUNCH(k_frames_to_time_major_vec, sequences * frames * tokens * heads * pieces, reinterpret_cast<const uint4*>(in), reinterpret_cast<uint4*>(out),
             frames, tokens, heads, pieces);
}
void time_major_to_frames_bf16(const uint16_t* in, uint16_t* out, int64_t sequences, int64_t frames, int64_t tokens, int64_t heads,
                               int64_t head_dim) {
  if (head_dim % 8 != 0 || !aligned_to(in, 16) || !aligned_to(out, 16)) throw std::runtime_error("time_major_to_frames_bf16: 16-byte head rows required");
  const int64_t pieces = head_dim / 8;
  FRT_LAUNCH(k_time_major_to_frames_vec, sequences * frames * tokens * heads * pieces, reinterpret_cast<const uint4*>(in), reinterpret_cast<uint4*>(out),
             frames, tokens, heads, pieces);
}
void causal_mask(uint8_t* allowed, int64_t batch, int64_t len) { FRT_LAUNCH(k_causal_mask, batch * len * len, allowed, len); }

// ---- the policy schedule's boundaries, fused ---------------------------------------------------------
// The elementwise work between two of the action expert's products as one launch each, for a rollout's evaluations.
// Each is the arithmetic of the kernels it stands for, element by element and in their order (gated_residual_bf16,
// row_inv_rms and ada_rms_norm_from_inv_bf16; rope_bf16 and the copies behind the prefix's keys and values), so the
// results are theirs bit for bit: tools/pi05/policy_fused_check.py compares the two forms of a rollout.
namespace {

// One block per token row, a thread per 16-byte vector of it, four threads per chunk of the row statistic (the lanes
// of k_row_reduce_coop): the gated residual x + bf16(y * gate) into `res` (y null: the row is x as it is), 1 / rms of
// that row, and its adaptive norm into `out`. The gate is the third part of `gate_mod`'s rows, in bf16 as the
// unfused form stores it.
template <typename M, typename G>
__global__ void k_policy_ada_norm(const uint16_t* x, const uint16_t* y, const G* gate_mod, uint16_t* res, const M* mod, uint16_t* out, float eps,
                                  int64_t len, int64_t dim) {
  extern __shared__ float parts[];
  const int64_t r = blockIdx.x, b = r / len;
  const int t = threadIdx.x, lane = t & 31, sub = t & (kRowLanes - 1);
  const int64_t k0 = static_cast<int64_t>(t) * kRowRun, chunks = dim / kReduceChunk;
  float v[kRowRun];
  Vec16<uint16_t>::load(x + r * dim + k0, v);
  if (y) {
    float yv[kRowRun];
    Vec16<uint16_t>::load(y + r * dim + k0, yv);
    const G* g = gate_mod + b * 3 * dim + 2 * dim + k0;
#pragma unroll
    for (int i = 0; i < kRowRun; ++i) {
      const float gated = bf16_load(bf16_store(yv[i] * bf16_load(bf16_store(load_f32(g[i])))));
      v[i] = bf16_load(bf16_store(v[i] + gated));
    }
    Vec16<uint16_t>::store(res + r * dim + k0, v);
  }
  float acc = 0.0f;
#pragma unroll
  for (int l = 0; l < kRowLanes; ++l) {
    if (l > 0) acc = __shfl_sync(0xffffffffu, acc, (lane & ~(kRowLanes - 1)) + l - 1);
    if (sub == l)
      for (int i = 0; i < kRowRun; ++i) acc = std::fma(v[i], v[i], acc);
  }
  if (sub == kRowLanes - 1) parts[t / kRowLanes] = acc;
  __syncthreads();
  if (t == 0) {
    float sum = 0.0f;
    for (int64_t c = 0; c < chunks; ++c) sum += parts[c];
    parts[chunks] = 1.0f / std::sqrt(sum / static_cast<float>(dim) + eps);
  }
  __syncthreads();
  const float inv = parts[chunks];
  const M* m = mod + b * 3 * dim;
  float o[kRowRun];
#pragma unroll
  for (int i = 0; i < kRowRun; ++i) {
    const float normed = v[i] * inv;
    o[i] = normed * (1.0f + load_f32(m[k0 + i])) + load_f32(m[dim + k0 + i]);
  }
  Vec16<uint16_t>::store(out + r * dim + k0, o);
}

// A thread per 16-byte vector of a token's projections: its heads' queries rotated into `q_rot`, its key rotated and
// its value copied into the token's row behind the prefix's (`key_pos`) in the layer's keys and values.
__global__ void k_policy_rope_keys(const uint16_t* q, const uint16_t* k, const uint16_t* v, const uint16_t* cos, const uint16_t* sin, uint16_t* q_rot,
                                   uint16_t* k_all, uint16_t* v_all, int64_t len, int64_t heads, int64_t head_dim, int64_t key_rows, int64_t key_pos,
                                   int64_t vectors) {
  const int64_t j = FRT_INDEX();
  if (j >= vectors) return;
  const int64_t per = (heads + 2) * head_dim / 8;
  const int64_t row = j / per, e = (j % per) * 8, b = row / len, l = row % len;
  const int64_t half = head_dim / 2, d = e % head_dim;
  const int64_t dst_row = (b * key_rows + key_pos + l) * head_dim;
  if (e >= (heads + 1) * head_dim) {
    *reinterpret_cast<uint4*>(v_all + dst_row + d) = *reinterpret_cast<const uint4*>(v + row * head_dim + d);
    return;
  }
  const bool key = e >= heads * head_dim;
  const uint16_t* src = key ? k + row * head_dim : q + row * heads * head_dim + (e - d);
  uint16_t* dst = key ? k_all + dst_row : q_rot + row * heads * head_dim + (e - d);
  const int64_t t = row * head_dim + d;
  float x[8], r[8], c[8], s[8];
  Vec16<uint16_t>::load(src + d, x);
  Vec16<uint16_t>::load(src + (d < half ? d + half : d - half), r);
  Vec16<uint16_t>::load(cos + t, c);
  Vec16<uint16_t>::load(sin + t, s);
  for (int i = 0; i < 8; ++i) x[i] = x[i] * c[i] + (d < half ? -r[i] : r[i]) * s[i];
  Vec16<uint16_t>::store(dst + d, x);
}

template <typename M, typename G>
void launch_policy_ada_norm(const uint16_t* x, const uint16_t* y, const G* gate_mod, uint16_t* res, const M* mod, uint16_t* out, float eps,
                            int64_t rows, int64_t len, int64_t dim) {
  const ::flashrt_train::profile::Scope scope("op:", "k_policy_ada_norm", rows * dim);
  k_policy_ada_norm<M, G><<<static_cast<unsigned>(rows), static_cast<unsigned>(dim / kRowRun),
                            static_cast<size_t>(dim / kReduceChunk + 1) * sizeof(float),
                            static_cast<cudaStream_t>(::flashrt_train::compute_stream())>>>(x, y, gate_mod, res, mod, out, eps, len, dim);
  check_launch("k_policy_ada_norm");
}

}  // namespace

bool policy_fused_fits(int64_t rows, int64_t dim, int64_t head_dim) {
  // a block of whole warps with a thread per vector of the row; a vector and its rotated partner within a half head
  return rows > 0 && rows <= kMaxGrid && dim % (32 * kRowRun) == 0 && dim / kRowRun <= 1024 && head_dim % 16 == 0;
}

void policy_ada_norm_bf16(const uint16_t* x, const uint16_t* y, const DTensor* gate_modulation, uint16_t* res, const DTensor& modulation,
                          uint16_t* out, float eps, int64_t batch, int64_t len, int64_t dim) {
  require_param_dtype(modulation, "policy_ada_norm modulation");
  const int64_t rows = batch * len;
  if (!policy_fused_fits(rows, dim, 16) || !aligned_to(x, 16) || !aligned_to(out, 16) || !aligned_to(modulation.data, 16) ||
      (y && (!gate_modulation || !res || !aligned_to(y, 16) || !aligned_to(res, 16) || !aligned_to(gate_modulation->data, 16)))) {
    throw std::runtime_error("policy_ada_norm_bf16: rows of whole 512-byte pieces at 16-byte alignment required (policy_fused_fits)");
  }
  if (y) require_param_dtype(*gate_modulation, "policy_ada_norm gate modulation");
  const bool mod_f32 = modulation.dtype == DType::F32, gate_f32 = y && gate_modulation->dtype == DType::F32;
  if (mod_f32 && (!y || gate_f32)) {
    launch_policy_ada_norm(x, y, y ? gate_modulation->as<float>() : nullptr, res, modulation.as<float>(), out, eps, rows, len, dim);
  } else if (!mod_f32 && (!y || !gate_f32)) {
    launch_policy_ada_norm(x, y, y ? gate_modulation->as<uint16_t>() : nullptr, res, modulation.as<uint16_t>(), out, eps, rows, len, dim);
  } else {
    throw std::runtime_error("policy_ada_norm_bf16: the two modulations must share a dtype");
  }
}

void policy_rope_keys_bf16(const uint16_t* q, const uint16_t* k, const uint16_t* v, const uint16_t* cos, const uint16_t* sin, uint16_t* q_rot,
                           uint16_t* k_all, uint16_t* v_all, int64_t batch, int64_t len, int64_t heads, int64_t head_dim, int64_t key_rows,
                           int64_t key_pos) {
  if (head_dim % 16 != 0 || !aligned_to(q, 16) || !aligned_to(k, 16) || !aligned_to(v, 16) || !aligned_to(cos, 16) || !aligned_to(sin, 16) ||
      !aligned_to(q_rot, 16) || !aligned_to(k_all, 16) || !aligned_to(v_all, 16)) {
    throw std::runtime_error("policy_rope_keys_bf16: 16-byte head rows required (policy_fused_fits)");
  }
  FRT_LAUNCH(k_policy_rope_keys, batch * len * (heads + 2) * head_dim / 8, q, k, v, cos, sin, q_rot, k_all, v_all, len, heads, head_dim, key_rows,
             key_pos);
}

}  // namespace flashrt_train::kernels
