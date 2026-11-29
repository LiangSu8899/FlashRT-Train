// What the kernel files of kernels.h's first families share: launch helpers, bf16 loads and stores, the row
// reduction over fixed chunks, device scratch. Included by those files and by nothing else.
#pragma once

#include "kernels/kernels.h"

#include <cuda_bf16.h>
#include <cuda_runtime_api.h>

#include "core/profile.h"
#include "targets/target.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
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

#if defined(__CUDACC__)
// fp32 operations in flush-to-zero mode, written as the instructions they are: a subnormal operand or result is a zero
// of its sign.
__device__ __forceinline__ float mul_ftz(float a, float b) {
  float r;
  asm("mul.rn.ftz.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
  return r;
}
__device__ __forceinline__ float add_ftz(float a, float b) {
  float r;
  asm("add.rn.ftz.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
  return r;
}
__device__ __forceinline__ float fma_ftz(float a, float b, float c) {
  float r;
  asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(r) : "f"(a), "f"(b), "f"(c));
  return r;
}
// The device's full-range approximate division: within two units in the last place of the quotient, not rounded to
// nearest. It is part of this form's definition, so the quotient is the device's, not a host's.
__device__ __forceinline__ float div_full_ftz(float a, float b) {
  float r;
  asm("div.full.ftz.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
  return r;
}
__device__ __forceinline__ float sub_ftz(float a, float b) {
  float r;
  asm("sub.rn.ftz.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
  return r;
}
// The device's approximate reciprocal and reciprocal square root (not rounded to nearest; each within a few units in
// the last place). Where a form is defined with them, the value is the device's, not a host's.
__device__ __forceinline__ float rcp_approx_ftz(float a) {
  float r;
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(a));
  return r;
}
__device__ __forceinline__ float rsqrt_approx_ftz(float a) {
  float r;
  asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(a));
  return r;
}
#endif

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

// The lane form of k_row_reduce_coop (target::kRowReduceLane): a lane per chunk loads the chunk's kRowLanes runs of
// kRowRun elements (16-byte vectors where vec) and applies Fn::step to all of them in element order, the arithmetic the
// cooperative form passes through four lanes, without the hand-overs. lane_load and lane_steps are a lane's two halves.
template <typename Fn>
__device__ __forceinline__ void lane_load(const Fn& fn, int64_t r, int64_t c, bool vec, float (&in)[kRowLanes][Fn::kIn][kRowRun], int (&n)[kRowLanes]) {
#pragma unroll
  for (int q = 0; q < kRowLanes; ++q) {
    const int64_t k0 = c * kReduceChunk + q * kRowRun;
    const int64_t left = c < fn.chunks ? fn.dim - k0 : 0;
    n[q] = left <= 0 ? 0 : (left < kRowRun ? static_cast<int>(left) : kRowRun);
    fn.run(r, k0, n[q], vec, in[q]);
  }
}

template <typename Fn>
__device__ __forceinline__ void lane_steps(const Fn& fn, int64_t r, int64_t c, const float (&in)[kRowLanes][Fn::kIn][kRowRun], const int (&n)[kRowLanes],
                                           float* acc) {
#pragma unroll
  for (int q = 0; q < kRowLanes; ++q) {
    const int64_t k0 = c * kReduceChunk + q * kRowRun;
    if (n[q] == kRowRun) {
#pragma unroll
      for (int i = 0; i < kRowRun; ++i) fn.step(r, k0 + i, in[q], i, acc);
    } else {
      for (int i = 0; i < n[q]; ++i) fn.step(r, k0 + i, in[q], i, acc);
    }
  }
}

template <typename Fn>
__global__ void k_row_reduce_lane(Fn fn, bool vec) {
  extern __shared__ float parts[];
  const int64_t r = blockIdx.x;
  for (int64_t c = threadIdx.x; c < fn.chunks; c += blockDim.x) {
    float in[kRowLanes][Fn::kIn][kRowRun];
    int n[kRowLanes];
    lane_load(fn, r, c, vec, in, n);
    float acc[Fn::kOut];
    for (int o = 0; o < Fn::kOut; ++o) acc[o] = 0.0f;
    lane_steps(fn, r, c, in, n, acc);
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

bool aligned_to(const void* p, size_t a) { return p == nullptr || reinterpret_cast<uintptr_t>(p) % a == 0; }

// A speed setting of the target (targets/<target>/target.h): its default, or the environment variable naming one of
// the two values. Read once per process by the setting's own function below.
inline bool target_setting(const char* variable, bool fallback, const char* on, const char* off) {
  const char* env = std::getenv(variable);
  if (!env) return fallback;
  if (std::strcmp(env, on) == 0) return true;
  if (std::strcmp(env, off) == 0) return false;
  throw std::runtime_error(std::string(variable) + " must be " + on + " or " + off);
}

// The normalizations' elementwise halves 8 elements a thread where the shapes allow (FRT_TRAIN_NORM_VECTORS=8|1).
inline bool norm_vectors_setting() {
  static const bool on = target_setting("FRT_TRAIN_NORM_VECTORS", target::kNormVectors, "8", "1");
  return on;
}

// The cooperative row reductions a lane per chunk (k_row_reduce_lane; FRT_TRAIN_ROW_REDUCE=lane|coop).
inline bool row_reduce_lane_setting() {
  static const bool on = target_setting("FRT_TRAIN_ROW_REDUCE", target::kRowReduceLane, "lane", "coop");
  return on;
}

// A row normalization's statistics and apply in one launch, or the statistics' launch and the apply's
// (FRT_TRAIN_ROW_NORM=one|two).
inline bool row_norm_one_launch_setting() {
  static const bool on = target_setting("FRT_TRAIN_ROW_NORM", target::kRowNormOneLaunch, "one", "two");
  return on;
}

// The tree-ordered row sums a warp per row instead of a block (FRT_TRAIN_TREE_ROWS=warp|block).
inline bool tree_row_warp_setting() {
  static const bool on = target_setting("FRT_TRAIN_TREE_ROWS", target::kTreeRowWarp, "warp", "block");
  return on;
}

inline bool col_combine_block_setting() {
  static const bool on = target_setting("FRT_TRAIN_COL_COMBINE", target::kColCombineBlock, "block", "thread");
  return on;
}

}  // namespace

// Grow-only device scratch for reduction intermediates. Leaked on purpose so static destruction never races CUDA
// runtime teardown; growth frees through cudaFree, which synchronizes, so queued kernels never see a freed buffer.
enum ScratchSlot { kRowA, kRowB, kRowC, kRowD, kStatsA, kStatsB, kColParts, kScratchSlots };

inline float* scratch(ScratchSlot slot, int64_t count) {
  static DeviceBuffer* buffers = new DeviceBuffer[kScratchSlots];
  const size_t bytes = static_cast<size_t>(count > 0 ? count : 1) * sizeof(float);
  if (buffers[slot].nbytes() < bytes) buffers[slot] = DeviceBuffer(bytes);
  return static_cast<float*>(buffers[slot].data());
}

namespace {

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
    if (row_reduce_lane_setting()) {
      const int64_t threads = std::min<int64_t>(1024, (fn.chunks + 31) / 32 * 32);
      const bool vec = fn.dim % kRowRun == 0 && fn.aligned();
      allow_shared(reinterpret_cast<const void*>(&k_row_reduce_lane<Fn>), k_row_reduce_lane<Fn>);
      const ::flashrt_train::profile::Scope scope("op:", name, rows * fn.chunks);
      k_row_reduce_lane<Fn><<<static_cast<unsigned>(rows), static_cast<unsigned>(threads), shared, static_cast<cudaStream_t>(::flashrt_train::compute_stream())>>>(fn, vec);
      check_launch(name);
      return;
    }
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

const char* require_param_dtype(const DTensor& t, const char* what) {
  if (t.dtype != DType::BF16 && t.dtype != DType::F32) throw std::runtime_error(std::string(what) + " must be bf16 or f32");
  return what;
}

}  // namespace
}  // namespace flashrt_train::kernels
