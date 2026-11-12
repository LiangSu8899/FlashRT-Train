// The fused SigLIP attention forward with fp32 scores on Hopper tensor cores (wgmma through CuTe's SM90 GMMA atoms).
//
// It computes what k_vision_attention_fwd<true> (kernels/vision_attention.cu) computes, operation for operation, so
// its outputs are the same bits: an fp32 accumulation over K by wgmma is the same as by mma.sync m16n8k16 when the
// k-steps run in the same order, and a wgmma accumulator holds, per thread, the elements an m16n8 fragment holds
// (rows g and g + 8 of the warp's 16, columns 8 j + 2 t and + 1). So, per row, pass 1 updates m and l per 32-key
// chunk in key order (the chunk's max and sum of exp(z - m) over the thread's elements in tile order, then over the
// quad), l = l * exp(m_old - m_new) + chunk sum rounded as two operations, and pass 2 forms
// p = bf16(exp(fma(s, scale, -m)) / l) (the shared kernel's contraction) and out = P V over 16-key steps in key order.
//
// One CTA per (batch * head, 128 query rows), two warpgroups of 64 rows; q, k and v of the head whole in shared
// memory (head columns padded to 80 with zeros); scores in 64-key chunks (wgmma 64x64x16), so a thread holds 32 of
// them, and each chunk's P V (wgmma 64x80x16 with P from registers) is issued before the next chunk's scores.
#include "kernels/vision_attention/cuda_sm90/vision_attention_forward_bf16_cuda_sm90.h"

#include <cuda_runtime_api.h>

#include <cstdint>
#include <stdexcept>
#include <string>

#include "core/cuda_buffer.h"
#include "core/profile.h"
#include "core/tensor.h"
#include "cute/arch/mma_sm90.hpp"
#include "cute/atom/mma_atom.hpp"
#include "cute/tensor.hpp"
#include "cutlass/arch/barrier.h"

namespace flashrt_train::kernels::cuda_sm90 {
namespace wgmma_attention {

using namespace cute;
using bf16 = cute::bfloat16_t;

constexpr int kT = 256, kHD = 72, kDP = 80, kRows = 128, kThreads = 256, kChunk = 64, kNChunks = kT / kChunk;
constexpr float kLowest = -3.4028235e38f;

using SmemQ = decltype(tile_to_shape(GMMA::Layout_K_SW32_Atom<bf16>{}, Shape<Int<kRows>, Int<kDP>>{}));
using SmemK = decltype(tile_to_shape(GMMA::Layout_K_SW32_Atom<bf16>{}, Shape<Int<kT>, Int<kDP>>{}));
using SmemV = decltype(tile_to_shape(GMMA::Layout_MN_SW32_Atom<bf16>{}, Shape<Int<kDP>, Int<kT>>{}));  // (dims, keys)
using MmaS = decltype(make_tiled_mma(SM90::GMMA::MMA_64x64x16_F32BF16BF16_SS<GMMA::Major::K, GMMA::Major::K>{}, Layout<Shape<_2, _1, _1>>{}));
using MmaO = decltype(make_tiled_mma(SM90::GMMA::MMA_64x80x16_F32BF16BF16_RS<GMMA::Major::K, GMMA::Major::MN>{}, Layout<Shape<_2, _1, _1>>{}));

struct Smem {
  alignas(128) bf16 q[cosize_v<SmemQ>];
  alignas(128) bf16 k[cosize_v<SmemK>];
  alignas(128) bf16 v[cosize_v<SmemV>];
};

__device__ __forceinline__ float quad_max(float v) {
  v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
  return fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
}
__device__ __forceinline__ float quad_sum(float v) {
  v += __shfl_xor_sync(0xffffffffu, v, 1);
  return v + __shfl_xor_sync(0xffffffffu, v, 2);
}
__device__ __forceinline__ void cp16(void* smem, const void* gmem) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(static_cast<uint32_t>(__cvta_generic_to_shared(smem))), "l"(gmem));
}

template <bool kStats>
__global__ void __launch_bounds__(kThreads, 2) k_vision_attention_fwd_wgmma(const bf16* __restrict__ q, const bf16* __restrict__ k, const bf16* __restrict__ v,
                                                      bf16* __restrict__ out, float* __restrict__ row_m, float* __restrict__ row_l, float scale,
                                                      int64_t heads, int64_t row_stride) {
  extern __shared__ __align__(128) uint8_t raw[];
  Smem& sm = *reinterpret_cast<Smem*>(raw);
  const int tid = threadIdx.x;
  const int64_t bh = blockIdx.y, b = bh / heads, h = bh % heads;
  const int q0 = blockIdx.x * kRows;
  const int64_t head_off = b * kT * row_stride + h * kHD;
  Tensor sQ = make_tensor(make_smem_ptr(sm.q), SmemQ{});
  Tensor sK = make_tensor(make_smem_ptr(sm.k), SmemK{});
  Tensor sV = make_tensor(make_smem_ptr(sm.v), SmemV{});
  // 16-byte granules (8 head columns) by cp.async; granule 9 (columns 72..79) is zero
  for (int r = tid; r < kRows; r += kThreads) *reinterpret_cast<uint4*>(&sQ(r, int{kHD})) = make_uint4(0, 0, 0, 0);
  for (int r = tid; r < kT; r += kThreads) {
    *reinterpret_cast<uint4*>(&sK(r, int{kHD})) = make_uint4(0, 0, 0, 0);
    *reinterpret_cast<uint4*>(&sV(int{kHD}, r)) = make_uint4(0, 0, 0, 0);
  }
  for (int i = tid; i < kRows * 9; i += kThreads) {
    const int r = i / 9, c = i % 9;
    cp16(&sQ(r, 8 * c), q + head_off + (q0 + r) * row_stride + 8 * c);
  }
  for (int i = tid; i < kT * 9; i += kThreads) {
    const int r = i / 9, c = i % 9;
    cp16(&sK(r, 8 * c), k + head_off + r * row_stride + 8 * c);
    cp16(&sV(8 * c, r), v + head_off + r * row_stride + 8 * c);
  }
  asm volatile("cp.async.wait_all;\n" ::);
  cutlass::arch::fence_view_async_shared();
  __syncthreads();
  Tensor sKc = local_tile(sK, Shape<Int<kChunk>, Int<kDP>>{}, make_coord(_, 0));  // (64, 80, chunks)

  MmaS mma_s;
  auto thr_s = mma_s.get_thread_slice(tid);
  Tensor tSrQ = thr_s.partition_fragment_A(sQ);
  Tensor tSrS = partition_fragment_C(mma_s, Shape<Int<kRows>, Int<kChunk>>{});  // ((2,2,8),1,1): (column, row half, tile)
  const auto scores = [&](int c) {
    Tensor tSrK = thr_s.partition_fragment_B(sKc(_, _, c));
    clear(tSrS);
    mma_s.accumulate_ = GMMA::ScaleOut::One;
    warpgroup_fence_operand(tSrS);
    warpgroup_arrive();
    CUTE_UNROLL
    for (int kb = 0; kb < size<2>(tSrQ); ++kb) gemm(mma_s, tSrQ(_, _, kb), tSrK(_, _, kb), tSrS);
    warpgroup_commit_batch();
  };
  const auto s_at = [&](int c, int r, int j) -> float { return tSrS(make_coord(make_coord(c, r, j), 0, 0)); };
  const auto z_at = [&](int c, int r, int j) -> float { return __fmul_rn(s_at(c, r, j), scale); };
  const int warp = (tid & 127) >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3, wg = tid >> 7;
  const int64_t row_lo = bh * kT + q0 + wg * 64 + warp * 16 + g, row_hi = row_lo + 8;
  float m_lo = kLowest, m_hi = kLowest, l_lo = 0.0f, l_hi = 0.0f;
  if constexpr (kStats) {
    m_lo = row_m[row_lo];
    l_lo = row_l[row_lo];
    m_hi = row_m[row_hi];
    l_hi = row_l[row_hi];
  } else {
    for (int c = 0; c < kNChunks; ++c) {
      scores(c);
      warpgroup_wait<0>();
      warpgroup_fence_operand(tSrS);
      CUTE_UNROLL
      for (int half = 0; half < 2; ++half) {
        float cm_lo = kLowest, cm_hi = kLowest;
        CUTE_UNROLL
        for (int n = 0; n < 4; ++n) {
          const int j = 4 * half + n;
          cm_lo = fmaxf(cm_lo, fmaxf(z_at(0, 0, j), z_at(1, 0, j)));
          cm_hi = fmaxf(cm_hi, fmaxf(z_at(0, 1, j), z_at(1, 1, j)));
        }
        const float mn_lo = fmaxf(m_lo, quad_max(cm_lo)), mn_hi = fmaxf(m_hi, quad_max(cm_hi));
        float part_lo = 0.0f, part_hi = 0.0f;
        CUTE_UNROLL
        for (int n = 0; n < 4; ++n) {
          const int j = 4 * half + n;
          part_lo += expf(z_at(0, 0, j) - mn_lo) + expf(z_at(1, 0, j) - mn_lo);
          part_hi += expf(z_at(0, 1, j) - mn_hi) + expf(z_at(1, 1, j) - mn_hi);
        }
        const bool first = c == 0 && half == 0;
        l_lo = __fadd_rn(first ? 0.0f : __fmul_rn(l_lo, expf(m_lo - mn_lo)), quad_sum(part_lo));
        l_hi = __fadd_rn(first ? 0.0f : __fmul_rn(l_hi, expf(m_hi - mn_hi)), quad_sum(part_hi));
        m_lo = mn_lo;
        m_hi = mn_hi;
      }
    }
    if (t == 0) {
      row_m[row_lo] = m_lo;
      row_l[row_lo] = l_lo;
      row_m[row_hi] = m_hi;
      row_l[row_hi] = l_hi;
    }
  }
  // P as the A operand of P V: A element (c, r, kk) of the chunk's k-block kb is score element (c, r, 2 kb + kk)
  MmaO mma_o;
  auto thr_o = mma_o.get_thread_slice(tid);
  Tensor tOrV = thr_o.partition_fragment_B(sV);  // (.., 1, 16 k-blocks)
  Tensor tOrO = partition_fragment_C(mma_o, Shape<Int<kRows>, Int<kDP>>{});
  Tensor tOrP = make_tensor<bf16>(partition_shape_A(mma_o, Shape<Int<kRows>, Int<kChunk>>{}));  // ((2,2,2),1,4)
  clear(tOrO);
  mma_o.accumulate_ = GMMA::ScaleOut::One;
  for (int c = 0; c < kNChunks; ++c) {
    scores(c);
    warpgroup_wait<0>();  // also retires the previous chunk's P V, which reads tOrP
    warpgroup_fence_operand(tSrS);
    CUTE_UNROLL
    for (int kb = 0; kb < kChunk / 16; ++kb)
      CUTE_UNROLL
      for (int kk = 0; kk < 2; ++kk)
        CUTE_UNROLL
        for (int r = 0; r < 2; ++r)
          CUTE_UNROLL
          for (int cq = 0; cq < 2; ++cq) {
            const float m = r ? m_hi : m_lo, l = r ? l_hi : l_lo;
            tOrP(make_coord(make_coord(cq, r, kk), 0, kb)) = bf16(expf(__fmaf_rn(s_at(cq, r, 2 * kb + kk), scale, -m)) / l);
          }
    warpgroup_fence_operand(tOrO);
    warpgroup_arrive();
    CUTE_UNROLL
    for (int kb = 0; kb < kChunk / 16; ++kb) gemm(mma_o, tOrP(_, _, kb), tOrV(_, _, c * (kChunk / 16) + kb), tOrO);
    warpgroup_commit_batch();
  }
  warpgroup_wait<0>();
  warpgroup_fence_operand(tOrO);
  const int64_t orow = q0 + wg * 64 + warp * 16 + g;
  CUTE_UNROLL
  for (int j = 0; j < kHD / 8; ++j) {
    const int col = 8 * j + 2 * t;
    CUTE_UNROLL
    for (int r = 0; r < 2; ++r) {
      const __nv_bfloat162 pair = __floats2bfloat162_rn(tOrO(make_coord(make_coord(0, r, j), 0, 0)), tOrO(make_coord(make_coord(1, r, j), 0, 0)));
      *reinterpret_cast<__nv_bfloat162*>(out + head_off + (orow + 8 * r) * row_stride + col) = pair;
    }
  }
}

template <bool kStats>
void launch(const uint16_t* q, const uint16_t* k, const uint16_t* v, uint16_t* out, float* row_m, float* row_l, float scale, int64_t batch,
            int64_t heads, int64_t row_stride, cudaStream_t stream) {
  static const bool attribute = [] {
    return cudaFuncSetAttribute(k_vision_attention_fwd_wgmma<kStats>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(sizeof(Smem))) == cudaSuccess;
  }();
  if (!attribute) throw std::runtime_error("cuda_sm90::vision_attention_forward_bf16: shared memory attribute");
  const dim3 grid(kT / kRows, static_cast<unsigned>(batch * heads));
  k_vision_attention_fwd_wgmma<kStats><<<grid, kThreads, sizeof(Smem), stream>>>(reinterpret_cast<const bf16*>(q), reinterpret_cast<const bf16*>(k),
                                                         reinterpret_cast<const bf16*>(v), reinterpret_cast<bf16*>(out), row_m, row_l, scale, heads,
                                                         row_stride);
}

}  // namespace wgmma_attention

bool vision_attention_forward_bf16(const uint16_t* q, const uint16_t* k, const uint16_t* v, uint16_t* out, float* row_m, float* row_l, float scale,
                                    int64_t batch, int64_t tokens, int64_t heads, int64_t head_dim, int64_t row_stride, bool stats_given) {
  namespace w = wgmma_attention;
  const auto aligned = [](const void* p) { return (reinterpret_cast<uintptr_t>(p) & 15u) == 0; };
  if (tokens != w::kT || head_dim != w::kHD || row_stride % 8 != 0 || !aligned(q) || !aligned(k) || !aligned(v) || !aligned(out)) return false;
  if (batch <= 0) return true;
  const ::flashrt_train::profile::Scope scope("op:", "vision_attention_fwd", batch * heads * tokens * tokens);
  const auto stream = static_cast<cudaStream_t>(::flashrt_train::compute_stream());
  if (stats_given) {
    w::launch<true>(q, k, v, out, row_m, row_l, scale, batch, heads, row_stride, stream);
  } else {
    w::launch<false>(q, k, v, out, row_m, row_l, scale, batch, heads, row_stride, stream);
  }
  const cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) throw std::runtime_error(std::string("cuda_sm90::vision_attention_forward_bf16: ") + cudaGetErrorString(err));
  return true;
}

}  // namespace flashrt_train::kernels::cuda_sm90
