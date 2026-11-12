// Fused attention of the SigLIP tower (256 tokens, 16 heads of 72, no mask), forward and backward, on the token-major
// rows the projections write ([batch, 256, heads * 72]; the out projection reads the same layout): no head permutes,
// no [batch * heads, 256, 256] logits or probabilities in memory.
//
// Arithmetic (the rounding points of the GEMM + masked softmax + GEMM path it replaces, see masked_softmax_bf16):
//   s = fp32 dot(q_i, k_j) (tensor cores), logit = bf16(s), z = bf16(logit * scale); m = max z over the row,
//   l = sum of exp(z - m); p = bf16(exp(z - m) / l); out = bf16(sum_j p_ij v_j) with fp32 accumulation.
// Backward: dp_ij = bf16(dot(d_out_i, v_j)); dot_i = sum_j p_ij dp_ij (p in fp32); g_ij = bf16(bf16(p_ij (dp_ij -
//   dot_i)) * scale); d_q_i = bf16(sum_j g_ij k_j); d_k_j = bf16(sum_i g_ij q_i); d_v_j = bf16(sum_i bf16(p_ij) d_out_i).
// z is a bf16 value, so a query tile keeps its whole row of z in registers (two passes, exact max and sum as the
// softmax kernel, in a different fp32 summation order); the probabilities become the A fragments of the P V products
// straight from the accumulators. Only the fp32 accumulation orders (tensor-core dots, the row sums) differ from the
// replaced path.
//
// Forward: one block per (batch * head, 128 query rows), 8 warps of 16 rows, K and V streamed through shared memory in
// 32-key tiles (cp.async double buffering) so three blocks share an SM. Pass 1 computes z tile by tile and the row's
// max and sum with the running-maximum rescale (l = l exp(m_old - m_new) + tile sum: fp32 rounding the two-pass
// reference does not have, of the size of a summation-order change); pass 2 recomputes z (tensor cores are cheap here,
// the exponentials are the cost), forms p and accumulates P V. It keeps m and l per row (fp32 [batch * heads * 256]).
// Backward: pass 1, one block per (batch * head, 128 query rows): tile by tile recomputes z and p from the kept m, l
// and dp = bf16(d_out v^T) for dot_i, then again for g and d_q = g k; keeps dot_i per row. Pass 2, one block per
// (batch * head, 64 keys): over four 64-query tiles recomputes z, p, dp and g for its keys (the same products in the same
// order: the same values; no row reductions are needed since m, l and dot are kept) into transposed shared-memory
// tiles and accumulates d_k = g^T q (warps 0-3) and d_v = bf16(p)^T d_out (warps 4-7). No atomics: every sum runs in a
// fixed order.
#include "kernels/kernels.h"

#include <cuda_bf16.h>
#include <cuda_runtime_api.h>

#include <cstdint>
#include <stdexcept>
#include <set>
#include <string>
#include <type_traits>

#include "core/profile.h"

namespace flashrt_train {
namespace kernels {
namespace {

constexpr int kTokens = 256;     // SigLIP so400m at 224 x 224 with 14 x 14 patches
constexpr int kHeadDim = 72;
constexpr int kDimPad = 80;      // head columns padded to a multiple of 16 (the last 8 are zero in shared memory)
constexpr int kDimStride = 88;   // shared-memory row stride of [rows, dims] tiles: 176 bytes, 11 chunks (conflict-free ldmatrix)
constexpr int kQRows = 128;      // query rows per block (8 warps x 16)
constexpr int kKeyTile = 64;     // keys per backward pass-2 block
constexpr int kKvRows = 64;      // query rows per pass-2 tile
constexpr int kKeyStride = 72;   // shared-memory row stride of the [queries, 64 keys] g / p tiles: 144 bytes, 9 chunks
constexpr int kWarps = 8;
constexpr int kThreads = 32 * kWarps;
constexpr int kDimTiles = kDimPad / 8;       // n8-tiles over the head columns
constexpr int kDimSteps = kDimPad / 16;      // k-steps over the head columns
constexpr int kKeyChunk = 32;                // keys per streamed K / V tile and S / dP register chunk
constexpr int kChunks = kTokens / kKeyChunk;
constexpr int kChunkTiles = kKeyChunk / 8;   // n8-tiles of a chunk
constexpr float kLowest = -3.4028235e38f;

__device__ __forceinline__ uint32_t smem_addr(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }

__device__ __forceinline__ void cp_async_16(void* smem, const void* gmem, bool valid) {
  const int src_size = valid ? 16 : 0;  // src_size 0 fills the 16 bytes with zeros without reading
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(smem_addr(smem)), "l"(gmem), "r"(src_size));
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::); }
__device__ __forceinline__ void cp_async_wait_all() { asm volatile("cp.async.wait_group 0;\n" ::); }
__device__ __forceinline__ void cp_async_wait_one() { asm volatile("cp.async.wait_group 1;\n" ::); }  // all but the newest group
constexpr int kStages = 3;  // K / V tiles in flight: one computed, two loading; one barrier per tile

__device__ __forceinline__ void ldmatrix_x4(uint32_t (&r)[4], const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(smem_addr(p)));
}
__device__ __forceinline__ void ldmatrix_x4_trans(uint32_t (&r)[4], const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(smem_addr(p)));
}

// D = A (16x16 bf16, row) * B (16x8 bf16, col) + D, fp32.
__device__ __forceinline__ void mma_bf16(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ float bf16_round(float v) { return __bfloat162float(__float2bfloat16_rn(v)); }
__device__ __forceinline__ uint32_t pack_bf16x2(float lo, float hi) {
  const uint16_t a = __bfloat16_as_ushort(__float2bfloat16_rn(lo)), b = __bfloat16_as_ushort(__float2bfloat16_rn(hi));
  return static_cast<uint32_t>(a) | (static_cast<uint32_t>(b) << 16);
}
__device__ __forceinline__ float lo_bf16(uint32_t v) { return __bfloat162float(__ushort_as_bfloat16(static_cast<uint16_t>(v & 0xffffu))); }
__device__ __forceinline__ float hi_bf16(uint32_t v) { return __bfloat162float(__ushort_as_bfloat16(static_cast<uint16_t>(v >> 16))); }

// Queues `rows` head rows (token row0.. of one head, 72 columns + 8 zero columns) of a token-major matrix into a
// [rows, kDimStride] shared tile. gmem points at the head's column of token 0; row_stride in elements.
template <int kRows>
__device__ __forceinline__ void load_head_rows_async(uint16_t* smem, const uint16_t* gmem, int64_t row0, int64_t row_stride) {
  constexpr int kChunksPerRow = kDimPad / 8;  // 10 chunks of 16 bytes: 9 of data, one of zeros
  for (int c = threadIdx.x; c < kRows * kChunksPerRow; c += kThreads) {
    const int r = c / kChunksPerRow, piece = c % kChunksPerRow;
    const bool valid = piece < kHeadDim / 8;
    const uint16_t* src = gmem + (row0 + r) * row_stride + (valid ? piece * 8 : 0);
    cp_async_16(smem + r * kDimStride + piece * 8, src, valid);
  }
}

// A fragment addresses of a [rows, kDimStride] tile: this warp's 16 rows, the k-step's 16 columns.
__device__ __forceinline__ const uint16_t* a_frag_ptr(const uint16_t* tile, int row0, int lane) {
  return tile + (row0 + (lane & 15)) * kDimStride + (lane >> 4) * 8;
}
// B fragments (two n8-tiles) of a tile stored [n, k] (k contiguous): n0.. n0 + 15 rows, the k-step's 16 columns.
__device__ __forceinline__ const uint16_t* b_frag_ptr_nk(const uint16_t* tile, int n0, int stride, int lane) {
  return tile + (n0 + (lane & 7) + ((lane >> 4) << 3)) * stride + ((lane >> 3) & 1) * 8;
}
// B fragments (two n8-tiles) of a tile stored [k, n] (n contiguous), loaded transposed: k0.. k0 + 15 rows, n0.. n0 + 15.
__device__ __forceinline__ const uint16_t* b_frag_ptr_kn(const uint16_t* tile, int k0, int n0, int stride, int lane) {
  return tile + (k0 + (lane & 7) + ((lane >> 3) & 1) * 8) * stride + n0 + (lane >> 4) * 8;
}

// S chunk [16 rows of this warp, 8 kTiles keys] = Q K^T (or dP = dO V^T) against a [keys, dims] tile starting at key0.
template <int kTiles>
__device__ __forceinline__ void qk_chunk(float (&s)[kTiles][4], const uint16_t* q_tile, int warp_row0, const uint16_t* k_tile, int key0, int lane) {
#pragma unroll
  for (int n = 0; n < kTiles; ++n)
#pragma unroll
    for (int i = 0; i < 4; ++i) s[n][i] = 0.0f;
  const uint16_t* a_base = a_frag_ptr(q_tile, warp_row0, lane);
#pragma unroll
  for (int kk = 0; kk < kDimSteps; ++kk) {
    uint32_t a[4];
    ldmatrix_x4(a, a_base + kk * 16);
#pragma unroll
    for (int n2 = 0; n2 < kTiles / 2; ++n2) {
      uint32_t b[4];
      ldmatrix_x4(b, b_frag_ptr_nk(k_tile, key0 + n2 * 16, kDimStride, lane) + kk * 16);
      mma_bf16(s[2 * n2], a, b[0], b[1]);
      mma_bf16(s[2 * n2 + 1], a, b[2], b[3]);
    }
  }
}

// Row-wise reductions over the 4 lanes that share a row of a C fragment.
__device__ __forceinline__ float quad_max(float v) {
  v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
  return fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
}
__device__ __forceinline__ float quad_sum(float v) {
  v += __shfl_xor_sync(0xffffffffu, v, 1);
  return v + __shfl_xor_sync(0xffffffffu, v, 2);
}

// out[16 rows, 80 dims] += P (A fragments from the probability chunk) V (tile [keys, dims] starting at key0, transposed
// loads). a_of(n2, i) gives the packed bf16x2 A register i of the k-step over keys 16 n2.. 16 n2 + 15 of the chunk.
template <int kTiles, typename AFn>
__device__ __forceinline__ void pv_chunk(float (&o)[kDimTiles][4], AFn a_of, const uint16_t* v_tile, int key0, int lane) {
#pragma unroll
  for (int n2 = 0; n2 < kTiles / 2; ++n2) {
    uint32_t a[4] = {a_of(n2, 0), a_of(n2, 1), a_of(n2, 2), a_of(n2, 3)};
#pragma unroll
    for (int d2 = 0; d2 < kDimTiles / 2; ++d2) {
      uint32_t b[4];
      ldmatrix_x4_trans(b, b_frag_ptr_kn(v_tile, key0 + n2 * 16, d2 * 16, kDimStride, lane));
      mma_bf16(o[2 * d2], a, b[0], b[1]);
      mma_bf16(o[2 * d2 + 1], a, b[2], b[3]);
    }
  }
}

// Stores a warp's [16 rows, 72 dims] fp32 accumulators as bf16 into token-major head rows.
__device__ __forceinline__ void store_rows(const float (&o)[kDimTiles][4], uint16_t* out, int64_t row0, int64_t row_stride, int lane) {
  const int g = lane >> 2, t = lane & 3;
#pragma unroll
  for (int n = 0; n < kDimTiles; ++n) {
    const int col = n * 8 + 2 * t;
    if (col >= kHeadDim) continue;
    *reinterpret_cast<uint32_t*>(out + (row0 + g) * row_stride + col) = pack_bf16x2(o[n][0], o[n][1]);
    *reinterpret_cast<uint32_t*>(out + (row0 + g + 8) * row_stride + col) = pack_bf16x2(o[n][2], o[n][3]);
  }
}

struct FwdSmem {
  uint16_t q[kQRows * kDimStride];
  uint16_t k[kStages][kKeyChunk * kDimStride];
  uint16_t v[kStages][kKeyChunk * kDimStride];
};

// Waits for tile c of a kStages-deep cp.async stream (tiles c + 1 and c + 2 may stay in flight) and makes it visible to
// the block; after it every warp is also done with tile c - 1, so its stage is free for tile c + 2.
__device__ __forceinline__ void tile_ready(int c, int tiles) {
  if (c + 1 < tiles) cp_async_wait_one();  // tiles c and c + 1 are the groups in flight: only c + 1 may stay pending
  else cp_async_wait_all();
  __syncthreads();
}

// z of a chunk from the S accumulators, in place: s[n][0..1] row g keys (2t, 2t+1), s[n][2..3] row g + 8.
// kF32 selects the rounding points of the fused SDPA kernels instead (the scores kept in fp32 up to the softmax:
// z = s * scale in fp32; the backward's dp in fp32 and the score gradient rounded once, bf16(p (dp - dot) scale)).
template <bool kF32>
__device__ __forceinline__ float score_z(float s, float scale) { return kF32 ? s * scale : bf16_round(bf16_round(s) * scale); }
template <bool kF32>
__device__ __forceinline__ float score_dp(float d) { return kF32 ? d : bf16_round(d); }
template <bool kF32>
__device__ __forceinline__ float score_grad(float p, float dp, float dot, float scale) {
  return kF32 ? p * (dp - dot) * scale : bf16_round(bf16_round(p * (dp - dot)) * scale);
}

template <bool kF32, int kTiles>
__device__ __forceinline__ void chunk_z(float (&s)[kTiles][4], float scale) {
#pragma unroll
  for (int n = 0; n < kTiles; ++n)
#pragma unroll
    for (int i = 0; i < 4; ++i) s[n][i] = score_z<kF32>(s[n][i], scale);
}

// kStats: m and l come from row_m / row_l (a previous forward of the same inputs wrote them) and pass 1 is skipped;
// pass 2 is unchanged, so the output is the same bits.
template <bool kF32, bool kStats = false>
__global__ void __launch_bounds__(kThreads, 2) k_vision_attention_fwd(const uint16_t* __restrict__ q, const uint16_t* __restrict__ k,
                                                                       const uint16_t* __restrict__ v, uint16_t* __restrict__ out,
                                                                       float* __restrict__ row_m, float* __restrict__ row_l, float scale,
                                                                       int64_t heads, int64_t row_stride) {
  extern __shared__ __align__(128) uint8_t smem_raw[];
  FwdSmem& sm = *reinterpret_cast<FwdSmem*>(smem_raw);
  const int64_t bh = blockIdx.y, b = bh / heads, h = bh % heads;
  const int q0 = blockIdx.x * kQRows;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int64_t head_off = b * kTokens * row_stride + h * kHeadDim;
  const uint16_t* kh = k + head_off;
  const uint16_t* vh = v + head_off;
  load_head_rows_async<kQRows>(sm.q, q + head_off, q0, row_stride);  // committed with the first K tile
  float m_lo = kLowest, m_hi = kLowest, l_lo = 0.0f, l_hi = 0.0f;
  if constexpr (kStats) {
    const int64_t r = bh * kTokens + q0 + warp * 16 + g;
    m_lo = row_m[r];
    l_lo = row_l[r];
    m_hi = row_m[r + 8];
    l_hi = row_l[r + 8];
  } else {
  load_head_rows_async<kKeyChunk>(sm.k[0], kh, 0, row_stride);
  cp_async_commit();
  load_head_rows_async<kKeyChunk>(sm.k[1], kh, kKeyChunk, row_stride);
  cp_async_commit();

  // pass 1: m and l per row, the K tiles streamed
  for (int c = 0; c < kChunks; ++c) {
    const int stage = c % kStages;
    tile_ready(c, kChunks);
    if (c + 2 < kChunks) {
      load_head_rows_async<kKeyChunk>(sm.k[(c + 2) % kStages], kh, (c + 2) * kKeyChunk, row_stride);
      cp_async_commit();
    }
    float s[kChunkTiles][4];
    qk_chunk<kChunkTiles>(s, sm.q, warp * 16, sm.k[stage], 0, lane);
    chunk_z<kF32>(s, scale);
    float cm_lo = kLowest, cm_hi = kLowest;
#pragma unroll
    for (int n = 0; n < kChunkTiles; ++n) {
      cm_lo = fmaxf(cm_lo, fmaxf(s[n][0], s[n][1]));
      cm_hi = fmaxf(cm_hi, fmaxf(s[n][2], s[n][3]));
    }
    const float mn_lo = fmaxf(m_lo, quad_max(cm_lo)), mn_hi = fmaxf(m_hi, quad_max(cm_hi));
    float part_lo = 0.0f, part_hi = 0.0f;
#pragma unroll
    for (int n = 0; n < kChunkTiles; ++n) {
      part_lo += expf(s[n][0] - mn_lo) + expf(s[n][1] - mn_lo);
      part_hi += expf(s[n][2] - mn_hi) + expf(s[n][3] - mn_hi);
    }
    l_lo = (c == 0 ? 0.0f : l_lo * expf(m_lo - mn_lo)) + quad_sum(part_lo);
    l_hi = (c == 0 ? 0.0f : l_hi * expf(m_hi - mn_hi)) + quad_sum(part_hi);
    m_lo = mn_lo;
    m_hi = mn_hi;
  }
  __syncthreads();  // pass 1's last tiles are done before pass 2 reuses the stages
  if (t == 0) {
    row_m[bh * kTokens + q0 + warp * 16 + g] = m_lo;
    row_l[bh * kTokens + q0 + warp * 16 + g] = l_lo;
    row_m[bh * kTokens + q0 + warp * 16 + g + 8] = m_hi;
    row_l[bh * kTokens + q0 + warp * 16 + g + 8] = l_hi;
  }
  }  // !kStats
  // pass 2: p = bf16(exp(z - m) / l) as A fragments, out = P V, K and V tiles streamed
  float o[kDimTiles][4];
#pragma unroll
  for (int n = 0; n < kDimTiles; ++n)
#pragma unroll
    for (int i = 0; i < 4; ++i) o[n][i] = 0.0f;
  for (int c = 0; c < 2; ++c) {
    load_head_rows_async<kKeyChunk>(sm.k[c], kh, c * kKeyChunk, row_stride);
    load_head_rows_async<kKeyChunk>(sm.v[c], vh, c * kKeyChunk, row_stride);
    cp_async_commit();
  }
  for (int c = 0; c < kChunks; ++c) {
    const int stage = c % kStages;
    tile_ready(c, kChunks);
    if (c + 2 < kChunks) {
      load_head_rows_async<kKeyChunk>(sm.k[(c + 2) % kStages], kh, (c + 2) * kKeyChunk, row_stride);
      load_head_rows_async<kKeyChunk>(sm.v[(c + 2) % kStages], vh, (c + 2) * kKeyChunk, row_stride);
      cp_async_commit();
    }
    float s[kChunkTiles][4];
    qk_chunk<kChunkTiles>(s, sm.q, warp * 16, sm.k[stage], 0, lane);
    chunk_z<kF32>(s, scale);
    const auto p_of = [&](int n2, int i) {
      const float* zz = s[2 * n2 + (i >> 1)];
      const float m = (i & 1) ? m_hi : m_lo, l = (i & 1) ? l_hi : l_lo;
      const int base = (i & 1) * 2;
      return pack_bf16x2(expf(zz[base] - m) / l, expf(zz[base + 1] - m) / l);
    };
    pv_chunk<kChunkTiles>(o, p_of, sm.v[stage], 0, lane);
  }
  store_rows(o, out + head_off, q0 + warp * 16, row_stride, lane);
}

struct Bwd1Smem {
  uint16_t q[kQRows * kDimStride];
  uint16_t dout[kQRows * kDimStride];
  uint16_t k[kStages][kKeyChunk * kDimStride];
  uint16_t v[kStages][kKeyChunk * kDimStride];
};

// Pass 1: d_q and dot_i for 128 query rows; K and V streamed twice (dot first, then g and d_q).
template <bool kF32>
__global__ void __launch_bounds__(kThreads, 2) k_vision_attention_bwd_q(const uint16_t* __restrict__ q, const uint16_t* __restrict__ k,
                                                                         const uint16_t* __restrict__ v, const uint16_t* __restrict__ d_out,
                                                                         const float* __restrict__ row_m, const float* __restrict__ row_l,
                                                                         uint16_t* __restrict__ d_q, float* __restrict__ row_dot, float scale,
                                                                         int64_t heads, int64_t row_stride) {
  extern __shared__ __align__(128) uint8_t smem_raw[];
  Bwd1Smem& sm = *reinterpret_cast<Bwd1Smem*>(smem_raw);
  const int64_t bh = blockIdx.y, b = bh / heads, h = bh % heads;
  const int q0 = blockIdx.x * kQRows;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int64_t head_off = b * kTokens * row_stride + h * kHeadDim;
  const uint16_t* kh = k + head_off;
  const uint16_t* vh = v + head_off;
  load_head_rows_async<kQRows>(sm.q, q + head_off, q0, row_stride);
  load_head_rows_async<kQRows>(sm.dout, d_out + head_off, q0, row_stride);
  load_head_rows_async<kKeyChunk>(sm.k[0], kh, 0, row_stride);
  load_head_rows_async<kKeyChunk>(sm.v[0], vh, 0, row_stride);
  cp_async_commit();
  load_head_rows_async<kKeyChunk>(sm.k[1], kh, kKeyChunk, row_stride);
  load_head_rows_async<kKeyChunk>(sm.v[1], vh, kKeyChunk, row_stride);
  cp_async_commit();
  const int64_t r_lo = bh * kTokens + q0 + warp * 16 + g, r_hi = r_lo + 8;
  const float m_lo = row_m[r_lo], l_lo = row_l[r_lo], m_hi = row_m[r_hi], l_hi = row_l[r_hi];

  float dot_lo = 0.0f, dot_hi = 0.0f;
  float o[kDimTiles][4];
#pragma unroll
  for (int n = 0; n < kDimTiles; ++n)
#pragma unroll
    for (int i = 0; i < 4; ++i) o[n][i] = 0.0f;
  // sweep 0: dot_i = sum_j p_ij bf16(dp_ij); sweep 1: g and d_q. With fp32 scores dot_i is the fused SDPA kernels'
  // D_i = sum_d dO_id O_id, computed beforehand (k_vision_row_dot) from the forward's output: no sweep 0, and the K / V
  // tiles queued above serve sweep 1.
  for (int sweep = kF32 ? 1 : 0; sweep < 2; ++sweep) {
    if (sweep == 1 && kF32) {
      dot_lo = row_dot[r_lo];
      dot_hi = row_dot[r_hi];
    } else if (sweep == 1) {
      dot_lo = quad_sum(dot_lo);
      dot_hi = quad_sum(dot_hi);
      if (t == 0) {
        row_dot[r_lo] = dot_lo;
        row_dot[r_hi] = dot_hi;
      }
      __syncthreads();  // sweep 0's last tiles are done before the stages are reused
      for (int c = 0; c < 2; ++c) {
        load_head_rows_async<kKeyChunk>(sm.k[c], kh, c * kKeyChunk, row_stride);
        load_head_rows_async<kKeyChunk>(sm.v[c], vh, c * kKeyChunk, row_stride);
        cp_async_commit();
      }
    }
    for (int c = 0; c < kChunks; ++c) {
      const int stage = c % kStages;
      tile_ready(c, kChunks);
      if (c + 2 < kChunks) {
        load_head_rows_async<kKeyChunk>(sm.k[(c + 2) % kStages], kh, (c + 2) * kKeyChunk, row_stride);
        load_head_rows_async<kKeyChunk>(sm.v[(c + 2) % kStages], vh, (c + 2) * kKeyChunk, row_stride);
        cp_async_commit();
      }
      float s[kChunkTiles][4], d[kChunkTiles][4];
      qk_chunk<kChunkTiles>(s, sm.q, warp * 16, sm.k[stage], 0, lane);
      chunk_z<kF32>(s, scale);
      qk_chunk<kChunkTiles>(d, sm.dout, warp * 16, sm.v[stage], 0, lane);
      if (sweep == 0) {
#pragma unroll
        for (int n = 0; n < kChunkTiles; ++n) {
          dot_lo = fmaf(expf(s[n][0] - m_lo) / l_lo, score_dp<kF32>(d[n][0]), dot_lo);
          dot_lo = fmaf(expf(s[n][1] - m_lo) / l_lo, score_dp<kF32>(d[n][1]), dot_lo);
          dot_hi = fmaf(expf(s[n][2] - m_hi) / l_hi, score_dp<kF32>(d[n][2]), dot_hi);
          dot_hi = fmaf(expf(s[n][3] - m_hi) / l_hi, score_dp<kF32>(d[n][3]), dot_hi);
        }
      } else {
        const auto g_of = [&](int n2, int i) {
          const float* zz = s[2 * n2 + (i >> 1)];
          const float* dd = d[2 * n2 + (i >> 1)];
          const float m = (i & 1) ? m_hi : m_lo, l = (i & 1) ? l_hi : l_lo, dot = (i & 1) ? dot_hi : dot_lo;
          const int base = (i & 1) * 2;
          const float p0 = expf(zz[base] - m) / l, p1 = expf(zz[base + 1] - m) / l;
          return pack_bf16x2(score_grad<kF32>(p0, score_dp<kF32>(dd[base]), dot, scale),
                             score_grad<kF32>(p1, score_dp<kF32>(dd[base + 1]), dot, scale));
        };
        pv_chunk<kChunkTiles>(o, g_of, sm.k[stage], 0, lane);
      }
    }
  }
  store_rows(o, d_q + head_off, q0 + warp * 16, row_stride, lane);
}

// D_i = sum_d dO_id O_id in fp32 in head-dimension order, one thread per (batch * head, token) row. Threads are laid
// out head-fastest, so a warp reads whole token rows (each head's 72 values are 144 contiguous, 16-byte aligned bytes,
// loaded as nine vectors); the chain of fmas runs in head-dimension order as before.
__global__ void k_vision_row_dot(const uint16_t* __restrict__ out, const uint16_t* __restrict__ d_out, float* __restrict__ row_dot, int64_t heads,
                                 int64_t row_stride, int64_t rows) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= rows) return;
  const int64_t h = i % heads, tok = (i / heads) % kTokens, b = i / (heads * kTokens);
  const int64_t off = (b * kTokens + tok) * row_stride + h * kHeadDim;
  constexpr int kVecs = kHeadDim / 8;
  uint4 dv[kVecs], ov[kVecs];
#pragma unroll
  for (int j = 0; j < kVecs; ++j) {
    dv[j] = *reinterpret_cast<const uint4*>(d_out + off + 8 * j);
    ov[j] = *reinterpret_cast<const uint4*>(out + off + 8 * j);
  }
  float acc = 0.0f;
#pragma unroll
  for (int j = 0; j < kVecs; ++j) {
    const uint32_t dw[4] = {dv[j].x, dv[j].y, dv[j].z, dv[j].w}, ow[4] = {ov[j].x, ov[j].y, ov[j].z, ov[j].w};
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      acc = fmaf(lo_bf16(dw[w]), lo_bf16(ow[w]), acc);
      acc = fmaf(hi_bf16(dw[w]), hi_bf16(ow[w]), acc);
    }
  }
  row_dot[(b * heads + h) * kTokens + tok] = acc;
}

struct Bwd2Smem {
  uint16_t q[kKvRows * kDimStride];
  uint16_t dout[kKvRows * kDimStride];
  uint16_t k[kKeyTile * kDimStride];
  uint16_t v[kKeyTile * kDimStride];
  uint16_t g[kKvRows * kKeyStride];   // [queries, keys] bf16
  uint16_t pb[kKvRows * kKeyStride];  // [queries, keys] bf16
};

// Pass 2: d_k and d_v for 64 keys, over four 64-query tiles. Phase 1 of a tile: warp w computes rows 16 (w & 3).. x
// keys 32 (w >> 2).. of z, p, dp and g into the g / bf16(p) tiles; phase 2: warps 0-3 accumulate d_k rows 16 w..,
// warps 4-7 d_v rows 16 (w - 4)...
template <bool kF32>
__global__ void __launch_bounds__(kThreads, 2) k_vision_attention_bwd_kv(const uint16_t* __restrict__ q, const uint16_t* __restrict__ k,
                                                                          const uint16_t* __restrict__ v, const uint16_t* __restrict__ d_out,
                                                                          const float* __restrict__ row_m, const float* __restrict__ row_l,
                                                                          const float* __restrict__ row_dot, uint16_t* __restrict__ d_k,
                                                                          uint16_t* __restrict__ d_v, float scale, int64_t heads, int64_t row_stride) {
  extern __shared__ __align__(128) uint8_t smem_raw[];
  Bwd2Smem& sm = *reinterpret_cast<Bwd2Smem*>(smem_raw);
  const int64_t bh = blockIdx.y, b = bh / heads, h = bh % heads;
  const int key0 = blockIdx.x * kKeyTile;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int64_t head_off = b * kTokens * row_stride + h * kHeadDim;
  load_head_rows_async<kKeyTile>(sm.k, k + head_off, key0, row_stride);
  load_head_rows_async<kKeyTile>(sm.v, v + head_off, key0, row_stride);
  float acc[kDimTiles][4];
#pragma unroll
  for (int n = 0; n < kDimTiles; ++n)
#pragma unroll
    for (int i = 0; i < 4; ++i) acc[n][i] = 0.0f;
  const bool dk_warp = warp < 4;
  const int krow0 = (warp & 3) * 16;    // phase 2: this warp's 16 keys within the tile
  const int prow0 = (warp & 3) * 16;    // phase 1: this warp's 16 query rows of the tile
  const int pkey0 = (warp >> 2) * 32;   // phase 1: this warp's 32 keys of the tile
  for (int qt = 0; qt < kTokens / kKvRows; ++qt) {
    const int q0 = qt * kKvRows;
    __syncthreads();  // the previous tile's q / d_out / g / pb reads are done before they are overwritten
    load_head_rows_async<kKvRows>(sm.q, q + head_off, q0, row_stride);
    load_head_rows_async<kKvRows>(sm.dout, d_out + head_off, q0, row_stride);
    cp_async_commit();
    cp_async_wait_all();
    __syncthreads();
    {
      const int64_t r_lo = bh * kTokens + q0 + prow0 + g, r_hi = r_lo + 8;
      const float m_lo = row_m[r_lo], l_lo = row_l[r_lo], dot_lo = row_dot[r_lo];
      const float m_hi = row_m[r_hi], l_hi = row_l[r_hi], dot_hi = row_dot[r_hi];
      float s[kChunkTiles][4], d[kChunkTiles][4];
      qk_chunk<kChunkTiles>(s, sm.q, prow0, sm.k, pkey0, lane);
      qk_chunk<kChunkTiles>(d, sm.dout, prow0, sm.v, pkey0, lane);
#pragma unroll
      for (int n = 0; n < kChunkTiles; ++n) {
        const int col = pkey0 + n * 8 + 2 * t;
        float pr[4], gr[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const float m = (i >> 1) ? m_hi : m_lo, l = (i >> 1) ? l_hi : l_lo, dot = (i >> 1) ? dot_hi : dot_lo;
          const float z = score_z<kF32>(s[n][i], scale), dp = score_dp<kF32>(d[n][i]);
          const float p = expf(z - m) / l;
          pr[i] = p;
          gr[i] = score_grad<kF32>(p, dp, dot, scale);
        }
        uint16_t* grow_lo = sm.g + (prow0 + g) * kKeyStride + col;
        uint16_t* prow_lo = sm.pb + (prow0 + g) * kKeyStride + col;
        *reinterpret_cast<uint32_t*>(grow_lo) = pack_bf16x2(gr[0], gr[1]);
        *reinterpret_cast<uint32_t*>(grow_lo + 8 * kKeyStride) = pack_bf16x2(gr[2], gr[3]);
        *reinterpret_cast<uint32_t*>(prow_lo) = pack_bf16x2(pr[0], pr[1]);
        *reinterpret_cast<uint32_t*>(prow_lo + 8 * kKeyStride) = pack_bf16x2(pr[2], pr[3]);
      }
    }
    __syncthreads();
    // d_k[keys, dims] += g^T [keys, queries] q [queries, dims]; d_v += bf16(p)^T d_out. A = the [queries, keys] tile
    // read transposed (k = queries), B = q / d_out [queries, dims] read transposed (k = queries, n = dims).
    const uint16_t* a_tile = dk_warp ? sm.g : sm.pb;
    const uint16_t* b_tile = dk_warp ? sm.q : sm.dout;
#pragma unroll
    for (int kk = 0; kk < kKvRows / 16; ++kk) {  // k-steps over the tile's queries
      uint32_t a[4];
      // A fragment of [keys, queries] from the [queries, keys] tile: lanes 0-7 -> (keys 0-7, queries 0-7), 8-15 ->
      // (keys 8-15, queries 0-7), 16-23 -> (keys 0-7, queries 8-15), 24-31 -> (keys 8-15, queries 8-15); each lane
      // names a query row.
      ldmatrix_x4_trans(a, a_tile + (kk * 16 + (lane & 7) + (lane >> 4) * 8) * kKeyStride + krow0 + ((lane >> 3) & 1) * 8);
#pragma unroll
      for (int d2 = 0; d2 < kDimTiles / 2; ++d2) {
        uint32_t bfr[4];
        ldmatrix_x4_trans(bfr, b_frag_ptr_kn(b_tile, kk * 16, d2 * 16, kDimStride, lane));
        mma_bf16(acc[2 * d2], a, bfr[0], bfr[1]);
        mma_bf16(acc[2 * d2 + 1], a, bfr[2], bfr[3]);
      }
    }
  }
  store_rows(acc, (dk_warp ? d_k : d_v) + head_off, key0 + krow0, row_stride, lane);
}

void check_shape(int64_t tokens, int64_t head_dim) {
  if (tokens != kTokens) throw std::runtime_error("vision attention: tokens must be " + std::to_string(kTokens));
  if (head_dim != kHeadDim) throw std::runtime_error("vision attention: head_dim must be " + std::to_string(kHeadDim));
}

void check_vision_launch(const char* name) {
  const cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) throw std::runtime_error(std::string(name) + ": " + cudaGetErrorString(err));
}

template <typename K>
void set_smem(K kernel, size_t bytes) {
  // one attribute per kernel (keyed by its address: template instances of one signature share the type K)
  static std::set<const void*> done;
  const void* key = reinterpret_cast<const void*>(kernel);
  if (done.count(key)) return;
  if (cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(bytes)) != cudaSuccess)
    throw std::runtime_error("vision attention: shared memory attribute");
  done.insert(key);
}

}  // namespace

void vision_attention_forward_bf16(const uint16_t* q, const uint16_t* k, const uint16_t* v, uint16_t* out, float* row_m, float* row_l, float scale,
                                   int64_t batch, int64_t tokens, int64_t heads, int64_t head_dim, int64_t row_stride, bool fp32_scores,
                                   bool stats_given) {
  check_shape(tokens, head_dim);
  if (batch <= 0) return;
  const ::flashrt_train::profile::Scope scope("op:", "vision_attention_fwd", batch * heads * tokens * tokens);
  const dim3 grid(kTokens / kQRows, static_cast<unsigned>(batch * heads));
  const auto stream = static_cast<cudaStream_t>(::flashrt_train::compute_stream());
  if (fp32_scores && stats_given) {
    set_smem(k_vision_attention_fwd<true, true>, sizeof(FwdSmem));
    k_vision_attention_fwd<true, true><<<grid, kThreads, sizeof(FwdSmem), stream>>>(q, k, v, out, row_m, row_l, scale, heads, row_stride);
  } else if (stats_given) {
    set_smem(k_vision_attention_fwd<false, true>, sizeof(FwdSmem));
    k_vision_attention_fwd<false, true><<<grid, kThreads, sizeof(FwdSmem), stream>>>(q, k, v, out, row_m, row_l, scale, heads, row_stride);
  } else if (fp32_scores) {
    set_smem(k_vision_attention_fwd<true>, sizeof(FwdSmem));
    k_vision_attention_fwd<true><<<grid, kThreads, sizeof(FwdSmem), stream>>>(q, k, v, out, row_m, row_l, scale, heads, row_stride);
  } else {
    set_smem(k_vision_attention_fwd<false>, sizeof(FwdSmem));
    k_vision_attention_fwd<false><<<grid, kThreads, sizeof(FwdSmem), stream>>>(q, k, v, out, row_m, row_l, scale, heads, row_stride);
  }
  check_vision_launch("k_vision_attention_fwd");
}

void vision_attention_backward_bf16(const uint16_t* q, const uint16_t* k, const uint16_t* v, const uint16_t* d_out, const float* row_m,
                                    const float* row_l, float* row_dot, uint16_t* d_q, uint16_t* d_k, uint16_t* d_v, float scale, int64_t batch,
                                    int64_t tokens, int64_t heads, int64_t head_dim, int64_t row_stride, bool fp32_scores, const uint16_t* out) {
  check_shape(tokens, head_dim);
  if (batch <= 0) return;
  const ::flashrt_train::profile::Scope scope("op:", "vision_attention_bwd", batch * heads * tokens * tokens);
  const auto stream = static_cast<cudaStream_t>(::flashrt_train::compute_stream());
  const dim3 grid_q(kTokens / kQRows, static_cast<unsigned>(batch * heads));
  const dim3 grid_kv(kTokens / kKeyTile, static_cast<unsigned>(batch * heads));
  const auto run = [&](auto f32) {
    constexpr bool kF32 = decltype(f32)::value;
    set_smem(k_vision_attention_bwd_q<kF32>, sizeof(Bwd1Smem));
    set_smem(k_vision_attention_bwd_kv<kF32>, sizeof(Bwd2Smem));
    k_vision_attention_bwd_q<kF32><<<grid_q, kThreads, sizeof(Bwd1Smem), stream>>>(q, k, v, d_out, row_m, row_l, d_q, row_dot, scale, heads, row_stride);
    check_vision_launch("k_vision_attention_bwd_q");
    k_vision_attention_bwd_kv<kF32><<<grid_kv, kThreads, sizeof(Bwd2Smem), stream>>>(q, k, v, d_out, row_m, row_l, row_dot, d_k, d_v, scale, heads,
                                                                                    row_stride);
    check_vision_launch("k_vision_attention_bwd_kv");
  };
  if (fp32_scores) {
    if (!out) throw std::runtime_error("vision_attention_backward_bf16: fp32 scores need the forward's output (D = rowsum(dO * O))");
    const int64_t rows = batch * heads * kTokens;
    k_vision_row_dot<<<static_cast<unsigned>((rows + 255) / 256), 256, 0, stream>>>(out, d_out, row_dot, heads, row_stride, rows);
    check_vision_launch("k_vision_row_dot");
    run(std::true_type{});
  }
  else run(std::false_type{});
}

}  // namespace kernels
}  // namespace flashrt_train
