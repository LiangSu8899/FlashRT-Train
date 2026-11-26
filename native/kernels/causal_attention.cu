// Fused causal attention over a trajectory's rows, forward and backward, for the update's attention half (head_dim
// 256, query heads grouped on key/value heads): no [heads, rows, keys] logits or probabilities in memory.
//
// Layouts: q, d_o [q_heads][rows][256] bf16 and k, v [kv_heads][rows][256] bf16 (head-major); query head h reads
// key/value head h / (q_heads / kv_heads); row t sees the keys 0 .. t.
//
// Arithmetic (bf16 operands, fp32 sums, the rounding points of the products and softmax it replaces):
//   s = fp32 dot(q_t, k_j) (tensor cores), z = s * scale * log2(e);
//   forward: m_t = max_j z, l_t = sum_j exp2(z - m_t) over 64-key tiles with the running-max rescale, o_t = sum_j
//   bf16(exp2(z - m)) v_j / l_t (fp32 accumulation, rescaled by tile); out = bf16(o); lse_t = m_t + log2(l_t);
//   delta_t = sum_e d_o[t][e] o[t][e] (o fp32, before its rounding: the row's sum of p dp);
//   backward: p = exp2(z - lse_t) (fp32), dp = fp32 dot(d_o_t, v_j), ds = p (dp - delta_t);
//   d_v_j = sum_t bf16(p) d_o_t, d_k_j = scale * sum_t bf16(ds) q_t, d_q_t = scale * sum_j bf16(ds) k_j.
// Every sum runs in a fixed order (no atomics): d_k and d_v by key block over the query blocks and heads of the
// group in order, d_q by query block over the key blocks in order. The orders differ from the GEMM path's (a
// different reduction tree: the same values to fp32 rounding).
//
// Structure (after FlashAttention-2's backward, Dao 2023): the forward, one block per (query head, 16-row warps of
// queries), K and V streamed in key tiles through shared memory (cp.async double buffering), the probabilities the A
// fragments of the P V products straight from the accumulators; the key/value backward, one block per (key/value
// head, key block) with the block's K and V in shared memory, over the query blocks: S^T = K Q^T and dP^T = V dO^T,
// P^T and dS^T to shared memory, dV += P^T dO and dK += dS^T Q in registers; the query backward, one block per
// (query head, query block) with its Q and dO in shared memory, over the key blocks: S, dP, dS to shared memory,
// dQ += dS K in registers. The tile sizes are the device's: larger where a block may take more shared memory.
#include "kernels/kernels.h"

#include <cuda_bf16.h>
#include <cuda_runtime_api.h>

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <initializer_list>
#include <stdexcept>
#include <string>

#include "core/cuda_buffer.h"

namespace flashrt_train {
namespace kernels {
namespace {

constexpr int kD = 256;
constexpr int kStride = kD + 8;  // bf16 elements a shared-memory row of a [rows, 256] tile: 528 bytes, conflict-free ldmatrix
constexpr float kLog2e = 1.4426950408889634f;

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
__device__ __forceinline__ void cp_async_16(void* smem, const void* gmem, bool valid) {
  const int src_size = valid ? 16 : 0;  // 0: the 16 bytes zero-filled, nothing read
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(smem_u32(smem)), "l"(gmem), "r"(src_size));
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::); }
__device__ __forceinline__ void cp_async_wait_all() { asm volatile("cp.async.wait_group 0;\n" ::); }
template <int kPending>
__device__ __forceinline__ void cp_async_wait_group() { asm volatile("cp.async.wait_group %0;\n" ::"n"(kPending)); }
__device__ __forceinline__ void ldsm_x4(uint32_t (&r)[4], const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(smem_u32(p)));
}
__device__ __forceinline__ void ldsm_x4_t(uint32_t (&r)[4], const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(smem_u32(p)));
}
// D (16x8 fp32) += A (16x16 bf16, row) B (16x8 bf16, col)
__device__ __forceinline__ void mma(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t pack2(float lo, float hi) {
  const uint16_t a = __bfloat16_as_ushort(__float2bfloat16_rn(lo)), b = __bfloat16_as_ushort(__float2bfloat16_rn(hi));
  return static_cast<uint32_t>(a) | (static_cast<uint32_t>(b) << 16);
}
__device__ __forceinline__ float bf16_value(uint16_t v) { return __bfloat162float(__ushort_as_bfloat16(v)); }

// rows row0 .. row0 + kRows - 1 of a [rows, 256] bf16 matrix into a [kRows][kStride] tile (zeros past `rows`)
template <int kRows, int kThreads>
__device__ __forceinline__ void load_tile(uint16_t* s, const uint16_t* g, int64_t row0, int64_t rows) {
  constexpr int kChunks = kD / 8;  // 16-byte pieces of a row
  for (int c = threadIdx.x; c < kRows * kChunks; c += kThreads) {
    const int r = c / kChunks, piece = c - r * kChunks;
    const bool valid = row0 + r < rows;
    cp_async_16(s + r * kStride + piece * 8, valid ? g + (row0 + r) * kD + piece * 8 : g, valid);
  }
}

// Fragment addresses (m16n8k16): A from a row-major [m][k] tile at (m0, k0); B pairs (two n8 tiles) from a row-major
// [n][k] tile at (n0, k0) (ldmatrix: b0, b1 of the first n tile, then of the second); B pairs from a row-major [k][n]
// tile at (k0, n0) (ldmatrix.trans).
__device__ __forceinline__ const uint16_t* a_at(const uint16_t* s, int stride, int m0, int k0, int lane) {
  return s + (m0 + (lane & 15)) * stride + k0 + (lane >> 4) * 8;
}
__device__ __forceinline__ const uint16_t* bn_at(const uint16_t* s, int stride, int n0, int k0, int lane) {
  return s + (n0 + (lane & 7) + ((lane >> 4) << 3)) * stride + k0 + ((lane >> 3) & 1) * 8;
}
__device__ __forceinline__ const uint16_t* bk_at(const uint16_t* s, int stride, int k0, int n0, int lane) {
  return s + (k0 + (lane & 7) + ((lane >> 3) & 1) * 8) * stride + n0 + (lane >> 4) * 8;
}

// ---- the forward ------------------------------------------------------------------------------------------------
template <int kWarps, int kKeys>
struct Fwd {
  static constexpr int kRows = kWarps * 16, kThreads = kWarps * 32, kTile = kKeys * kStride, kN = kKeys / 8;
  static constexpr size_t kSmem = (static_cast<size_t>(kRows) * kStride + 4 * static_cast<size_t>(kTile)) * 2;  // Q, K and V twice
};

// kUnroll: S's loop over the head dimension unrolled by so many (the same bits whatever it is)
template <int kWarps, int kKeys, int kUnroll>
__global__ void __launch_bounds__(kWarps * 32, 1) causal_forward_kernel(const CausalAttention a) {
  using F = Fwd<kWarps, kKeys>;
  extern __shared__ __align__(128) uint8_t smem[];
  uint16_t* qs = reinterpret_cast<uint16_t*>(smem);
  uint16_t* ks = qs + F::kRows * kStride;  // [2][kKeys][kStride]
  uint16_t* vs = ks + 2 * F::kTile;
  const int64_t T = a.rows;
  const int group = static_cast<int>(a.q_heads / a.kv_heads), h = static_cast<int>(blockIdx.x), kh = h / group;
  const int64_t blocks = (T + F::kRows - 1) / F::kRows;
  const int64_t q0 = (blocks - 1 - static_cast<int64_t>(blockIdx.y)) * F::kRows;  // every head's rows that see the most keys first
  const uint16_t* Q = a.q + static_cast<int64_t>(h) * T * kD;
  const uint16_t* K = a.k + static_cast<int64_t>(kh) * T * kD;
  const uint16_t* V = a.v + static_cast<int64_t>(kh) * T * kD;
  const int warp = static_cast<int>(threadIdx.x >> 5), lane = static_cast<int>(threadIdx.x & 31), g = lane >> 2, t = lane & 3;
  const int64_t last = (q0 + F::kRows < T ? q0 + F::kRows : T) - 1;  // the block's last row: it sees keys 0 .. last
  const int64_t tiles = last / kKeys + 1;
  load_tile<F::kRows, F::kThreads>(qs, Q, q0, T);
  load_tile<kKeys, F::kThreads>(ks, K, 0, T);
  load_tile<kKeys, F::kThreads>(vs, V, 0, T);
  cp_async_commit();
  float o[kD / 8][4];
#pragma unroll
  for (int n = 0; n < kD / 8; ++n)
#pragma unroll
    for (int i = 0; i < 4; ++i) o[n][i] = 0.0f;
  float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.0f, 0.0f};  // l: the lane's part of its row's sum
  const int64_t first_row = q0 + warp * 16, row[2] = {first_row + g, first_row + g + 8};
  const float c = a.scale * kLog2e;
  for (int64_t j = 0; j < tiles; ++j) {
    const int stage = static_cast<int>(j & 1);
    cp_async_wait_all();
    __syncthreads();  // tile j in every warp's view; every warp done with tile j - 1 (the other stage)
    if (j + 1 < tiles) {
      load_tile<kKeys, F::kThreads>(ks + (stage ^ 1) * F::kTile, K, (j + 1) * kKeys, T);
      load_tile<kKeys, F::kThreads>(vs + (stage ^ 1) * F::kTile, V, (j + 1) * kKeys, T);
      cp_async_commit();
    }
    const int64_t k0 = j * kKeys;
    if (k0 > first_row + 15) continue;  // every key of the tile after the warp's rows
    const uint16_t* kt = ks + stage * F::kTile;
    const uint16_t* vt = vs + stage * F::kTile;
    float s[F::kN][4];
#pragma unroll
    for (int n = 0; n < F::kN; ++n)
#pragma unroll
      for (int i = 0; i < 4; ++i) s[n][i] = 0.0f;
#pragma unroll(kUnroll)
    for (int kk = 0; kk < kD / 16; ++kk) {
      uint32_t af[4];
      ldsm_x4(af, a_at(qs, kStride, warp * 16, kk * 16, lane));
#pragma unroll
      for (int n2 = 0; n2 < F::kN / 2; ++n2) {
        uint32_t bf[4];
        ldsm_x4(bf, bn_at(kt, kStride, n2 * 16, kk * 16, lane));
        mma(s[2 * n2], af, bf[0], bf[1]);
        mma(s[2 * n2 + 1], af, bf[2], bf[3]);
      }
    }
    const bool diagonal = k0 + kKeys - 1 > first_row;  // some key of the tile after some row of the warp
    float tile_max[2] = {-INFINITY, -INFINITY};
#pragma unroll
    for (int n = 0; n < F::kN; ++n)
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int r = i >> 1;
        float z = s[n][i] * c;
        if (diagonal && k0 + n * 8 + 2 * t + (i & 1) > row[r]) z = -INFINITY;
        s[n][i] = z;
        tile_max[r] = fmaxf(tile_max[r], z);
      }
    float rescale[2];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      tile_max[r] = fmaxf(tile_max[r], __shfl_xor_sync(0xffffffffu, tile_max[r], 1));
      tile_max[r] = fmaxf(tile_max[r], __shfl_xor_sync(0xffffffffu, tile_max[r], 2));
      const float m_new = fmaxf(m[r], tile_max[r]);  // finite: tile 0 has key 0, which every row sees
      rescale[r] = exp2f(m[r] - m_new);
      m[r] = m_new;
      l[r] *= rescale[r];
    }
#pragma unroll
    for (int n = 0; n < F::kN; ++n)
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float p = exp2f(s[n][i] - m[i >> 1]);
        s[n][i] = p;
        l[i >> 1] += p;
      }
#pragma unroll
    for (int n = 0; n < kD / 8; ++n)
#pragma unroll
      for (int i = 0; i < 4; ++i) o[n][i] *= rescale[i >> 1];
#pragma unroll
    for (int kk = 0; kk < kKeys / 16; ++kk) {
      const uint32_t pa[4] = {pack2(s[2 * kk][0], s[2 * kk][1]), pack2(s[2 * kk][2], s[2 * kk][3]), pack2(s[2 * kk + 1][0], s[2 * kk + 1][1]),
                              pack2(s[2 * kk + 1][2], s[2 * kk + 1][3])};
#pragma unroll
      for (int d2 = 0; d2 < kD / 16; ++d2) {
        uint32_t bf[4];
        ldsm_x4_t(bf, bk_at(vt, kStride, kk * 16, d2 * 16, lane));
        mma(o[2 * d2], pa, bf[0], bf[1]);
        mma(o[2 * d2 + 1], pa, bf[2], bf[3]);
      }
    }
  }
  // the rows' sums over the four lanes of a row; the outputs and the rows' sum of d_o o
  const int64_t width = a.q_heads * kD;
  float dot[2] = {0.0f, 0.0f};
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    l[r] += __shfl_xor_sync(0xffffffffu, l[r], 1);
    l[r] += __shfl_xor_sync(0xffffffffu, l[r], 2);
    const float inv = 1.0f / l[r];
    const bool valid = row[r] < T;
    const uint16_t* dor = a.d_o + (static_cast<int64_t>(h) * T + (valid ? row[r] : 0)) * kD;
    uint16_t* out = a.out + (valid ? row[r] : 0) * width + static_cast<int64_t>(h) * kD;
#pragma unroll
    for (int n = 0; n < kD / 8; ++n) {
      const float v0 = o[n][2 * r] * inv, v1 = o[n][2 * r + 1] * inv;
      const int col = n * 8 + 2 * t;
      if (valid) {
        const uint32_t d01 = *reinterpret_cast<const uint32_t*>(dor + col);
        dot[r] = fmaf(bf16_value(static_cast<uint16_t>(d01 & 0xffffu)), v0, dot[r]);
        dot[r] = fmaf(bf16_value(static_cast<uint16_t>(d01 >> 16)), v1, dot[r]);
        *reinterpret_cast<uint32_t*>(out + col) = pack2(v0, v1);
      }
    }
    dot[r] += __shfl_xor_sync(0xffffffffu, dot[r], 1);
    dot[r] += __shfl_xor_sync(0xffffffffu, dot[r], 2);
    if (valid && t == 0) {
      a.lse[static_cast<int64_t>(h) * T + row[r]] = m[r] + log2f(l[r]);
      a.delta[static_cast<int64_t>(h) * T + row[r]] = dot[r];
    }
  }
}

// ---- the key / value backward -----------------------------------------------------------------------------------
template <int kKeys, int kQs, int kWarps>
struct Kv {
  static constexpr int kThreads = kWarps * 32;
  static constexpr int kWM = kKeys / 16, kWN = kWarps / kWM, kSN = kQs / kWN / 8;  // the warps over S^T [kKeys, kQs]
  static constexpr int kAM = kKeys / 32, kAN = kWarps / kAM, kAD = kD / kAN / 8;   // over dV, dK [kKeys, 256]
  static constexpr int kPStride = kQs + 8;
  static constexpr size_t kSmem = (static_cast<size_t>(2 * kKeys + 2 * kQs) * kStride + 2 * static_cast<size_t>(kKeys) * kPStride) * 2 + 2 * kQs * 4;
  static_assert(kWM * kWN == kWarps && kAM * kAN == kWarps && kSN % 2 == 0 && kAD % 2 == 0, "the warps' tiles");
};

template <int kKeys, int kQs, int kWarps>
__global__ void __launch_bounds__(kWarps * 32, 1) causal_backward_kv_kernel(const CausalAttention a) {
  using S = Kv<kKeys, kQs, kWarps>;
  extern __shared__ __align__(128) uint8_t smem[];
  uint16_t* ks = reinterpret_cast<uint16_t*>(smem);
  uint16_t* vs = ks + kKeys * kStride;
  uint16_t* qs = vs + kKeys * kStride;
  uint16_t* dos = qs + kQs * kStride;
  uint16_t* pt = dos + kQs * kStride;       // P^T [kKeys][kPStride]
  uint16_t* dst = pt + kKeys * S::kPStride;  // dS^T
  float* lse_s = reinterpret_cast<float*>(dst + kKeys * S::kPStride);
  float* delta_s = lse_s + kQs;
  const int64_t T = a.rows;
  const int group = static_cast<int>(a.q_heads / a.kv_heads), kh = static_cast<int>(blockIdx.x);
  const int64_t k0 = static_cast<int64_t>(blockIdx.y) * kKeys;  // every head's block 0, which every query sees, first
  const int warp = static_cast<int>(threadIdx.x >> 5), lane = static_cast<int>(threadIdx.x & 31), g = lane >> 2, t = lane & 3;
  const int wm = warp % S::kWM, wn = warp / S::kWM, am = warp % S::kAM, an = warp / S::kAM;
  load_tile<kKeys, S::kThreads>(ks, a.k + static_cast<int64_t>(kh) * T * kD, k0, T);
  load_tile<kKeys, S::kThreads>(vs, a.v + static_cast<int64_t>(kh) * T * kD, k0, T);
  cp_async_commit();
  float dv[2][S::kAD][4], dk[2][S::kAD][4];
#pragma unroll
  for (int mt = 0; mt < 2; ++mt)
#pragma unroll
    for (int n = 0; n < S::kAD; ++n)
#pragma unroll
      for (int i = 0; i < 4; ++i) dv[mt][n][i] = dk[mt][n][i] = 0.0f;
  const float c = a.scale * kLog2e;
  const int64_t q_blocks = (T + kQs - 1) / kQs;
  for (int gi = 0; gi < group; ++gi) {
    const int64_t h = static_cast<int64_t>(kh) * group + gi;
    const uint16_t* Q = a.q + h * T * kD;
    const uint16_t* dO = a.d_o + h * T * kD;
    for (int64_t qb = k0 / kQs; qb < q_blocks; ++qb) {  // the query blocks with a query at or after one of the keys
      const int64_t q0 = qb * kQs;
      __syncthreads();  // the last block's readers of qs, dos, pt, dst, lse_s, delta_s are done
      load_tile<kQs, S::kThreads>(qs, Q, q0, T);
      load_tile<kQs, S::kThreads>(dos, dO, q0, T);
      cp_async_commit();
      for (int i = static_cast<int>(threadIdx.x); i < kQs; i += S::kThreads) {
        const bool valid = q0 + i < T;
        lse_s[i] = valid ? a.lse[h * T + q0 + i] : INFINITY;  // a row past the trajectory: p = 0
        delta_s[i] = valid ? a.delta[h * T + q0 + i] : 0.0f;
      }
      cp_async_wait_all();
      __syncthreads();
      float st[S::kSN][4], dpt[S::kSN][4];
#pragma unroll
      for (int n = 0; n < S::kSN; ++n)
#pragma unroll
        for (int i = 0; i < 4; ++i) st[n][i] = dpt[n][i] = 0.0f;
      const int qn0 = wn * (kQs / S::kWN);
#pragma unroll 2
      for (int kk = 0; kk < kD / 16; ++kk) {
        uint32_t ka[4], va[4];
        ldsm_x4(ka, a_at(ks, kStride, wm * 16, kk * 16, lane));
        ldsm_x4(va, a_at(vs, kStride, wm * 16, kk * 16, lane));
#pragma unroll
        for (int n2 = 0; n2 < S::kSN / 2; ++n2) {
          uint32_t qf[4], of[4];
          ldsm_x4(qf, bn_at(qs, kStride, qn0 + n2 * 16, kk * 16, lane));
          ldsm_x4(of, bn_at(dos, kStride, qn0 + n2 * 16, kk * 16, lane));
          mma(st[2 * n2], ka, qf[0], qf[1]);
          mma(st[2 * n2 + 1], ka, qf[2], qf[3]);
          mma(dpt[2 * n2], va, of[0], of[1]);
          mma(dpt[2 * n2 + 1], va, of[2], of[3]);
        }
      }
      const bool diagonal = q0 < k0 + kKeys - 1;  // some query of the block before some key
#pragma unroll
      for (int n = 0; n < S::kSN; ++n) {
#pragma unroll
        for (int r = 0; r < 2; ++r) {
          const int key_l = wm * 16 + g + r * 8, q_l = qn0 + n * 8 + 2 * t;
          float p[2], ds[2];
#pragma unroll
          for (int e = 0; e < 2; ++e) {
            float v = exp2f(fmaf(st[n][2 * r + e], c, -lse_s[q_l + e]));  // (one rounding, as the query backward's: the same p)
            if (diagonal && q0 + q_l + e < k0 + key_l) v = 0.0f;
            p[e] = v;
            ds[e] = v * (dpt[n][2 * r + e] - delta_s[q_l + e]);
          }
          *reinterpret_cast<uint32_t*>(pt + key_l * S::kPStride + q_l) = pack2(p[0], p[1]);
          *reinterpret_cast<uint32_t*>(dst + key_l * S::kPStride + q_l) = pack2(ds[0], ds[1]);
        }
      }
      __syncthreads();
#pragma unroll
      for (int kk = 0; kk < kQs / 16; ++kk) {
        uint32_t pa[2][4], da[2][4];
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
          ldsm_x4(pa[mt], a_at(pt, S::kPStride, am * 32 + mt * 16, kk * 16, lane));
          ldsm_x4(da[mt], a_at(dst, S::kPStride, am * 32 + mt * 16, kk * 16, lane));
        }
#pragma unroll
        for (int d2 = 0; d2 < S::kAD / 2; ++d2) {
          const int d0 = an * (kD / S::kAN) + d2 * 16;
          uint32_t of[4], qf[4];
          ldsm_x4_t(of, bk_at(dos, kStride, kk * 16, d0, lane));
          ldsm_x4_t(qf, bk_at(qs, kStride, kk * 16, d0, lane));
#pragma unroll
          for (int mt = 0; mt < 2; ++mt) {
            mma(dv[mt][2 * d2], pa[mt], of[0], of[1]);
            mma(dv[mt][2 * d2 + 1], pa[mt], of[2], of[3]);
            mma(dk[mt][2 * d2], da[mt], qf[0], qf[1]);
            mma(dk[mt][2 * d2 + 1], da[mt], qf[2], qf[3]);
          }
        }
      }
    }
  }
#pragma unroll
  for (int mt = 0; mt < 2; ++mt)
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      const int64_t key = k0 + am * 32 + mt * 16 + g + r * 8;
      if (key >= T) continue;
      float* dk_row = a.d_k + (static_cast<int64_t>(kh) * T + key) * kD;
      float* dv_row = a.d_v + (static_cast<int64_t>(kh) * T + key) * kD;
#pragma unroll
      for (int n = 0; n < S::kAD; ++n) {
        const int col = an * (kD / S::kAN) + n * 8 + 2 * t;
        *reinterpret_cast<float2*>(dk_row + col) = make_float2(dk[mt][n][2 * r] * a.scale, dk[mt][n][2 * r + 1] * a.scale);
        *reinterpret_cast<float2*>(dv_row + col) = make_float2(dv[mt][n][2 * r], dv[mt][n][2 * r + 1]);
      }
    }
}

// The key / value backward with the next query block's loads ahead (the same shared memory; every product's
// operands and order as causal_backward_kv_kernel's, so the same bits): a block's S^T = K Q^T first, then (its dO
// there) dP^T = V dO^T, P^T and dS^T to shared memory, dK += dS^T Q; the next block's Q (and its lse and delta) are
// loaded while dV += P^T dO runs, and its dO while the next block's S^T runs. A step is a (head of the group, query
// block) in causal_backward_kv_kernel's order. kUnroll: S^T's and dP^T's loops over the head dimension unrolled by
// so many (the loads of that many slices issued before their products).
template <int kKeys, int kQs, int kWarps, int kUnroll>
__global__ void __launch_bounds__(kWarps * 32, 1) causal_backward_kv_ahead_kernel(const CausalAttention a) {
  using S = Kv<kKeys, kQs, kWarps>;
  static_assert(kQs <= S::kThreads, "a thread a query's lse and delta");
  extern __shared__ __align__(128) uint8_t smem[];
  uint16_t* ks = reinterpret_cast<uint16_t*>(smem);
  uint16_t* vs = ks + kKeys * kStride;
  uint16_t* qs = vs + kKeys * kStride;
  uint16_t* dos = qs + kQs * kStride;
  uint16_t* pt = dos + kQs * kStride;       // P^T [kKeys][kPStride]
  uint16_t* dst = pt + kKeys * S::kPStride;  // dS^T
  float* lse_s = reinterpret_cast<float*>(dst + kKeys * S::kPStride);
  float* delta_s = lse_s + kQs;
  const int64_t T = a.rows;
  const int group = static_cast<int>(a.q_heads / a.kv_heads), kh = static_cast<int>(blockIdx.x);
  const int64_t k0 = static_cast<int64_t>(blockIdx.y) * kKeys;
  const int warp = static_cast<int>(threadIdx.x >> 5), lane = static_cast<int>(threadIdx.x & 31), g = lane >> 2, t = lane & 3;
  const int wm = warp % S::kWM, wn = warp / S::kWM, am = warp % S::kAM, an = warp / S::kAM;
  const int64_t q_blocks = (T + kQs - 1) / kQs, qb0 = k0 / kQs, per_head = q_blocks - qb0, steps = group * per_head;
  const int me = static_cast<int>(threadIdx.x);
  auto head_of = [&](int64_t s) { return static_cast<int64_t>(kh) * group + s / per_head; };
  auto first_of = [&](int64_t s) { return (qb0 + s % per_head) * kQs; };
  load_tile<kKeys, S::kThreads>(ks, a.k + static_cast<int64_t>(kh) * T * kD, k0, T);
  load_tile<kKeys, S::kThreads>(vs, a.v + static_cast<int64_t>(kh) * T * kD, k0, T);
  load_tile<kQs, S::kThreads>(qs, a.q + head_of(0) * T * kD, first_of(0), T);
  cp_async_commit();  // K, V and the first block's Q
  load_tile<kQs, S::kThreads>(dos, a.d_o + head_of(0) * T * kD, first_of(0), T);
  cp_async_commit();  // its dO
  if (me < kQs) {
    const int64_t h = head_of(0), row = first_of(0) + me;
    lse_s[me] = row < T ? a.lse[h * T + row] : INFINITY;  // a row past the trajectory: p = 0
    delta_s[me] = row < T ? a.delta[h * T + row] : 0.0f;
  }
  float dv[2][S::kAD][4], dk[2][S::kAD][4];
#pragma unroll
  for (int mt = 0; mt < 2; ++mt)
#pragma unroll
    for (int n = 0; n < S::kAD; ++n)
#pragma unroll
      for (int i = 0; i < 4; ++i) dv[mt][n][i] = dk[mt][n][i] = 0.0f;
  const float c = a.scale * kLog2e;
  const int qn0 = wn * (kQs / S::kWN);
  for (int64_t s = 0; s < steps; ++s) {
    const int64_t q0 = first_of(s);
    cp_async_wait_group<1>();  // K, V and this block's Q (its dO may still be on its way)
    __syncthreads();           // and its lse and delta
    float st[S::kSN][4], dpt[S::kSN][4];
#pragma unroll
    for (int n = 0; n < S::kSN; ++n)
#pragma unroll
      for (int i = 0; i < 4; ++i) st[n][i] = dpt[n][i] = 0.0f;
#pragma unroll(kUnroll)
    for (int kk = 0; kk < kD / 16; ++kk) {
      uint32_t ka[4];
      ldsm_x4(ka, a_at(ks, kStride, wm * 16, kk * 16, lane));
#pragma unroll
      for (int n2 = 0; n2 < S::kSN / 2; ++n2) {
        uint32_t qf[4];
        ldsm_x4(qf, bn_at(qs, kStride, qn0 + n2 * 16, kk * 16, lane));
        mma(st[2 * n2], ka, qf[0], qf[1]);
        mma(st[2 * n2 + 1], ka, qf[2], qf[3]);
      }
    }
    cp_async_wait_group<0>();  // this block's dO
    __syncthreads();
#pragma unroll(kUnroll)
    for (int kk = 0; kk < kD / 16; ++kk) {
      uint32_t va[4];
      ldsm_x4(va, a_at(vs, kStride, wm * 16, kk * 16, lane));
#pragma unroll
      for (int n2 = 0; n2 < S::kSN / 2; ++n2) {
        uint32_t of[4];
        ldsm_x4(of, bn_at(dos, kStride, qn0 + n2 * 16, kk * 16, lane));
        mma(dpt[2 * n2], va, of[0], of[1]);
        mma(dpt[2 * n2 + 1], va, of[2], of[3]);
      }
    }
    const bool diagonal = q0 < k0 + kKeys - 1;  // some query of the block before some key
#pragma unroll
    for (int n = 0; n < S::kSN; ++n) {
#pragma unroll
      for (int r = 0; r < 2; ++r) {
        const int key_l = wm * 16 + g + r * 8, q_l = qn0 + n * 8 + 2 * t;
        float p[2], ds[2];
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          float v = exp2f(fmaf(st[n][2 * r + e], c, -lse_s[q_l + e]));  // (one rounding, as the query backward's: the same p)
          if (diagonal && q0 + q_l + e < k0 + key_l) v = 0.0f;
          p[e] = v;
          ds[e] = v * (dpt[n][2 * r + e] - delta_s[q_l + e]);
        }
        *reinterpret_cast<uint32_t*>(pt + key_l * S::kPStride + q_l) = pack2(p[0], p[1]);
        *reinterpret_cast<uint32_t*>(dst + key_l * S::kPStride + q_l) = pack2(ds[0], ds[1]);
      }
    }
    __syncthreads();  // P^T and dS^T in every warp's view; every read of lse and delta done
#pragma unroll
    for (int kk = 0; kk < kQs / 16; ++kk) {
      uint32_t da[2][4];
#pragma unroll
      for (int mt = 0; mt < 2; ++mt) ldsm_x4(da[mt], a_at(dst, S::kPStride, am * 32 + mt * 16, kk * 16, lane));
#pragma unroll
      for (int d2 = 0; d2 < S::kAD / 2; ++d2) {
        uint32_t qf[4];
        ldsm_x4_t(qf, bk_at(qs, kStride, kk * 16, an * (kD / S::kAN) + d2 * 16, lane));
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
          mma(dk[mt][2 * d2], da[mt], qf[0], qf[1]);
          mma(dk[mt][2 * d2 + 1], da[mt], qf[2], qf[3]);
        }
      }
    }
    __syncthreads();  // every warp done with this block's Q
    const bool more = s + 1 < steps;
    float lse_next = 0.0f, delta_next = 0.0f;
    if (more) {
      const int64_t h = head_of(s + 1), q1 = first_of(s + 1);
      load_tile<kQs, S::kThreads>(qs, a.q + h * T * kD, q1, T);
      if (me < kQs) {
        lse_next = q1 + me < T ? a.lse[h * T + q1 + me] : INFINITY;
        delta_next = q1 + me < T ? a.delta[h * T + q1 + me] : 0.0f;
      }
    }
    cp_async_commit();  // the next block's Q (an empty group past the last block: the waits count the same)
#pragma unroll
    for (int kk = 0; kk < kQs / 16; ++kk) {
      uint32_t pa[2][4];
#pragma unroll
      for (int mt = 0; mt < 2; ++mt) ldsm_x4(pa[mt], a_at(pt, S::kPStride, am * 32 + mt * 16, kk * 16, lane));
#pragma unroll
      for (int d2 = 0; d2 < S::kAD / 2; ++d2) {
        uint32_t of[4];
        ldsm_x4_t(of, bk_at(dos, kStride, kk * 16, an * (kD / S::kAN) + d2 * 16, lane));
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
          mma(dv[mt][2 * d2], pa[mt], of[0], of[1]);
          mma(dv[mt][2 * d2 + 1], pa[mt], of[2], of[3]);
        }
      }
    }
    __syncthreads();  // every warp done with this block's dO and P^T
    if (more) {
      load_tile<kQs, S::kThreads>(dos, a.d_o + head_of(s + 1) * T * kD, first_of(s + 1), T);
      if (me < kQs) {
        lse_s[me] = lse_next;
        delta_s[me] = delta_next;
      }
    }
    cp_async_commit();  // the next block's dO
  }
#pragma unroll
  for (int mt = 0; mt < 2; ++mt)
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      const int64_t key = k0 + am * 32 + mt * 16 + g + r * 8;
      if (key >= T) continue;
      float* dk_row = a.d_k + (static_cast<int64_t>(kh) * T + key) * kD;
      float* dv_row = a.d_v + (static_cast<int64_t>(kh) * T + key) * kD;
#pragma unroll
      for (int n = 0; n < S::kAD; ++n) {
        const int col = an * (kD / S::kAN) + n * 8 + 2 * t;
        *reinterpret_cast<float2*>(dk_row + col) = make_float2(dk[mt][n][2 * r] * a.scale, dk[mt][n][2 * r + 1] * a.scale);
        *reinterpret_cast<float2*>(dv_row + col) = make_float2(dv[mt][n][2 * r], dv[mt][n][2 * r + 1]);
      }
    }
}

// ---- the query backward -----------------------------------------------------------------------------------------
template <int kQs, int kKeys, int kWarps>
struct Qb {
  static constexpr int kThreads = kWarps * 32;
  static constexpr int kWM = kQs / 16, kWN = kWarps / kWM, kSN = kKeys / kWN / 8;  // the warps over S [kQs, kKeys]
  static constexpr int kAD = kD / kWN / 8;                                       // dQ: 16 rows x 256 / kWN columns a warp
  static constexpr int kSStride = kKeys + 8;
  static constexpr size_t kSmem = (static_cast<size_t>(2 * kQs + 2 * kKeys) * kStride + static_cast<size_t>(kQs) * kSStride) * 2;
  static_assert(kWM * kWN == kWarps && kSN % 2 == 0 && kAD % 2 == 0, "the warps' tiles");
};

// kUnroll: dP's loop over the head dimension unrolled by so many (the same bits whatever it is)
template <int kQs, int kKeys, int kWarps, int kUnroll>
__global__ void __launch_bounds__(kWarps * 32, 1) causal_backward_q_kernel(const CausalAttention a) {
  using S = Qb<kQs, kKeys, kWarps>;
  extern __shared__ __align__(128) uint8_t smem[];
  uint16_t* qs = reinterpret_cast<uint16_t*>(smem);
  uint16_t* dos = qs + kQs * kStride;
  uint16_t* ks = dos + kQs * kStride;
  uint16_t* vs = ks + kKeys * kStride;
  uint16_t* dss = vs + kKeys * kStride;  // dS [kQs][kSStride]
  const int64_t T = a.rows;
  const int group = static_cast<int>(a.q_heads / a.kv_heads), h = static_cast<int>(blockIdx.x), kh = h / group;
  const int64_t count = a.q_count > 0 ? a.q_count : T - a.q_first, end = a.q_first + count;  // the rows of d_q
  const int64_t blocks = (count + kQs - 1) / kQs;
  const int64_t q0 = a.q_first + (blocks - 1 - static_cast<int64_t>(blockIdx.y)) * kQs;  // every head's rows that see the most keys first
  const int warp = static_cast<int>(threadIdx.x >> 5), lane = static_cast<int>(threadIdx.x & 31), g = lane >> 2, t = lane & 3;
  const int wm = warp % S::kWM, wn = warp / S::kWM;
  const uint16_t* K = a.k + static_cast<int64_t>(kh) * T * kD;
  const uint16_t* V = a.v + static_cast<int64_t>(kh) * T * kD;
  load_tile<kQs, S::kThreads>(qs, a.q + static_cast<int64_t>(h) * T * kD, q0, end);
  load_tile<kQs, S::kThreads>(dos, a.d_o + static_cast<int64_t>(h) * T * kD, q0, end);
  cp_async_commit();
  const int64_t row[2] = {q0 + wm * 16 + g, q0 + wm * 16 + g + 8};
  float lse[2], delta[2];
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    const bool valid = row[r] < end;
    lse[r] = valid ? a.lse[static_cast<int64_t>(h) * T + row[r]] : INFINITY;
    delta[r] = valid ? a.delta[static_cast<int64_t>(h) * T + row[r]] : 0.0f;
  }
  float dq[S::kAD][4];
#pragma unroll
  for (int n = 0; n < S::kAD; ++n)
#pragma unroll
    for (int i = 0; i < 4; ++i) dq[n][i] = 0.0f;
  const float c = a.scale * kLog2e;
  const int64_t last = (q0 + kQs < end ? q0 + kQs : end) - 1, key_blocks = last / kKeys + 1;
  const int kn0 = wn * (kKeys / S::kWN);
  // The key blocks' loads behind the products: a block's V first (dP reads it), then its K (S and dQ read it); the
  // next block's V is read while this one's S, dS and dQ are computed, its K while its dP is. The warp's queries'
  // fragments stay in registers for every block. (The products and their sums are the same: the same bits.)
  load_tile<kKeys, S::kThreads>(vs, V, 0, T);
  cp_async_commit();
  load_tile<kKeys, S::kThreads>(ks, K, 0, T);
  cp_async_commit();
  cp_async_wait_group<2>();  // the queries and their output's adjoint
  __syncthreads();
  uint32_t qreg[kD / 16][4];
#pragma unroll
  for (int kk = 0; kk < kD / 16; ++kk) ldsm_x4(qreg[kk], a_at(qs, kStride, wm * 16, kk * 16, lane));
  for (int64_t kb = 0; kb < key_blocks; ++kb) {
    const int64_t k0 = kb * kKeys;
    const bool more = kb + 1 < key_blocks;
    cp_async_wait_group<1>();  // this block's V (its K may still be on its way)
    __syncthreads();
    float s[S::kSN][4], dp[S::kSN][4];
#pragma unroll
    for (int n = 0; n < S::kSN; ++n)
#pragma unroll
      for (int i = 0; i < 4; ++i) s[n][i] = dp[n][i] = 0.0f;
#pragma unroll(kUnroll)
    for (int kk = 0; kk < kD / 16; ++kk) {
      uint32_t oa[4];
      ldsm_x4(oa, a_at(dos, kStride, wm * 16, kk * 16, lane));
#pragma unroll
      for (int n2 = 0; n2 < S::kSN / 2; ++n2) {
        uint32_t vf[4];
        ldsm_x4(vf, bn_at(vs, kStride, kn0 + n2 * 16, kk * 16, lane));
        mma(dp[2 * n2], oa, vf[0], vf[1]);
        mma(dp[2 * n2 + 1], oa, vf[2], vf[3]);
      }
    }
    __syncthreads();  // every warp done with this block's V
    if (more) load_tile<kKeys, S::kThreads>(vs, V, k0 + kKeys, T);
    cp_async_commit();  // (an empty group past the last block: the waits count the same)
    cp_async_wait_group<1>();  // this block's K
    __syncthreads();
#pragma unroll
    for (int kk = 0; kk < kD / 16; ++kk) {
#pragma unroll
      for (int n2 = 0; n2 < S::kSN / 2; ++n2) {
        uint32_t kf[4];
        ldsm_x4(kf, bn_at(ks, kStride, kn0 + n2 * 16, kk * 16, lane));
        mma(s[2 * n2], qreg[kk], kf[0], kf[1]);
        mma(s[2 * n2 + 1], qreg[kk], kf[2], kf[3]);
      }
    }
    const bool diagonal = k0 + kKeys - 1 > q0;  // some key of the block after some query
#pragma unroll
    for (int n = 0; n < S::kSN; ++n)
#pragma unroll
      for (int r = 0; r < 2; ++r) {
        const int key_l = kn0 + n * 8 + 2 * t;
        float ds[2];
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          float p = exp2f(fmaf(s[n][2 * r + e], c, -lse[r]));  // (the multiply and add in one rounding, written out: the
                                                                // compiler's contraction of "s * c - lse" follows the code around it)
          if (diagonal && k0 + key_l + e > row[r]) p = 0.0f;
          ds[e] = p * (dp[n][2 * r + e] - delta[r]);
        }
        *reinterpret_cast<uint32_t*>(dss + (wm * 16 + g + r * 8) * S::kSStride + key_l) = pack2(ds[0], ds[1]);
      }
    __syncthreads();
#pragma unroll
    for (int kk = 0; kk < kKeys / 16; ++kk) {
      uint32_t da[4];
      ldsm_x4(da, a_at(dss, S::kSStride, wm * 16, kk * 16, lane));
#pragma unroll
      for (int d2 = 0; d2 < S::kAD / 2; ++d2) {
        uint32_t kf[4];
        ldsm_x4_t(kf, bk_at(ks, kStride, kk * 16, wn * (kD / S::kWN) + d2 * 16, lane));
        mma(dq[2 * d2], da, kf[0], kf[1]);
        mma(dq[2 * d2 + 1], da, kf[2], kf[3]);
      }
    }
    __syncthreads();  // every warp done with this block's K and dS
    if (more) load_tile<kKeys, S::kThreads>(ks, K, k0 + kKeys, T);
    cp_async_commit();
  }
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    if (row[r] >= end) continue;
    float* dq_row = a.d_q + (static_cast<int64_t>(h) * count + row[r] - a.q_first) * kD;
#pragma unroll
    for (int n = 0; n < S::kAD; ++n) {
      const int col = wn * (kD / S::kWN) + n * 8 + 2 * t;
      *reinterpret_cast<float2*>(dq_row + col) = make_float2(dq[n][2 * r] * a.scale, dq[n][2 * r + 1] * a.scale);
    }
  }
}

// ---- launches -----------------------------------------------------------------------------------------------------
void check(const char* name) {
  const cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) throw std::runtime_error(std::string(name) + ": " + cudaGetErrorString(err));
}
int device_now() {
  int d = 0;
  cudaGetDevice(&d);
  return d;
}
// The large tiles where a block may take their shared memory (FRT_TRAIN_ATTENTION_TILES=small: the small ones, tests)
bool large_tiles() {
  static const bool forced_small = [] {
    const char* how = std::getenv("FRT_TRAIN_ATTENTION_TILES");
    return how != nullptr && std::string(how) == "small";
  }();
  if (forced_small) return false;
  int bytes = 0;
  cudaDeviceGetAttribute(&bytes, cudaDevAttrMaxSharedMemoryPerBlockOptin, device_now());
  return static_cast<size_t>(bytes) >= Kv<64, 64, 8>::kSmem;
}
template <typename Kernel>
void allow(Kernel kernel, size_t bytes, unsigned& devices, const char* name) {  // the attribute is a device's: once per device
  const int d = device_now();
  if (d < 32 && (devices >> d & 1u)) return;
  if (cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(bytes)) != cudaSuccess)
    throw std::runtime_error(std::string(name) + ": the kernel's shared memory is refused");
  if (d < 32) devices |= 1u << d;
}
void validate(const CausalAttention& a, const char* name) {
  if (a.q_heads <= 0 || a.kv_heads <= 0 || a.q_heads % a.kv_heads != 0) throw std::runtime_error(std::string(name) + ": query heads that are not a multiple of the key heads");
  if (a.q == nullptr || a.k == nullptr || a.v == nullptr || a.d_o == nullptr) throw std::runtime_error(std::string(name) + ": missing inputs");
}
cudaStream_t stream_now() { return static_cast<cudaStream_t>(compute_stream()); }

// A kernel's loop form: the CausalAttention field's, or (-1) the environment variable's, or the default
int form_of(int field, const char* variable, int fallback, std::initializer_list<int> allowed) {
  int form = field;
  if (form < 0) {
    const char* how = std::getenv(variable);
    form = how != nullptr ? std::atoi(how) : fallback;
  }
  for (const int x : allowed)
    if (form == x) return form;
  throw std::runtime_error(std::string("causal attention: ") + variable + " (or its field): " + std::to_string(form) + " is not a form");
}
template <int kWarps, int kKeys, int kUnroll>
void forward_unrolled(const CausalAttention& a) {
  using F = Fwd<kWarps, kKeys>;
  static unsigned devices = 0;
  allow(causal_forward_kernel<kWarps, kKeys, kUnroll>, F::kSmem, devices, "causal_attention_forward_bf16");
  const dim3 grid(static_cast<unsigned>(a.q_heads), static_cast<unsigned>((a.rows + F::kRows - 1) / F::kRows));
  causal_forward_kernel<kWarps, kKeys, kUnroll><<<grid, F::kThreads, F::kSmem, stream_now()>>>(a);
  check("causal_attention_forward_bf16");
}
template <int kWarps, int kKeys>
void forward_with(const CausalAttention& a) {
  const int unroll = form_of(a.fwd_unroll, "FRT_TRAIN_ATTENTION_FWD_UNROLL", 8, {4, 8, 16});
  if (unroll == 8) {
    forward_unrolled<kWarps, kKeys, 8>(a);
  } else if (unroll == 16) {
    forward_unrolled<kWarps, kKeys, 16>(a);
  } else {
    forward_unrolled<kWarps, kKeys, 4>(a);
  }
}
template <int kKeys, int kQs, int kWarps, int kUnroll>
void backward_kv_ahead_with(const CausalAttention& a, dim3 grid) {
  using S = Kv<kKeys, kQs, kWarps>;
  static unsigned devices = 0;
  allow(causal_backward_kv_ahead_kernel<kKeys, kQs, kWarps, kUnroll>, S::kSmem, devices, "causal_attention_backward_bf16 (keys, ahead)");
  causal_backward_kv_ahead_kernel<kKeys, kQs, kWarps, kUnroll><<<grid, S::kThreads, S::kSmem, stream_now()>>>(a);
}
template <int kKeys, int kQs, int kWarps>
void backward_kv_with(const CausalAttention& a) {
  using S = Kv<kKeys, kQs, kWarps>;
  const dim3 grid(static_cast<unsigned>(a.kv_heads), static_cast<unsigned>((a.rows + kKeys - 1) / kKeys));
  const int form = form_of(a.kv_ahead, "FRT_TRAIN_ATTENTION_KV_AHEAD", 2, {0, 1, 2});
  if (form == 1) {
    backward_kv_ahead_with<kKeys, kQs, kWarps, 4>(a, grid);
  } else if (form == 2) {
    backward_kv_ahead_with<kKeys, kQs, kWarps, kD / 16>(a, grid);
  } else {
    static unsigned devices = 0;
    allow(causal_backward_kv_kernel<kKeys, kQs, kWarps>, S::kSmem, devices, "causal_attention_backward_bf16 (keys)");
    causal_backward_kv_kernel<kKeys, kQs, kWarps><<<grid, S::kThreads, S::kSmem, stream_now()>>>(a);
  }
  check("causal_attention_backward_bf16 (keys)");
}
template <int kQs, int kKeys, int kWarps, int kUnroll>
void backward_q_unrolled(const CausalAttention& a) {
  using S = Qb<kQs, kKeys, kWarps>;
  static unsigned devices = 0;
  allow(causal_backward_q_kernel<kQs, kKeys, kWarps, kUnroll>, S::kSmem, devices, "causal_attention_backward_bf16 (queries)");
  const int64_t count = a.q_count > 0 ? a.q_count : a.rows - a.q_first;
  const dim3 grid(static_cast<unsigned>(a.q_heads), static_cast<unsigned>((count + kQs - 1) / kQs));
  causal_backward_q_kernel<kQs, kKeys, kWarps, kUnroll><<<grid, S::kThreads, S::kSmem, stream_now()>>>(a);
  check("causal_attention_backward_bf16 (queries)");
}
template <int kQs, int kKeys, int kWarps>
void backward_q_with(const CausalAttention& a) {
  const int unroll = form_of(a.q_unroll, "FRT_TRAIN_ATTENTION_Q_UNROLL", 16, {2, 4, 16});
  if (unroll == 4) {
    backward_q_unrolled<kQs, kKeys, kWarps, 4>(a);
  } else if (unroll == 16) {
    backward_q_unrolled<kQs, kKeys, kWarps, 16>(a);
  } else {
    backward_q_unrolled<kQs, kKeys, kWarps, 2>(a);
  }
}

}  // namespace

void causal_attention_forward_bf16(const CausalAttention& a) {
  if (a.rows == 0) return;
  validate(a, "causal_attention_forward_bf16");
  if (a.out == nullptr || a.lse == nullptr || a.delta == nullptr) throw std::runtime_error("causal_attention_forward_bf16: missing outputs");
  if (large_tiles()) {
    forward_with<8, 32>(a);
  } else {
    forward_with<4, 16>(a);
  }
}

void causal_attention_backward_kv_bf16(const CausalAttention& a) {
  if (a.rows == 0) return;
  validate(a, "causal_attention_backward_kv_bf16");
  if (a.lse == nullptr || a.delta == nullptr || a.d_k == nullptr || a.d_v == nullptr) throw std::runtime_error("causal_attention_backward_kv_bf16: missing arrays");
  if (large_tiles()) {
    backward_kv_with<64, 64, 8>(a);
  } else {
    backward_kv_with<32, 32, 4>(a);
  }
}

void causal_attention_backward_q_bf16(const CausalAttention& a) {
  if (a.rows == 0) return;
  validate(a, "causal_attention_backward_q_bf16");
  if (a.lse == nullptr || a.delta == nullptr || a.d_q == nullptr) throw std::runtime_error("causal_attention_backward_q_bf16: missing arrays");
  if (a.q_first < 0 || a.q_count < 0 || a.q_first + a.q_count > a.rows || a.q_first >= a.rows) throw std::runtime_error("causal_attention_backward_q_bf16: rows past the trajectory");
  if (large_tiles()) {
    backward_q_with<64, 64, 8>(a);
  } else {
    backward_q_with<32, 32, 4>(a);
  }
}

void causal_attention_backward_bf16(const CausalAttention& a) {
  causal_attention_backward_kv_bf16(a);
  causal_attention_backward_q_bf16(a);
}

}  // namespace kernels
}  // namespace flashrt_train
