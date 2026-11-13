// Fused masked attention forward for the joint layers (a prototype: tests/native/test_attention.cpp measures it against
// the GEMM + softmax + GEMM path; the step keeps that path while this kernel is slower). One kernel computes, per 64
// query rows, the row statistics of the scaled logits and the output P V without materializing the [rows, keys]
// logits or probabilities.
//
// Arithmetic (the rounding points of the eager reference):
//   s = fp32 dot(q, k) over head_dim (tensor cores, fp32 accumulation), logit = bf16(s), z = bf16(logit * scale);
//   m = max of z over the allowed keys, l = sum of exp(z - m) over them (see below), count = number of allowed keys;
//   p = bf16(exp(z - m) / l) for allowed keys, 0 otherwise; rows with no allowed key: p = bf16(1 / k_len) for every
//   key < k_len; out = bf16(sum over keys of p * v) with fp32 accumulation.
// The sum l runs over 32-key tiles in key order with the running-maximum rescale (l = l * exp(m_old - m_new) + tile
// sum, each tile sum = the four lanes' partials over their 8 keys in key order, combined pairwise); the rescale
// introduces fp32 rounding the two-pass reference does not have, of the size of a GEMM accumulation-order change.
// The forward keeps m, l and count per row for the backward.
//
// Layouts (bf16 row-major): q [batch, rows, head_dim] with rows = q_tokens * heads (token-major, head-minor; every
// head of a token shares the token's mask row), k and v [batch, k_len, head_dim], mask [batch, q_tokens, k_len] bytes
// (1 = attend) or null, out [batch, rows, head_dim]; stats [batch, rows] fp32. head_dim must be 256.
//
// Structure: 4 warps x 16 rows, one block per SM (the fp32 output accumulator alone is 128 registers per thread);
// 32-key K and V tiles double-buffered with cp.async so the next tile lands while the current one is computed, and
// the fragment loads of one k-step issued during the previous step's products.
//
// Where the time goes (A100, two samples of 8144 x 1018, FRT_ATTN_PROBE bits, see k_attention_fwd): the whole kernel
// 0.81 ms against 0.50 ms for GEMM + softmax + GEMM; pass 1 0.21; the probabilities of pass 2 (expf and the division
// per element, latency-bound at 247 registers) 0.24; the tile loop with every product and probability removed 0.20,
// i.e. each 64-row block streaming the sample's whole K and V through L2 (192 MB per sample); the products
// themselves 0.13. With 128-row blocks (half the K/V traffic, two warps per scheduler) and exp2 with one reciprocal
// per row the kernel reaches 0.78x (two samples) and 0.91x (four samples) of the GEMM path, 0.53x at one sample where
// only 64-row blocks fill the device; the step keeps the GEMM path.
#include "kernels/kernels.h"

#include <cuda_bf16.h>
#include <cuda_runtime_api.h>

#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string>

#include "core/profile.h"

namespace flashrt_train {
namespace kernels {
namespace {

constexpr int kHeadDim = 256;
constexpr int kKeysPerTile = 32;      // keys per inner tile
constexpr int kStages = 2;            // cp.async double buffering of the K / V tiles
constexpr int kSmemStride = kHeadDim + 8;  // bf16 elements per smem row: 528 bytes, rows start in distinct bank groups
constexpr int kTileElems = kKeysPerTile * kSmemStride;
constexpr int kMaxTokens = 16;        // token rows per block at most (128 rows / 8 heads)
constexpr int kMaskBytes = kMaxTokens * kKeysPerTile;
constexpr int kNTiles = kKeysPerTile / 8;   // n8-tiles of S per warp per tile
constexpr int kKSteps = kKeysPerTile / 16;  // k-steps of P V per tile
constexpr float kLog2e = 1.4426950408889634f;

// Block shape: kRows query rows (16 per warp); 64 rows for small grids, 128 when the grid still fills the device.
template <int kRows>
struct Shape {
  static constexpr int kWarps = kRows / 16, kThreads = kWarps * 32, kQElems = kRows * kSmemStride;
  static constexpr size_t kSmemBytes = static_cast<size_t>(kQElems + 2 * kStages * kTileElems) * 2 + kStages * kMaskBytes;
};

__device__ __forceinline__ uint32_t smem_addr(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }

__device__ __forceinline__ void cp_async_16(void* smem, const void* gmem, bool valid) {
  const int src_size = valid ? 16 : 0;  // src_size 0 fills the 16 bytes with zeros without reading
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(smem_addr(smem)), "l"(gmem), "r"(src_size));
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::); }
__device__ __forceinline__ void cp_async_wait_all() { asm volatile("cp.async.wait_group 0;\n" ::); }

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

// Queues a [kTileRows x kHeadDim] bf16 tile (rows `row0`.. of a [rows, head_dim] matrix, zero beyond `rows`) into smem.
template <int kTileRows, int kThreads>
__device__ __forceinline__ void load_tile_async(uint16_t* smem, const uint16_t* gmem, int64_t row0, int64_t rows) {
  constexpr int kChunksPerRow = kHeadDim / 8;  // 16-byte chunks
#pragma unroll
  for (int c = threadIdx.x; c < kTileRows * kChunksPerRow; c += kThreads) {
    const int r = c / kChunksPerRow, piece = c % kChunksPerRow;
    const bool valid = row0 + r < rows;
    const uint16_t* src = valid ? gmem + (row0 + r) * kHeadDim + piece * 8 : gmem;
    cp_async_16(smem + r * kSmemStride + piece * 8, src, valid);
  }
}

// S[16 rows of this warp, 32 keys of the tile] = Q K^T: kNTiles n8-tiles of fp32 accumulators.
__device__ __forceinline__ void qk_tile(float (&s)[kNTiles][4], const uint16_t* q_smem, const uint16_t* k_smem, int warp, int lane) {
#pragma unroll
  for (int n = 0; n < kNTiles; ++n)
#pragma unroll
    for (int i = 0; i < 4; ++i) s[n][i] = 0.0f;
  const int a_row = warp * 16 + (lane & 15), a_col0 = (lane >> 4) * 8;
  const int b_row0 = (lane & 7) + ((lane >> 4) << 3), b_col0 = ((lane >> 3) & 1) * 8;
  const uint16_t* a_base = q_smem + a_row * kSmemStride + a_col0;
  const uint16_t* b_base = k_smem + b_row0 * kSmemStride + b_col0;
  // fragments of k-step kk + 1 are loaded while k-step kk's products issue (ldmatrix latency hidden)
  uint32_t a[2][4], bfr[2][kNTiles / 2][4];
  const auto load_step = [&](int kk, int buf) {
    ldmatrix_x4(a[buf], a_base + kk * 16);
#pragma unroll
    for (int n2 = 0; n2 < kNTiles / 2; ++n2) ldmatrix_x4(bfr[buf][n2], b_base + n2 * 16 * kSmemStride + kk * 16);
  };
  load_step(0, 0);
#pragma unroll
  for (int kk = 0; kk < kHeadDim / 16; ++kk) {
    const int buf = kk & 1;
    if (kk + 1 < kHeadDim / 16) load_step(kk + 1, buf ^ 1);
#pragma unroll
    for (int n2 = 0; n2 < kNTiles / 2; ++n2) {  // one ldmatrix.x4 of K feeds two n8-tiles
      mma_bf16(s[2 * n2], a[buf], bfr[buf][n2][0], bfr[buf][n2][1]);
      mma_bf16(s[2 * n2 + 1], a[buf], bfr[buf][n2][2], bfr[buf][n2][3]);
    }
  }
}

struct RowStats {
  float m, l, count;
};

template <int kRows, bool kWriteStats>
__global__ void __launch_bounds__(Shape<kRows>::kThreads, 1)
    k_attention_fwd(const uint16_t* __restrict__ q, const uint16_t* __restrict__ k, const uint16_t* __restrict__ v,
                    const uint8_t* __restrict__ mask, uint16_t* __restrict__ out, float* __restrict__ row_max, float* __restrict__ row_sum,
                    float* __restrict__ row_count, float scale, int64_t q_tokens, int64_t heads, int64_t k_len, int probe) {
  // probe bits (timing experiments only; FRT_ATTN_PROBE): 1 skip pass 1, 2 constant probabilities, 4 no mask loads,
  // 8 no P V products, 16 no Q K^T in pass 2
  constexpr int kThreads = Shape<kRows>::kThreads, kQElems = Shape<kRows>::kQElems, kRowsPerBlock = kRows;
  extern __shared__ __align__(128) uint8_t smem_raw[];
  uint16_t* q_smem = reinterpret_cast<uint16_t*>(smem_raw);
  uint16_t* k_stage = q_smem + kQElems;                // [kStages][kTileElems]
  uint16_t* v_stage = k_stage + kStages * kTileElems;  // [kStages][kTileElems]
  uint8_t* mask_stage = reinterpret_cast<uint8_t*>(v_stage + kStages * kTileElems);  // [kStages][kMaxTokens][32]

  const int64_t rows = q_tokens * heads;
  const int64_t b = blockIdx.y, row0 = static_cast<int64_t>(blockIdx.x) * kRowsPerBlock;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const uint16_t* qb = q + b * rows * kHeadDim;
  const uint16_t* kb = k + b * k_len * kHeadDim;
  const uint16_t* vb = v + b * k_len * kHeadDim;
  const uint8_t* mb = mask ? mask + b * q_tokens * k_len : nullptr;
  const int64_t tiles = (k_len + kKeysPerTile - 1) / kKeysPerTile;
  const int64_t token0 = row0 / heads;
  const int tokens_per_block = static_cast<int>(kRowsPerBlock / heads);
  // the lane's two rows: warp*16 + g and + g + 8; their tokens index the mask tile
  const int r_lo = warp * 16 + g, r_hi = r_lo + 8;
  const int tok_lo = static_cast<int>((row0 + r_lo) / heads - token0), tok_hi = static_cast<int>((row0 + r_hi) / heads - token0);

  // mask bytes of a tile into a stage: the block's token rows x 32 keys, two bytes per thread; keys beyond k_len (or
  // tokens beyond q_tokens) read as 0
  const auto load_mask = [&](int64_t key0, int stage) {
    const int i = threadIdx.x;
    const int tok = i >> 4, key = (i & 15) * 2;
    if (tok >= tokens_per_block) return;
    const int64_t token = token0 + tok;
    uint8_t m0 = 0, m1 = 0;
    if (token < q_tokens) {
      if (key0 + key < k_len) m0 = mb ? mb[token * k_len + key0 + key] : 1;
      if (key0 + key + 1 < k_len) m1 = mb ? mb[token * k_len + key0 + key + 1] : 1;
    }
    uint8_t* dst = mask_stage + stage * kMaskBytes + tok * kKeysPerTile + key;
    dst[0] = m0;
    dst[1] = m1;
  };
  const bool skip_mask = (probe & 4) != 0;
  // the lane's 8 keys of a row as a bit mask (bit n*2+c <-> key n*8 + 2t + c), from the stage's mask bytes
  const auto lane_mask = [&](int stage, int tok) {
    const uint8_t* mrow = mask_stage + stage * kMaskBytes + tok * kKeysPerTile;
    uint32_t bits = 0;
#pragma unroll
    for (int n = 0; n < kNTiles; ++n)
#pragma unroll
      for (int c = 0; c < 2; ++c) bits |= (mrow[n * 8 + 2 * t + c] != 0 ? 1u : 0u) << (n * 2 + c);
    return bits;
  };

  load_tile_async<kRowsPerBlock, kThreads>(q_smem, qb, row0, rows);
  load_tile_async<kKeysPerTile, kThreads>(k_stage, kb, 0, k_len);
  cp_async_commit();
  if (!skip_mask) load_mask(0, 0);

  // ---- pass 1: per-row max, count and the running sum of exponentials ----
  RowStats st[2] = {{-3.4028235e38f, 0.0f, 0.0f}, {-3.4028235e38f, 0.0f, 0.0f}};
  float s[kNTiles][4];
  for (int64_t j = 0; j < ((probe & 1) ? 0 : tiles); ++j) {
    const int stage = static_cast<int>(j & 1);
    cp_async_wait_all();
    __syncthreads();  // tile j visible to every warp; every warp is done with tile j - 1 (the other stage)
    if (j + 1 < tiles) {
      load_tile_async<kKeysPerTile, kThreads>(k_stage + (stage ^ 1) * kTileElems, kb, (j + 1) * kKeysPerTile, k_len);
      cp_async_commit();
      if (!skip_mask) load_mask((j + 1) * kKeysPerTile, stage ^ 1);
    }
    qk_tile(s, q_smem, k_stage + stage * kTileElems, warp, lane);
    const uint32_t on_lo = lane_mask(stage, tok_lo), on_hi = lane_mask(stage, tok_hi);
    float tile_max[2] = {-3.4028235e38f, -3.4028235e38f}, tile_count[2] = {0.0f, 0.0f};
#pragma unroll
    for (int n = 0; n < kNTiles; ++n)
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int h = i >> 1;
        const bool on = (((h == 0 ? on_lo : on_hi) >> (n * 2 + (i & 1))) & 1u) != 0u;
        const float z = bf16_round(bf16_round(s[n][i]) * scale);
        s[n][i] = z;
        if (on) {
          tile_max[h] = z > tile_max[h] ? z : tile_max[h];
          tile_count[h] += 1.0f;
        }
      }
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      tile_max[h] = fmaxf(tile_max[h], __shfl_xor_sync(0xffffffffu, tile_max[h], 1));
      tile_max[h] = fmaxf(tile_max[h], __shfl_xor_sync(0xffffffffu, tile_max[h], 2));
      tile_count[h] += __shfl_xor_sync(0xffffffffu, tile_count[h], 1);
      tile_count[h] += __shfl_xor_sync(0xffffffffu, tile_count[h], 2);
    }
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      if (tile_count[h] == 0.0f) continue;  // nothing allowed in this tile for the row: m, l unchanged
      const float m_new = fmaxf(st[h].m, tile_max[h]);
      const uint32_t on_bits = h == 0 ? on_lo : on_hi;
      float part = 0.0f;
#pragma unroll
      for (int n = 0; n < kNTiles; ++n)
#pragma unroll
        for (int c = 0; c < 2; ++c) part += ((on_bits >> (n * 2 + c)) & 1u) ? __expf(s[n][2 * h + c] - m_new) : 0.0f;
      part += __shfl_xor_sync(0xffffffffu, part, 1);
      part += __shfl_xor_sync(0xffffffffu, part, 2);
      st[h].l = (st[h].count > 0.0f ? st[h].l * __expf(st[h].m - m_new) : 0.0f) + part;
      st[h].m = m_new;
      st[h].count += tile_count[h];
    }
  }
  if (probe & 1) {
    st[0] = RowStats{0.0f, 1.0f, 1.0f};
    st[1] = st[0];
  }
  if constexpr (kWriteStats) {
    if (t == 0) {
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int64_t r = row0 + (h == 0 ? r_lo : r_hi);
        if (r < rows) {
          row_max[b * rows + r] = st[h].m;
          row_sum[b * rows + r] = st[h].l;
          row_count[b * rows + r] = st[h].count;
        }
      }
    }
  }

  // ---- pass 2: probabilities and P V ----
  float o[32][4];
#pragma unroll
  for (int n = 0; n < 32; ++n)
#pragma unroll
    for (int i = 0; i < 4; ++i) o[n][i] = 0.0f;
  const float uniform = 1.0f / static_cast<float>(k_len);
  // p = exp(z - m) / l evaluated as exp2((z - m) * log2 e) * (1 / l): the same fp32 quantity up to a few ulps (a
  // GEMM-accumulation-order-sized difference before the bf16 rounding of p), at a tenth of the instructions
  const float inv_l[2] = {st[0].count > 0.0f ? 1.0f / st[0].l : 0.0f, st[1].count > 0.0f ? 1.0f / st[1].l : 0.0f};
  __syncthreads();  // pass 1's last tile is done everywhere before stage 0 is refilled
  load_tile_async<kKeysPerTile, kThreads>(k_stage, kb, 0, k_len);
  load_tile_async<kKeysPerTile, kThreads>(v_stage, vb, 0, k_len);
  cp_async_commit();
  if (!skip_mask) load_mask(0, 0);
  const int v_row0 = (lane & 7) + ((lane >> 3) & 1) * 8, v_col0 = (lane >> 4) * 8;
  for (int64_t j = 0; j < tiles; ++j) {
    const int stage = static_cast<int>(j & 1);
    const int64_t key0 = j * kKeysPerTile;
    cp_async_wait_all();
    __syncthreads();
    if (j + 1 < tiles) {
      load_tile_async<kKeysPerTile, kThreads>(k_stage + (stage ^ 1) * kTileElems, kb, key0 + kKeysPerTile, k_len);
      load_tile_async<kKeysPerTile, kThreads>(v_stage + (stage ^ 1) * kTileElems, vb, key0 + kKeysPerTile, k_len);
      cp_async_commit();
      if (!skip_mask) load_mask(key0 + kKeysPerTile, stage ^ 1);
    }
    if (!(probe & 16)) qk_tile(s, q_smem, k_stage + stage * kTileElems, warp, lane);
    const uint32_t on_lo = lane_mask(stage, tok_lo), on_hi = lane_mask(stage, tok_hi);
    // P fragments: the C layout of n8-tiles 2kk, 2kk+1 is the A layout of k-step kk (keys kk*16 .. +15)
    uint32_t p[kKSteps][4];
#pragma unroll
    for (int kk = 0; kk < kKSteps; ++kk) {
      float pv[2][4];  // [ntile 2kk + x][i]
#pragma unroll
      for (int x = 0; x < 2; ++x) {
        const int n = 2 * kk + x;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const int h = i >> 1, key = n * 8 + 2 * t + (i & 1);
          const bool in_range = key0 + key < k_len;
          const bool on = in_range && ((((h == 0 ? on_lo : on_hi) >> (n * 2 + (i & 1))) & 1u) != 0u);
          const float z = bf16_round(bf16_round(s[n][i]) * scale);
          float prob;
          if (probe & 2) {
            prob = z * 0.001f;
          } else if (st[h].count == 0.0f) {
            prob = in_range ? uniform : 0.0f;
          } else {
            prob = on ? exp2f((z - st[h].m) * kLog2e) * inv_l[h] : 0.0f;
          }
          pv[x][i] = prob;
        }
      }
      p[kk][0] = pack_bf16x2(pv[0][0], pv[0][1]);
      p[kk][1] = pack_bf16x2(pv[0][2], pv[0][3]);
      p[kk][2] = pack_bf16x2(pv[1][0], pv[1][1]);
      p[kk][3] = pack_bf16x2(pv[1][2], pv[1][3]);
    }
    // O += P V: B = V[keys kk*16.., d n2*16..] via ldmatrix.trans; one x4 covers two n8-tiles of d
    const uint16_t* v_smem = v_stage + stage * kTileElems + v_row0 * kSmemStride + v_col0;
    uint32_t vf[2][4];
    ldmatrix_x4_trans(vf[0], v_smem);
    if (probe & 8) continue;
#pragma unroll
    for (int step = 0; step < kKSteps * 16; ++step) {  // (kk, n2) pairs; V fragments of the next pair load during this pair's products
      const int kk = step / 16, n2 = step % 16, buf = step & 1;
      if (step + 1 < kKSteps * 16) {
        const int kk1 = (step + 1) / 16, n21 = (step + 1) % 16;
        ldmatrix_x4_trans(vf[buf ^ 1], v_smem + kk1 * 16 * kSmemStride + n21 * 16);
      }
      mma_bf16(o[2 * n2], p[kk], vf[buf][0], vf[buf][1]);
      mma_bf16(o[2 * n2 + 1], p[kk], vf[buf][2], vf[buf][3]);
    }
  }

  // ---- epilogue: O -> bf16 rows ----
  uint16_t* ob = out + b * rows * kHeadDim;
  const int64_t rl = row0 + r_lo, rh = row0 + r_hi;
#pragma unroll
  for (int n = 0; n < 32; ++n) {
    const int d = n * 8 + 2 * t;
    if (rl < rows) *reinterpret_cast<uint32_t*>(ob + rl * kHeadDim + d) = pack_bf16x2(o[n][0], o[n][1]);
    if (rh < rows) *reinterpret_cast<uint32_t*>(ob + rh * kHeadDim + d) = pack_bf16x2(o[n][2], o[n][3]);
  }
}

template <int kRows, bool kWriteStats>
void launch(const uint16_t* q, const uint16_t* k, const uint16_t* v, const uint8_t* mask, uint16_t* out, float* row_max, float* row_sum,
            float* row_count, float scale, int64_t batch, int64_t q_tokens, int64_t heads, int64_t k_len) {
  constexpr size_t kSmemBytes = Shape<kRows>::kSmemBytes;
  static bool attribute_set = false;
  if (!attribute_set) {
    if (cudaFuncSetAttribute(k_attention_fwd<kRows, kWriteStats>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(kSmemBytes)) !=
        cudaSuccess) {
      int grant = 0, device = 0;
      cudaGetDevice(&device);
      cudaDeviceGetAttribute(&grant, cudaDevAttrMaxSharedMemoryPerBlockOptin, device);
      cudaGetLastError();  // the failed attribute call left an error on the thread: clear it before anything else reads it
      throw std::runtime_error("fused attention: this shape needs " + std::to_string(kSmemBytes) +
                               " bytes of shared memory per block and device " + std::to_string(device) +
                               " grants at most " + std::to_string(grant) +
                               " (both block widths of this kernel are above that: the widths differ in how many query "
                               "rows a block holds, not in how a row is accumulated)");
    }
    attribute_set = true;
  }
  const int64_t rows = q_tokens * heads;
  const dim3 grid(static_cast<unsigned>((rows + kRows - 1) / kRows), static_cast<unsigned>(batch));
  const ::flashrt_train::profile::Scope scope("op:", kWriteStats ? "attention_fwd_stats" : "attention_fwd", batch * rows * k_len);
  static const int probe = std::getenv("FRT_ATTN_PROBE") ? std::atoi(std::getenv("FRT_ATTN_PROBE")) : 0;
  k_attention_fwd<kRows, kWriteStats><<<grid, Shape<kRows>::kThreads, kSmemBytes, static_cast<cudaStream_t>(::flashrt_train::compute_stream())>>>(
      q, k, v, mask, out, row_max, row_sum, row_count, scale, q_tokens, heads, k_len, probe);
  const cudaError err = cudaGetLastError();
  if (err != cudaSuccess) throw std::runtime_error(std::string("fused attention launch failed: ") + cudaGetErrorString(err));
}

// The largest dynamic shared-memory block this device will grant on opt-in. It decides whether the 128-row
// shape can run at all: that shape asks for 102400 bytes, and an Ada (sm_89) device caps an opt-in block at
// 101376, so on it cudaFuncSetAttribute fails and the fused path would throw instead of computing. The block
// rows are an occupancy choice, not a rounding point - every row's key tiles are walked in the same order at
// either width - so a device that cannot host the wide shape runs the narrow one. Queried per process, which
// is per device in every user of this kernel (a data-parallel rank is its own process).
inline int shared_memory_optin_limit() {
  static int limit = 0;
  if (!limit) {
    int device = 0;
    cudaGetDevice(&device);
    if (cudaDeviceGetAttribute(&limit, cudaDevAttrMaxSharedMemoryPerBlockOptin, device) != cudaSuccess || limit <= 0) {
      limit = 49152;  // the static default: the narrow shape is the only one that is sure to fit
    }
  }
  return limit;
}

// 128-row blocks halve the K/V streaming and give every scheduler two warps; 64-row blocks when 128-row ones would not
// fill the device (one block per SM either way), and only where the device will grant that shape's shared memory.
template <bool kWriteStats>
void launch_shape(const uint16_t* q, const uint16_t* k, const uint16_t* v, const uint8_t* mask, uint16_t* out, float* row_max, float* row_sum,
                  float* row_count, float scale, int64_t batch, int64_t q_tokens, int64_t heads, int64_t k_len) {
  static int sms = 0;
  if (!sms) {
    int device = 0;
    cudaGetDevice(&device);  // the device this call runs on, not the first one the process could see
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device);
  }
  const int64_t rows = q_tokens * heads, blocks128 = (rows + 127) / 128 * batch;
  static const int force = std::getenv("FRT_ATTN_ROWS") ? std::atoi(std::getenv("FRT_ATTN_ROWS")) : 0;
  const bool wide = force ? force == 128
                          : (blocks128 >= sms && static_cast<size_t>(shared_memory_optin_limit()) >= Shape<128>::kSmemBytes &&
                             128 % heads == 0 && 128 / heads <= kMaxTokens);
  if (wide) {
    launch<128, kWriteStats>(q, k, v, mask, out, row_max, row_sum, row_count, scale, batch, q_tokens, heads, k_len);
  } else {
    launch<64, kWriteStats>(q, k, v, mask, out, row_max, row_sum, row_count, scale, batch, q_tokens, heads, k_len);
  }
}

}  // namespace

void fused_attention_forward_bf16(const uint16_t* q, const uint16_t* k, const uint16_t* v, const uint8_t* mask, uint16_t* out, float* row_max,
                                  float* row_sum, float* row_count, float scale, int64_t batch, int64_t q_tokens, int64_t heads, int64_t k_len,
                                  int64_t head_dim) {
  if (head_dim != kHeadDim) throw std::runtime_error("fused attention: head_dim must be 256");
  if (heads <= 0 || 64 % heads != 0 || 64 / heads > kMaxTokens) {
    throw std::runtime_error("fused attention: heads must divide 64 with at most 16 tokens per block");
  }
  if (batch <= 0 || q_tokens <= 0 || k_len <= 0) return;
  if (row_max) {
    launch_shape<true>(q, k, v, mask, out, row_max, row_sum, row_count, scale, batch, q_tokens, heads, k_len);
  } else {
    launch_shape<false>(q, k, v, mask, out, nullptr, nullptr, nullptr, scale, batch, q_tokens, heads, k_len);
  }
}

}  // namespace kernels
}  // namespace flashrt_train
