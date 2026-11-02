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
// The sum l runs over 64-key tiles in key order with the running-maximum rescale (l = l * exp(m_old - m_new) + tile
// sum, each tile sum = the four lanes' partials over their 16 keys in key order, combined pairwise); the rescale
// introduces fp32 rounding the two-pass reference does not have, of the size of a GEMM accumulation-order change.
// The forward keeps m, l and count per row for the backward.
//
// Layouts (bf16 row-major): q [batch, rows, head_dim] with rows = q_tokens * heads (token-major, head-minor; every
// head of a token shares the token's mask row), k and v [batch, k_len, head_dim], mask [batch, q_tokens, k_len] bytes
// (1 = attend) or null, out [batch, rows, head_dim]; stats [batch, rows] fp32. head_dim must be 256.
#include "kernels/kernels.h"

#include <cuda_bf16.h>
#include <cuda_runtime_api.h>

#include <cstdint>
#include <stdexcept>
#include <string>

#include "core/profile.h"

namespace flashrt_train {
namespace kernels {
namespace {

constexpr int kHeadDim = 256;
constexpr int kRowsPerBlock = 64;     // query rows per block (4 warps x 16)
constexpr int kKeysPerTile = 64;      // keys per inner tile
constexpr int kWarps = 4;
constexpr int kThreads = kWarps * 32;
constexpr int kSmemStride = kHeadDim + 8;  // bf16 elements per smem row: 528 bytes, rows start in distinct bank groups
constexpr int kTileElems = kKeysPerTile * kSmemStride;
constexpr size_t kSmemBytes = static_cast<size_t>(3) * kTileElems * 2 + 8 * kKeysPerTile;  // Q, K, V tiles + mask tile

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

// Loads a [kKeysPerTile x kHeadDim] bf16 tile (rows `row0`.. of a [rows, head_dim] matrix, zero beyond `rows`) into smem.
__device__ __forceinline__ void load_tile_async(uint16_t* smem, const uint16_t* gmem, int64_t row0, int64_t rows) {
  constexpr int kChunksPerRow = kHeadDim / 8;  // 16-byte chunks
  for (int c = threadIdx.x; c < kKeysPerTile * kChunksPerRow; c += kThreads) {
    const int r = c / kChunksPerRow, piece = c % kChunksPerRow;
    const bool valid = row0 + r < rows;
    const uint16_t* src = valid ? gmem + (row0 + r) * kHeadDim + piece * 8 : gmem;
    cp_async_16(smem + r * kSmemStride + piece * 8, src, valid);
  }
}

// S[row of this warp, keys of the tile] = Q K^T: 8 n8-tiles of fp32 accumulators per warp.
__device__ __forceinline__ void qk_tile(float (&s)[8][4], const uint16_t* q_smem, const uint16_t* k_smem, int warp, int lane) {
  for (int n = 0; n < 8; ++n)
    for (int i = 0; i < 4; ++i) s[n][i] = 0.0f;
  const int g = lane >> 2, t = lane & 3;
  for (int kk = 0; kk < kHeadDim / 16; ++kk) {
    uint32_t a[4];
    // A: rows warp*16 + {0..7 | 8..15}, cols kk*16 + {0..7 | 8..15}
    const int a_row = warp * 16 + (lane & 15), a_col = kk * 16 + (lane >> 4) * 8;
    ldmatrix_x4(a, q_smem + a_row * kSmemStride + a_col);
    for (int n2 = 0; n2 < 4; ++n2) {  // two n8-tiles per ldmatrix.x4
      uint32_t b[4];
      // matrices: (keys n2*16 + 0..7, d kk*16 + 0..7), (keys +0..7, d +8..15), (keys +8..15, d +0..7), (keys +8..15, d +8..15)
      const int b_row = n2 * 16 + (lane & 7) + ((lane >> 4) << 3), b_col = kk * 16 + ((lane >> 3) & 1) * 8;
      ldmatrix_x4(b, k_smem + b_row * kSmemStride + b_col);
      mma_bf16(s[2 * n2], a, b[0], b[1]);
      mma_bf16(s[2 * n2 + 1], a, b[2], b[3]);
    }
  }
  (void)g;
  (void)t;
}

struct RowStats {
  float m, l, count;
};

template <bool kWriteStats>
__global__ void __launch_bounds__(kThreads, 1)
    k_attention_fwd(const uint16_t* __restrict__ q, const uint16_t* __restrict__ k, const uint16_t* __restrict__ v,
                    const uint8_t* __restrict__ mask, uint16_t* __restrict__ out, float* __restrict__ row_max, float* __restrict__ row_sum,
                    float* __restrict__ row_count, float scale, int64_t q_tokens, int64_t heads, int64_t k_len) {
  extern __shared__ __align__(128) uint8_t smem_raw[];
  uint16_t* q_smem = reinterpret_cast<uint16_t*>(smem_raw);
  uint16_t* k_smem = q_smem + kTileElems;
  uint16_t* v_smem = k_smem + kTileElems;
  uint8_t* mask_smem = reinterpret_cast<uint8_t*>(v_smem + kTileElems);  // [8 tokens][64 keys]

  const int64_t rows = q_tokens * heads;
  const int64_t b = blockIdx.y, row0 = static_cast<int64_t>(blockIdx.x) * kRowsPerBlock;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const uint16_t* qb = q + b * rows * kHeadDim;
  const uint16_t* kb = k + b * k_len * kHeadDim;
  const uint16_t* vb = v + b * k_len * kHeadDim;
  const uint8_t* mb = mask ? mask + b * q_tokens * k_len : nullptr;
  const int64_t tiles = (k_len + kKeysPerTile - 1) / kKeysPerTile;
  // the lane's two rows: warp*16 + g and + g + 8; their tokens index the mask tile
  const int r_lo = warp * 16 + g, r_hi = r_lo + 8;
  const int tok_lo = (row0 + r_lo) / heads - row0 / heads, tok_hi = (row0 + r_hi) / heads - row0 / heads;  // 0..7 within the block

  load_tile_async(q_smem, qb, row0, rows);
  cp_async_commit();

  const auto load_mask = [&](int64_t key0) {
    // 8 token rows x 64 keys; keys beyond k_len read as 0 (not allowed); null mask: all 1
    for (int i = threadIdx.x; i < 8 * kKeysPerTile; i += kThreads) {
      const int tok = i / kKeysPerTile, key = i % kKeysPerTile;
      const int64_t token = row0 / heads + tok, kidx = key0 + key;
      uint8_t allowed = 0;
      if (kidx < k_len && token < q_tokens) allowed = mb ? mb[token * k_len + kidx] : 1;
      mask_smem[i] = allowed;
    }
  };

  // ---- pass 1: per-row max, count and the running sum of exponentials ----
  RowStats st[2] = {{-3.4028235e38f, 0.0f, 0.0f}, {-3.4028235e38f, 0.0f, 0.0f}};
  float s[8][4];
  for (int64_t j = 0; j < tiles; ++j) {
    const int64_t key0 = j * kKeysPerTile;
    load_tile_async(k_smem, kb, key0, k_len);
    cp_async_commit();
    load_mask(key0);
    cp_async_wait_all();
    __syncthreads();
    qk_tile(s, q_smem, k_smem, warp, lane);
    // z for the lane's elements: rows r_lo (i = 0, 1) and r_hi (i = 2, 3), keys n*8 + 2t + (i & 1)
    float tile_max[2] = {-3.4028235e38f, -3.4028235e38f}, tile_count[2] = {0.0f, 0.0f};
    bool on[8][4];
    for (int n = 0; n < 8; ++n)
      for (int i = 0; i < 4; ++i) {
        const int key = n * 8 + 2 * t + (i & 1), tok = i < 2 ? tok_lo : tok_hi;
        on[n][i] = mask_smem[tok * kKeysPerTile + key] != 0;
        const float z = bf16_round(bf16_round(s[n][i]) * scale);
        s[n][i] = z;
        if (on[n][i]) {
          tile_max[i >> 1] = z > tile_max[i >> 1] ? z : tile_max[i >> 1];
          tile_count[i >> 1] += 1.0f;
        }
      }
    for (int h = 0; h < 2; ++h) {
      tile_max[h] = fmaxf(tile_max[h], __shfl_xor_sync(0xffffffffu, tile_max[h], 1));
      tile_max[h] = fmaxf(tile_max[h], __shfl_xor_sync(0xffffffffu, tile_max[h], 2));
      tile_count[h] += __shfl_xor_sync(0xffffffffu, tile_count[h], 1);
      tile_count[h] += __shfl_xor_sync(0xffffffffu, tile_count[h], 2);
    }
    for (int h = 0; h < 2; ++h) {
      if (tile_count[h] == 0.0f) continue;  // nothing allowed in this tile for the row: m, l unchanged
      const float m_new = fmaxf(st[h].m, tile_max[h]);
      float part = 0.0f;
      for (int n = 0; n < 8; ++n)
        for (int i = 2 * h; i < 2 * h + 2; ++i) part += on[n][i] ? expf(s[n][i] - m_new) : 0.0f;
      part += __shfl_xor_sync(0xffffffffu, part, 1);
      part += __shfl_xor_sync(0xffffffffu, part, 2);
      st[h].l = (st[h].count > 0.0f ? st[h].l * expf(st[h].m - m_new) : 0.0f) + part;
      st[h].m = m_new;
      st[h].count += tile_count[h];
    }
    __syncthreads();  // before the next tile overwrites k_smem / mask_smem
  }
  if constexpr (kWriteStats) {
    if (t == 0) {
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
  for (int n = 0; n < 32; ++n)
    for (int i = 0; i < 4; ++i) o[n][i] = 0.0f;
  const float uniform = 1.0f / static_cast<float>(k_len);
  for (int64_t j = 0; j < tiles; ++j) {
    const int64_t key0 = j * kKeysPerTile;
    load_tile_async(k_smem, kb, key0, k_len);
    load_tile_async(v_smem, vb, key0, k_len);
    cp_async_commit();
    load_mask(key0);
    cp_async_wait_all();
    __syncthreads();
    qk_tile(s, q_smem, k_smem, warp, lane);
    // P fragments: the C layout of n8-tiles 2kk, 2kk+1 is the A layout of k-step kk (keys kk*16 .. +15)
    uint32_t p[4][4];
    for (int kk = 0; kk < 4; ++kk) {
      float pv[2][4];  // [ntile 2kk + x][i]
      for (int x = 0; x < 2; ++x) {
        const int n = 2 * kk + x;
        for (int i = 0; i < 4; ++i) {
          const int key = n * 8 + 2 * t + (i & 1), tok = i < 2 ? tok_lo : tok_hi, h = i >> 1;
          const bool in_range = key0 + key < k_len;
          const bool on = in_range && mask_smem[tok * kKeysPerTile + key] != 0;
          const float z = bf16_round(bf16_round(s[n][i]) * scale);
          float prob;
          if (st[h].count == 0.0f) {
            prob = in_range ? uniform : 0.0f;
          } else {
            prob = on ? expf(z - st[h].m) / st[h].l : 0.0f;
          }
          pv[x][i] = prob;
        }
      }
      // a0 = (row g, k 2t..2t+1) -> ntile 2kk, i 0,1; a1 = (row g+8, k 2t..) -> ntile 2kk, i 2,3;
      // a2 = (row g, k 2t+8..) -> ntile 2kk+1, i 0,1; a3 = (row g+8, k 2t+8..) -> ntile 2kk+1, i 2,3
      p[kk][0] = pack_bf16x2(pv[0][0], pv[0][1]);
      p[kk][1] = pack_bf16x2(pv[0][2], pv[0][3]);
      p[kk][2] = pack_bf16x2(pv[1][0], pv[1][1]);
      p[kk][3] = pack_bf16x2(pv[1][2], pv[1][3]);
    }
    // O += P V: B = V[keys kk*16.., d n*8..] via ldmatrix.trans; x4 covers two n8-tiles of d
    for (int kk = 0; kk < 4; ++kk) {
      for (int n2 = 0; n2 < 16; ++n2) {
        uint32_t bfrag[4];
        // matrices (keys kk*16 + 0..7, d n2*16 + 0..7), (keys +8..15, d +0..7), (keys +0..7, d +8..15), (keys +8..15, d +8..15)
        const int v_row = kk * 16 + (lane & 7) + ((lane >> 3) & 1) * 8, v_col = n2 * 16 + (lane >> 4) * 8;
        ldmatrix_x4_trans(bfrag, v_smem + v_row * kSmemStride + v_col);
        mma_bf16(o[2 * n2], p[kk], bfrag[0], bfrag[1]);
        mma_bf16(o[2 * n2 + 1], p[kk], bfrag[2], bfrag[3]);
      }
    }
    __syncthreads();
  }

  // ---- epilogue: O -> bf16 rows ----
  uint16_t* ob = out + b * rows * kHeadDim;
  for (int n = 0; n < 32; ++n) {
    const int d = n * 8 + 2 * t;
    const int64_t rl = row0 + r_lo, rh = row0 + r_hi;
    if (rl < rows) *reinterpret_cast<uint32_t*>(ob + rl * kHeadDim + d) = pack_bf16x2(o[n][0], o[n][1]);
    if (rh < rows) *reinterpret_cast<uint32_t*>(ob + rh * kHeadDim + d) = pack_bf16x2(o[n][2], o[n][3]);
  }
}

template <bool kWriteStats>
void launch(const uint16_t* q, const uint16_t* k, const uint16_t* v, const uint8_t* mask, uint16_t* out, float* row_max, float* row_sum,
            float* row_count, float scale, int64_t batch, int64_t q_tokens, int64_t heads, int64_t k_len) {
  static bool attribute_set = false;
  if (!attribute_set) {
    if (cudaFuncSetAttribute(k_attention_fwd<kWriteStats>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(kSmemBytes)) !=
        cudaSuccess) {
      throw std::runtime_error("fused attention: cannot reserve " + std::to_string(kSmemBytes) + " bytes of shared memory");
    }
    attribute_set = true;
  }
  const int64_t rows = q_tokens * heads;
  const dim3 grid(static_cast<unsigned>((rows + kRowsPerBlock - 1) / kRowsPerBlock), static_cast<unsigned>(batch));
  const ::flashrt_train::profile::Scope scope("op:", kWriteStats ? "attention_fwd_stats" : "attention_fwd", batch * rows * k_len);
  k_attention_fwd<kWriteStats><<<grid, kThreads, kSmemBytes, static_cast<cudaStream_t>(::flashrt_train::compute_stream())>>>(
      q, k, v, mask, out, row_max, row_sum, row_count, scale, q_tokens, heads, k_len);
  const cudaError err = cudaGetLastError();
  if (err != cudaSuccess) throw std::runtime_error(std::string("fused attention launch failed: ") + cudaGetErrorString(err));
}

}  // namespace

void fused_attention_forward_bf16(const uint16_t* q, const uint16_t* k, const uint16_t* v, const uint8_t* mask, uint16_t* out, float* row_max,
                                  float* row_sum, float* row_count, float scale, int64_t batch, int64_t q_tokens, int64_t heads, int64_t k_len,
                                  int64_t head_dim) {
  if (head_dim != kHeadDim) throw std::runtime_error("fused attention: head_dim must be 256");
  if (heads <= 0 || kRowsPerBlock % heads != 0 || kRowsPerBlock / heads > 8) throw std::runtime_error("fused attention: heads must divide 64 with at most 8 tokens per block");
  if (batch <= 0 || q_tokens <= 0 || k_len <= 0) return;
  if (row_max) {
    launch<true>(q, k, v, mask, out, row_max, row_sum, row_count, scale, batch, q_tokens, heads, k_len);
  } else {
    launch<false>(q, k, v, mask, out, nullptr, nullptr, nullptr, scale, batch, q_tokens, heads, k_len);
  }
}

}  // namespace kernels
}  // namespace flashrt_train
