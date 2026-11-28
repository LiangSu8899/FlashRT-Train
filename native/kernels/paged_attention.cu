// Attention of a few query tokens per sequence over a paged bf16 key/value cache: the decode step of a rollout (one
// token per sequence) and the verify step of speculative decoding (the last sampled token and the draft tokens), a
// whole batch per launch.
//
// Why a kernel of its own: the keys and values of a long context are read from DRAM once per launch whatever the
// number of query rows that share them. The rows of a block are the query heads of one key/value head (the GQA group)
// times the sequence's query tokens, so a verify step of k draft tokens costs the cache traffic of a decode step.
//
// What the result of a query token depends on (and nothing else): its own query rows, the keys and values below its
// limit, the chunk size and the scale. Not on the batch it runs in, not on the other query tokens of its sequence, not
// on the physical blocks the cache uses:
//   - the key axis is cut at absolute positions (chunks of `chunk` keys, tiles of 32 keys inside a chunk), so a key
//     always sits in the same tile and lane;
//   - a block computes a chunk's partial result (m, l, O) per row; a second kernel combines a row's partials in chunk
//     order;
//   - keys at or above a row's limit enter with probability exactly 0 and never touch the row's m and l.
// So the token decoded alone at a step and the same token verified among draft tokens later get the same bits.
//
// A window (seq_first): a sequence's query tokens see the keys from seq_first on, a multiple of the chunk, and the
// kernel reads nothing below it. The chunks keep their absolute cuts, so the result is that of the sequence without
// its first seq_first keys. For a reader that may look at less than the whole context (a draft head).
//
// Arithmetic per row, per chunk: s = fp32 dot(q, k) over head_dim (tensor cores, fp32 accumulation); z = s * (scale *
// log2 e) in fp32; over the tiles in key order m = running maximum of z over the allowed keys, with l and O rescaled by
// 2^(m_old - m_new) when it rises; p = 2^(z - m) in fp32; l += the tile's sum of p (the four lanes' sums over their 8
// keys in key order, combined pairwise); O += bf16(p) v with fp32 accumulation (tensor cores). Combination over
// chunks in order: m = max, l and O rescaled by 2^(m - m_new) on both sides and added; out = bf16(O / l).
//
// Layouts: q and out [query tokens of all sequences, q_heads, 256] bf16 (q head h * group + g belongs to key/value
// head h); the key of (physical block b, key/value head h, slot s) starts at k + b * block_stride + h * head_stride +
// s * slot_stride (bf16 elements), the value likewise from v; block_table [sequences, table_width] maps a sequence's
// logical block (position / block_size) to the physical block; q_begin [sequences + 1] is the running count of query
// tokens; seq_len [sequences] is the number of keys the sequence's last query token sees (the cache already holds the
// query tokens' own keys: query token i of n sees the first seq_len - (n - 1 - i)).
//
// Structure: one block per (chunk of a sequence, key/value head), four warps; 16 rows per warp, the block's rows
// (16, 32 or 64, by the most query tokens of a sequence) on its first warps, the others only issue loads. The time a
// block takes per 32-key tile is its own work (issuing the loads, the products, the exponentials), not the memory's,
// until the blocks a device runs at once reach its read rate together; shared memory bounds how many run at once.
// Two ways to hold the tiles, the same arithmetic:
//   - two tiles of K and two of V: the next tile of both loads during all of the current one, the shortest time per
//     tile of a block;
//   - one of each: V loads during Q K, the next K from the end of Q K on. About 1.5 times the time per tile, two
//     thirds of the shared memory or less.
// A launch whose blocks all run at once with two tiles takes two; one with more blocks than that takes one, when
// that at least doubles the blocks at once (a long context on a device whose multiprocessor holds one block of two
// tiles). Launches of at most 16 rows take two. tests/native/kernels/test_paged_attention bench times a launch either way.
// Up to 32 rows a group of 16 rows is spread over two warps (k_paged_attention_pair below): the block's four warps
// all work, a thread carries half the accumulators, and a block of 24 rows with two tiles is small enough for a
// multiprocessor to hold two of it; a launch with more blocks than run at once takes that one.
// The chunks of the batch are
// numbered in sequence order by a small kernel first (from the lengths, on the device), so the grid depends only on
// the bounds the caller passes (a captured graph can replay it with other lengths); blocks past the batch's last
// chunk return after one load.
// The blocks take the chunks in sequence order or (chunk_order 2) a chunk of every sequence after another: the pieces
// of one long sequence over its cache, the blocks a device runs at once reading the same keys. A chunk's partial
// result keeps its place in sequence order, so the order is not part of the arithmetic. (On an A800 the update's
// forward takes the same time either way: the kernel there is not bound by where its keys come from.)
#include "kernels/kernels.h"

#include <cuda_bf16.h>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace flashrt_train {
namespace kernels {
namespace {

constexpr int kHeadDim = 256;
constexpr int kKeysPerTile = 32;
constexpr int kSmemStride = kHeadDim + 8;  // bf16 elements per smem row: 528 bytes, rows start in distinct bank groups
constexpr int kTileElems = kKeysPerTile * kSmemStride;
constexpr int kNTiles = kKeysPerTile / 8;   // n8-tiles of S per warp per tile
constexpr int kKSteps = kKeysPerTile / 16;  // k-steps of P V per tile
constexpr int kPieces = kHeadDim / 8;       // 16-byte pieces of a row
constexpr float kLog2e = 1.4426950408889634f;
constexpr int kMergeThreads = kHeadDim / 2;

struct Args {
  const uint16_t* q;
  const uint16_t* k;
  const uint16_t* v;
  const int32_t* block_table;
  const int32_t* q_begin;
  const int32_t* seq_len;
  const int32_t* seq_first;  // null: every sequence from its first key
  int32_t* first_chunk;  // [sequences + 1]: a sequence's first chunk among the batch's; null: every block counts them itself
  int32_t* order;        // null: block x takes the batch's chunk x; else [chunks of the batch]: block x takes chunk order[x]
  const uint16_t* gate;  // null, or [query tokens, gate_pitch]: out = bf16(out sigmoid(gate)), the merge's last step
  int64_t gate_pitch;
  float* part_o;   // [chunk of the batch, kv head, row, 256]
  float* part_ml;  // [chunk of the batch, kv head, row, 2]
  int64_t block_stride, head_stride, slot_stride;
  int32_t sequences, table_width, block_size, chunk, chunk_shift, max_work, q_heads, kv_heads, group, max_rows;
  float scale2;  // scale * log2 e
};

// The chunks a sequence's keys below `limit` fall in, from the chunk of its first attended key.
__device__ __forceinline__ int skipped_chunks(const Args& a, int seq) { return a.seq_first ? a.seq_first[seq] >> a.chunk_shift : 0; }
__device__ __forceinline__ int chunks_below(const Args& a, int seq, int limit) {
  return max(((limit + a.chunk - 1) >> a.chunk_shift) - skipped_chunks(a, seq), 0);
}

// The chunks of the sequences before `seq` (a sequence without query tokens has none): the plan's array, or counted.
__device__ __forceinline__ int chunks_before(const Args& a, int seq) {
  if (a.first_chunk != nullptr) return a.first_chunk[seq];
  int first = 0;
  for (int j = 0; j < seq; ++j) first += a.q_begin[j + 1] > a.q_begin[j] ? chunks_below(a, j, a.seq_len[j]) : 0;
  return first;
}
// The sequence chunk `work` of the batch belongs to and the chunks before that sequence; false past the last chunk.
__device__ __forceinline__ bool chunk_sequence(const Args& a, int work, int& seq, int& before) {
  if (a.first_chunk == nullptr) {  // a few sequences: counted here, without the plan's launch
    int first = 0;
    for (int j = 0; j < a.sequences; ++j) {
      const int n = a.q_begin[j + 1] > a.q_begin[j] ? chunks_below(a, j, a.seq_len[j]) : 0;
      if (work < first + n) {
        seq = j;
        before = first;
        return true;
      }
      first += n;
    }
    return false;
  }
  if (work >= a.first_chunk[a.sequences]) return false;
  seq = 0;
  for (int hi = a.sequences; hi - seq > 1;) {
    const int mid = (seq + hi) >> 1;
    if (a.first_chunk[mid] <= work) {
      seq = mid;
    } else {
      hi = mid;
    }
  }
  while (a.first_chunk[seq + 1] <= work) ++seq;  // sequences without chunks share their start with the next one
  before = a.first_chunk[seq];
  return true;
}

__device__ __forceinline__ float neg_inf() { return __int_as_float(0xff800000); }
__device__ __forceinline__ uint32_t smem_addr(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }

__device__ __forceinline__ void cp_async_16(void* smem, const void* gmem, bool valid) {
  const int src_size = valid ? 16 : 0;  // src_size 0 fills the 16 bytes with zeros without reading
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(smem_addr(smem)), "l"(gmem), "r"(src_size));
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::); }
__device__ __forceinline__ void cp_async_wait_all() { asm volatile("cp.async.wait_group 0;\n" ::); }
// Waits until at most kPending of the thread's latest groups are still on their way.
template <int kPending>
__device__ __forceinline__ void cp_async_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(kPending)); }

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

__device__ __forceinline__ uint32_t pack_bf16x2(float lo, float hi) {
  const uint16_t a = __bfloat16_as_ushort(__float2bfloat16_rn(lo)), b = __bfloat16_as_ushort(__float2bfloat16_rn(hi));
  return static_cast<uint32_t>(a) | (static_cast<uint32_t>(b) << 16);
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
  // fragments of k-step kk + 1 are loaded while k-step kk's products issue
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

// Where a sequence's tiles lie in the cache, a tile after another: the logical block of the next tile's first key and
// its slot, followed by additions (a tile reaches into at most one more block: block_size >= 32), and the physical
// blocks of that block and of the one after it, the latter read from the block table a block ahead of its use. A
// tile's loads then wait on nothing (a division and a table read on the way to every tile's addresses before).
struct TileCursor {
  int block, slot;  // the next tile's first key: block * block_size + slot
  int here, next;   // table[block], table[block + 1] (0 past the table's width)
};
__device__ __forceinline__ TileCursor tile_cursor(const Args& a, const int32_t* table, int key) {
  TileCursor c;
  c.block = key / a.block_size;
  c.slot = key - c.block * a.block_size;
  c.here = table[c.block];
  c.next = c.block + 1 < a.table_width ? table[c.block + 1] : 0;
  return c;
}
__device__ __forceinline__ void advance(const Args& a, const int32_t* table, TileCursor& c) {
  c.slot += kKeysPerTile;
  if (c.slot >= a.block_size) {
    c.slot -= a.block_size;
    ++c.block;
    c.here = c.next;
    c.next = c.block + 1 < a.table_width ? table[c.block + 1] : 0;
  }
}
// The 32 keys of the cursor's tile (key0 its first key) and / or their values into tiles; keys from key_end on are zeros.
template <int kThreads>
__device__ __forceinline__ void load_tile(const Args& a, const TileCursor& c, int64_t head_offset, uint16_t* k_dst, uint16_t* v_dst, int key0,
                                          int key_end) {
  constexpr int kStep = kThreads / kPieces, kPer = kKeysPerTile / kStep;  // a thread's rows: tid / kPieces + i * kStep
  static_assert(kThreads % kPieces == 0 && kKeysPerTile % kStep == 0, "the rows of a tile spread evenly over the threads");
  const int keys = min(kKeysPerTile, key_end - key0);
  const int64_t base0 = static_cast<int64_t>(c.here) * a.block_stride + head_offset;
  const int64_t base1 = static_cast<int64_t>(c.next) * a.block_stride + head_offset;
  const int piece = threadIdx.x % kPieces, r0 = threadIdx.x / kPieces;
#pragma unroll
  for (int i = 0; i < kPer; ++i) {
    const int r = r0 + i * kStep;
    const bool valid = r < keys;
    int slot = c.slot + r;
    int64_t base = base0;
    if (slot >= a.block_size) {
      slot -= a.block_size;
      base = base1;
    }
    const int64_t offset = valid ? base + static_cast<int64_t>(slot) * a.slot_stride + piece * 8 : 0;
    if (k_dst) cp_async_16(k_dst + r * kSmemStride + piece * 8, a.k + offset, valid);
    if (v_dst) cp_async_16(v_dst + r * kSmemStride + piece * 8, a.v + offset, valid);
  }
}

// first_chunk[i] = the chunks of the sequences before i (a sequence without query tokens has none). With an order, the
// batch's chunks a chunk of every sequence after another: chunk k of sequence j (its k-th, the window's skipped ones
// not counted) after the first k of every sequence and chunk k of the sequences before j.
__global__ void k_paged_attention_plan(const Args a) {
  for (int i = threadIdx.x; i <= a.sequences; i += blockDim.x) {
    int first = 0;
    for (int j = 0; j < i; ++j) first += a.q_begin[j + 1] > a.q_begin[j] ? chunks_below(a, j, a.seq_len[j]) : 0;
    a.first_chunk[i] = first;
  }
  if (a.order == nullptr) return;
  __syncthreads();
  const int works = a.first_chunk[a.sequences];
  for (int w = threadIdx.x; w < works; w += blockDim.x) {
    int seq = 0, before = 0;
    chunk_sequence(a, w, seq, before);
    const int k = w - before;
    int at = 0;
    for (int j = 0; j < a.sequences; ++j) at += min(a.first_chunk[j + 1] - a.first_chunk[j], j < seq ? k + 1 : k);
    a.order[at] = w;
  }
}

// The batch's chunk block x of a launch takes (false: none, past the batch's last).
__device__ __forceinline__ bool block_work(const Args& a, int& work) {
  work = blockIdx.x;
  if (a.order == nullptr) return true;
  if (work >= a.first_chunk[a.sequences]) return false;
  work = a.order[work];
  return true;
}

template <int kRows, int kBuffers>
struct Shape {  // four warps to 64 rows; a warp each 16 rows past that (a prefill's long pieces: 128 rows, 8 warps)
  static constexpr int kWarps = kRows <= 64 ? 4 : kRows / 16, kThreads = kWarps * 32, kQElems = kRows * kSmemStride;
  static constexpr size_t kSmemBytes = static_cast<size_t>(kQElems + 2 * kBuffers * kTileElems) * 2;
};

// kRows rows a block (16 a warp, on the first kRows / 16 of its four); kBuffers tiles of K and of V in shared memory
// (2 or 1). Neither changes a row's arithmetic: a row sits in the same lane of the same 16-row product and a tile
// holds the same keys.
template <int kRows, int kBuffers>
__global__ void __launch_bounds__((Shape<kRows, kBuffers>::kThreads), 1) k_paged_attention(const Args a) {
  constexpr int kThreads = Shape<kRows, kBuffers>::kThreads, kQElems = Shape<kRows, kBuffers>::kQElems;
  extern __shared__ __align__(128) uint8_t smem_raw[];
  uint16_t* q_smem = reinterpret_cast<uint16_t*>(smem_raw);
  uint16_t* k_tiles = q_smem + kQElems;  // [kBuffers][kTileElems]
  uint16_t* v_tiles = k_tiles + kBuffers * kTileElems;

  // the block's chunk among the batch's: the last sequence that starts at or before it
  const int head = blockIdx.y;
  int work = 0, seq = 0, before = 0;
  if (!block_work(a, work) || !chunk_sequence(a, work, seq, before)) return;
  const int chunk_index = work - before + skipped_chunks(a, seq);
  const int q0 = a.q_begin[seq], n_q = a.q_begin[seq + 1] - q0;
  const int len = a.seq_len[seq];
  const int key_begin = chunk_index << a.chunk_shift;
  const int key_end = min(key_begin + a.chunk, len);
  const int rows = min(n_q * a.group, kRows);
  const int tiles = (key_end - key_begin + kKeysPerTile - 1) / kKeysPerTile;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, t = lane & 3;
  // the lane's two rows and their limits (0 for rows the sequence does not have: every key masked)
  const bool active = warp * 16 < rows;  // a warp without rows only loads
  const int r_lo = warp * 16 + (lane >> 2), r_hi = r_lo + 8;
  const int lim[2] = {r_lo < rows ? len - (n_q - 1 - r_lo / a.group) : 0, r_hi < rows ? len - (n_q - 1 - r_hi / a.group) : 0};

  {  // the query rows: token-major, the group's heads of this key/value head
    const int piece = tid % kPieces;
    for (int r = tid / kPieces; r < kRows; r += kThreads / kPieces) {
      const bool valid = r < rows;
      const int64_t row = valid ? static_cast<int64_t>(q0 + r / a.group) * a.q_heads + head * a.group + r % a.group : 0;
      cp_async_16(q_smem + r * kSmemStride + piece * 8, a.q + row * kHeadDim + piece * 8, valid);
    }
  }
  const int32_t* table = a.block_table + static_cast<int64_t>(seq) * a.table_width;
  const int64_t head_offset = static_cast<int64_t>(head) * a.head_stride;
  // the cursor of the keys' loads; with one tile the values' loads run a tile behind and have their own
  TileCursor kc = tile_cursor(a, table, key_begin), vc = kc;
  load_tile<kThreads>(a, kc, head_offset, k_tiles, kBuffers == 2 ? v_tiles : nullptr, key_begin, key_end);
  cp_async_commit();
  advance(a, table, kc);

  float m[2] = {neg_inf(), neg_inf()}, l[2] = {0.0f, 0.0f};
  float o[32][4];
#pragma unroll
  for (int n = 0; n < 32; ++n)
#pragma unroll
    for (int i = 0; i < 4; ++i) o[n][i] = 0.0f;
  float s[kNTiles][4];
  const int v_row0 = (lane & 7) + ((lane >> 3) & 1) * 8, v_col0 = (lane >> 4) * 8;

  for (int j = 0; j < tiles; ++j) {
    const int key0 = key_begin + j * kKeysPerTile, buffer = kBuffers == 2 ? (j & 1) : 0;
    uint16_t* k_tile = k_tiles + buffer * kTileElems;
    uint16_t* v_tile = v_tiles + buffer * kTileElems;
    cp_async_wait_all();
    __syncthreads();  // K of tile j visible to every warp; every warp is done with tile j - 1
    if (kBuffers == 2) {  // tile j + 1 into the other buffers, during all of tile j
      if (j + 1 < tiles) {
        load_tile<kThreads>(a, kc, head_offset, k_tiles + (buffer ^ 1) * kTileElems, v_tiles + (buffer ^ 1) * kTileElems, key0 + kKeysPerTile, key_end);
        advance(a, table, kc);
      }
    } else {  // V of tile j, during Q K
      load_tile<kThreads>(a, vc, head_offset, nullptr, v_tile, key0, key_end);
      advance(a, table, vc);
    }
    cp_async_commit();
    if (active) qk_tile(s, q_smem, k_tile, warp, lane);
    if (kBuffers == 1) {
      __syncthreads();  // every warp is done with K of tile j: K of tile j + 1 from here on
      if (j + 1 < tiles) {
        load_tile<kThreads>(a, kc, head_offset, k_tile, nullptr, key0 + kKeysPerTile, key_end);
        advance(a, table, kc);
      }
      cp_async_commit();
    }
    float rescale[2] = {1.0f, 1.0f};
    uint32_t p[kKSteps][4];
    if (active) {
    // base-2 logits and the rows' maxima over the allowed keys of the tile
    float tile_max[2] = {neg_inf(), neg_inf()};
#pragma unroll
    for (int n = 0; n < kNTiles; ++n)
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int h = i >> 1;
        const float z = s[n][i] * a.scale2;
        s[n][i] = z;
        if (key0 + n * 8 + 2 * t + (i & 1) < lim[h]) tile_max[h] = fmaxf(tile_max[h], z);
      }
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      tile_max[h] = fmaxf(tile_max[h], __shfl_xor_sync(0xffffffffu, tile_max[h], 1));
      tile_max[h] = fmaxf(tile_max[h], __shfl_xor_sync(0xffffffffu, tile_max[h], 2));
      if (tile_max[h] > m[h]) {  // false when the row has no allowed key in the tile
        rescale[h] = m[h] == neg_inf() ? 0.0f : exp2f(m[h] - tile_max[h]);
        m[h] = tile_max[h];
      } else {
        rescale[h] = 1.0f;
      }
    }
    if (rescale[0] != 1.0f || rescale[1] != 1.0f) {
#pragma unroll
      for (int n = 0; n < 32; ++n) {
        o[n][0] *= rescale[0];
        o[n][1] *= rescale[0];
        o[n][2] *= rescale[1];
        o[n][3] *= rescale[1];
      }
    }
    // probabilities relative to the running maximum; P fragments: the C layout of n8-tiles 2kk, 2kk+1 is the A layout
    // of k-step kk (keys kk*16 .. +15)
    float part[2] = {0.0f, 0.0f};
#pragma unroll
    for (int kk = 0; kk < kKSteps; ++kk) {
      float pv[2][4];
#pragma unroll
      for (int x = 0; x < 2; ++x) {
        const int n = 2 * kk + x;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const int h = i >> 1;
          const bool on = key0 + n * 8 + 2 * t + (i & 1) < lim[h];
          pv[x][i] = on ? exp2f(s[n][i] - m[h]) : 0.0f;
        }
        part[0] += pv[x][0];
        part[0] += pv[x][1];
        part[1] += pv[x][2];
        part[1] += pv[x][3];
      }
      p[kk][0] = pack_bf16x2(pv[0][0], pv[0][1]);
      p[kk][1] = pack_bf16x2(pv[0][2], pv[0][3]);
      p[kk][2] = pack_bf16x2(pv[1][0], pv[1][1]);
      p[kk][3] = pack_bf16x2(pv[1][2], pv[1][3]);
    }
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      part[h] += __shfl_xor_sync(0xffffffffu, part[h], 1);
      part[h] += __shfl_xor_sync(0xffffffffu, part[h], 2);
      l[h] = l[h] * rescale[h] + part[h];
    }
    }
    if (kBuffers == 1) {
      cp_async_wait<1>();  // V of tile j has arrived; K of tile j + 1 may still be on its way
      __syncthreads();     // V of tile j visible to every warp
    }
    if (!active) continue;
    // O += P V: B = V[keys kk*16.., d n2*16..] via ldmatrix.trans; one x4 covers two n8-tiles of d
    const uint16_t* v_smem = v_tile + v_row0 * kSmemStride + v_col0;
    uint32_t vf[2][4];
    ldmatrix_x4_trans(vf[0], v_smem);
#pragma unroll
    for (int step = 0; step < kKSteps * 16; ++step) {  // (kk, n2) pairs; the next pair's V fragments load during this pair's products
      const int kk = step / 16, n2 = step % 16, buf = step & 1;
      if (step + 1 < kKSteps * 16) {
        const int kk1 = (step + 1) / 16, n21 = (step + 1) % 16;
        ldmatrix_x4_trans(vf[buf ^ 1], v_smem + kk1 * 16 * kSmemStride + n21 * 16);
      }
      mma_bf16(o[2 * n2], p[kk], vf[buf][0], vf[buf][1]);
      mma_bf16(o[2 * n2 + 1], p[kk], vf[buf][2], vf[buf][3]);
    }
  }

  // the chunk's partial result of the block's rows
  const int64_t row0 = (static_cast<int64_t>(work) * a.kv_heads + head) * a.max_rows;
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const int r = h == 0 ? r_lo : r_hi;
    if (r >= rows) continue;
    float* dst = a.part_o + (row0 + r) * kHeadDim + 2 * t;
#pragma unroll
    for (int n = 0; n < 32; ++n) *reinterpret_cast<float2*>(dst + n * 8) = make_float2(o[n][2 * h], o[n][2 * h + 1]);
    if (t == 0) *reinterpret_cast<float2*>(a.part_ml + (row0 + r) * 2) = make_float2(m[h], l[h]);
  }
}

// The same block with a group of 16 rows on two warps instead of one: the first warp of the pair takes the tile's
// first 16 keys of Q K^T and the first 128 output elements of P V, the second the other halves. Every product has the
// operands it has on one warp (a row keeps its lane, a key its place in its 8-key tile), the maximum of a tile is the
// maximum of the two halves, and the second warp continues the first one's sums of p, so a row's bits do not change.
// The pair exchanges through shared memory: the half's maxima, then its P fragment (16 bytes a thread) and (first
// warp, into the second's place) its sums; the maxima and sums lie in the bytes a row's loads leave unused. A thread carries half of the output accumulators. A block of 24
// rows (a verify step of four tokens) with two tiles of K and of V is small enough for a multiprocessor to hold two.
struct Exchange {
  uint32_t p[4];
};

template <int kRows, int kBuffers>
struct PairShape {
  static constexpr int kWarps = 4, kThreads = kWarps * 32, kQElems = kRows * kSmemStride;
  static constexpr size_t kSmemBytes = static_cast<size_t>(kQElems + 2 * kBuffers * kTileElems) * 2 + kThreads * sizeof(Exchange);
};

template <int kRows, int kBuffers>
__global__ void __launch_bounds__((PairShape<kRows, kBuffers>::kThreads), 1) k_paged_attention_pair(const Args a) {
  constexpr int kThreads = PairShape<kRows, kBuffers>::kThreads, kQElems = PairShape<kRows, kBuffers>::kQElems;
  extern __shared__ __align__(128) uint8_t smem_raw[];
  uint16_t* q_smem = reinterpret_cast<uint16_t*>(smem_raw);
  uint16_t* k_tiles = q_smem + kQElems;  // [kBuffers][kTileElems]
  uint16_t* v_tiles = k_tiles + kBuffers * kTileElems;
  Exchange* exchange = reinterpret_cast<Exchange*>(v_tiles + kBuffers * kTileElems);

  const int head = blockIdx.y;
  int work = 0, seq = 0, before = 0;
  if (!block_work(a, work) || !chunk_sequence(a, work, seq, before)) return;
  const int chunk_index = work - before + skipped_chunks(a, seq);
  const int q0 = a.q_begin[seq], n_q = a.q_begin[seq + 1] - q0;
  const int len = a.seq_len[seq];
  const int key_begin = chunk_index << a.chunk_shift;
  const int key_end = min(key_begin + a.chunk, len);
  const int rows = min(n_q * a.group, kRows);
  const int tiles = (key_end - key_begin + kKeysPerTile - 1) / kKeysPerTile;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, t = lane & 3;
  const int rows0 = (warp >> 1) * 16, half = warp & 1;  // the pair's first row; which half of the keys and of the output
  const bool active = rows0 < rows;  // a pair without rows only loads
  const int r_lo = rows0 + (lane >> 2), r_hi = r_lo + 8;
  const int lim[2] = {r_lo < rows ? len - (n_q - 1 - r_lo / a.group) : 0, r_hi < rows ? len - (n_q - 1 - r_hi / a.group) : 0};
  Exchange* mine = exchange + tid;
  const Exchange* other = exchange + (tid ^ 32);
  // two floats a thread in the 16 bytes no load writes at the end of a shared-memory row (thread t: row t / 2): the
  // half's maxima of a tile; then, in the second warp's place, the first warp's sums
  const auto spare = [&](int thread) { return reinterpret_cast<float*>(q_smem + (thread >> 1) * kSmemStride + kHeadDim) + (thread & 1) * 2; };
  float* x_mine = spare(tid);
  float* x_other = spare(tid ^ 32);

  {
    const int piece = tid % kPieces;
    for (int r = tid / kPieces; r < kRows; r += kThreads / kPieces) {
      const bool valid = r < rows;
      const int64_t row = valid ? static_cast<int64_t>(q0 + r / a.group) * a.q_heads + head * a.group + r % a.group : 0;
      cp_async_16(q_smem + r * kSmemStride + piece * 8, a.q + row * kHeadDim + piece * 8, valid);
    }
  }
  const int32_t* table = a.block_table + static_cast<int64_t>(seq) * a.table_width;
  const int64_t head_offset = static_cast<int64_t>(head) * a.head_stride;
  // A tile's addresses from its first key, without k_paged_attention's cursor: the cursor's registers would cost this
  // block a place on the multiprocessor (three of it fit by registers, two with them).
  const auto load_tile = [&](uint16_t* k_dst, uint16_t* v_dst, int key0) {
    const int block0 = key0 / a.block_size, slot0 = key0 - block0 * a.block_size;
    const int keys = min(kKeysPerTile, key_end - key0);
    const int64_t base0 = static_cast<int64_t>(table[block0]) * a.block_stride + head_offset;
    const int64_t base1 = slot0 + keys > a.block_size ? static_cast<int64_t>(table[block0 + 1]) * a.block_stride + head_offset : 0;
    const int piece = tid % kPieces;
    for (int r = tid / kPieces; r < kKeysPerTile; r += kThreads / kPieces) {
      const bool valid = r < keys;
      int slot = slot0 + r;
      int64_t base = base0;
      if (slot >= a.block_size) {
        slot -= a.block_size;
        base = base1;
      }
      const int64_t offset = valid ? base + static_cast<int64_t>(slot) * a.slot_stride + piece * 8 : 0;
      if (k_dst) cp_async_16(k_dst + r * kSmemStride + piece * 8, a.k + offset, valid);
      if (v_dst) cp_async_16(v_dst + r * kSmemStride + piece * 8, a.v + offset, valid);
    }
  };
  load_tile(k_tiles, kBuffers == 2 ? v_tiles : nullptr, key_begin);
  cp_async_commit();

  float m[2] = {neg_inf(), neg_inf()}, l[2] = {0.0f, 0.0f};
  float o[16][4];
#pragma unroll
  for (int n = 0; n < 16; ++n)
#pragma unroll
    for (int i = 0; i < 4; ++i) o[n][i] = 0.0f;
  // Q K^T fragments of the half's 16 keys, P V fragments of the half's 128 output elements
  const uint16_t* a_base = q_smem + (rows0 + (lane & 15)) * kSmemStride + (lane >> 4) * 8;
  const int b_row0 = half * 16 + (lane & 7) + ((lane >> 4) << 3), b_col0 = ((lane >> 3) & 1) * 8;
  const int v_row0 = (lane & 7) + ((lane >> 3) & 1) * 8, v_col0 = (lane >> 4) * 8 + half * (kHeadDim / 2);

  for (int j = 0; j < tiles; ++j) {
    const int key0 = key_begin + j * kKeysPerTile, buffer = kBuffers == 2 ? (j & 1) : 0;
    uint16_t* k_tile = k_tiles + buffer * kTileElems;
    uint16_t* v_tile = v_tiles + buffer * kTileElems;
    cp_async_wait_all();
    __syncthreads();  // K of tile j visible to every warp; every warp is done with tile j - 1
    if (kBuffers == 2) {
      if (j + 1 < tiles) load_tile(k_tiles + (buffer ^ 1) * kTileElems, v_tiles + (buffer ^ 1) * kTileElems, key0 + kKeysPerTile);
    } else {
      load_tile(nullptr, v_tile, key0);
    }
    cp_async_commit();
    float s[2][4];
    float top[2] = {neg_inf(), neg_inf()};
    if (active) {
#pragma unroll
      for (int n = 0; n < 2; ++n)
#pragma unroll
        for (int i = 0; i < 4; ++i) s[n][i] = 0.0f;
      const uint16_t* b_base = k_tile + b_row0 * kSmemStride + b_col0;
      uint32_t af[2][4], bf[2][4];
      ldmatrix_x4(af[0], a_base);
      ldmatrix_x4(bf[0], b_base);
#pragma unroll
      for (int kk = 0; kk < kHeadDim / 16; ++kk) {
        const int buf = kk & 1;
        if (kk + 1 < kHeadDim / 16) {
          ldmatrix_x4(af[buf ^ 1], a_base + (kk + 1) * 16);
          ldmatrix_x4(bf[buf ^ 1], b_base + (kk + 1) * 16);
        }
        mma_bf16(s[0], af[buf], bf[buf][0], bf[buf][1]);
        mma_bf16(s[1], af[buf], bf[buf][2], bf[buf][3]);
      }
      // base-2 logits and the rows' maxima over the allowed keys of the half
#pragma unroll
      for (int n = 0; n < 2; ++n)
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const int h = i >> 1;
          const float z = s[n][i] * a.scale2;
          s[n][i] = z;
          if (key0 + (2 * half + n) * 8 + 2 * t + (i & 1) < lim[h]) top[h] = fmaxf(top[h], z);
        }
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        top[h] = fmaxf(top[h], __shfl_xor_sync(0xffffffffu, top[h], 1));
        top[h] = fmaxf(top[h], __shfl_xor_sync(0xffffffffu, top[h], 2));
        x_mine[h] = top[h];
      }
    }
    __syncthreads();  // the halves' maxima; every warp is done with K of tile j
    if (kBuffers == 1) {
      if (j + 1 < tiles) load_tile(k_tile, nullptr, key0 + kKeysPerTile);
      cp_async_commit();
    }
    float rescale[2] = {1.0f, 1.0f};
    float pv[2][4];
    float part[2] = {0.0f, 0.0f};
    if (active) {
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const float theirs = x_other[h];
        const float tile_max = half == 0 ? fmaxf(top[h], theirs) : fmaxf(theirs, top[h]);
        if (tile_max > m[h]) {  // false when the row has no allowed key in the tile
          rescale[h] = m[h] == neg_inf() ? 0.0f : exp2f(m[h] - tile_max);
          m[h] = tile_max;
        } else {
          rescale[h] = 1.0f;
        }
      }
      if (rescale[0] != 1.0f || rescale[1] != 1.0f) {
#pragma unroll
        for (int n = 0; n < 16; ++n) {
          o[n][0] *= rescale[0];
          o[n][1] *= rescale[0];
          o[n][2] *= rescale[1];
          o[n][3] *= rescale[1];
        }
      }
#pragma unroll
      for (int x = 0; x < 2; ++x) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const int h = i >> 1;
          const bool on = key0 + (2 * half + x) * 8 + 2 * t + (i & 1) < lim[h];
          pv[x][i] = on ? exp2f(s[x][i] - m[h]) : 0.0f;
        }
      }
      mine->p[0] = pack_bf16x2(pv[0][0], pv[0][1]);
      mine->p[1] = pack_bf16x2(pv[0][2], pv[0][3]);
      mine->p[2] = pack_bf16x2(pv[1][0], pv[1][1]);
      mine->p[3] = pack_bf16x2(pv[1][2], pv[1][3]);
      if (half == 0) {  // the lane's sums over its first four keys; the other warp continues them
#pragma unroll
        for (int x = 0; x < 2; ++x) {
          part[0] += pv[x][0];
          part[0] += pv[x][1];
          part[1] += pv[x][2];
          part[1] += pv[x][3];
        }
        x_other[0] = part[0];  // the second warp's maxima have been read above: its place takes the sums it continues
        x_other[1] = part[1];
      }
    }
    if (kBuffers == 1) cp_async_wait<1>();  // V of tile j has arrived; K of tile j + 1 may still be on its way
    __syncthreads();  // the halves' P fragments and sums; V of tile j visible to every warp
    if (!active) continue;
    uint32_t p[2][4];  // [k-step: keys 0..15, 16..31]
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      p[half][i] = mine->p[i];
      p[half ^ 1][i] = other->p[i];
    }
    if (half == 1) {
      part[0] = x_mine[0];
      part[1] = x_mine[1];
#pragma unroll
      for (int x = 0; x < 2; ++x) {
        part[0] += pv[x][0];
        part[0] += pv[x][1];
        part[1] += pv[x][2];
        part[1] += pv[x][3];
      }
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        part[h] += __shfl_xor_sync(0xffffffffu, part[h], 1);
        part[h] += __shfl_xor_sync(0xffffffffu, part[h], 2);
        l[h] = l[h] * rescale[h] + part[h];
      }
    }
    // O += P V over the half's output elements: both k-steps of an element pair, the next fragments loading meanwhile
    const uint16_t* v_smem = v_tile + v_row0 * kSmemStride + v_col0;
    uint32_t vf[2][4];
    ldmatrix_x4_trans(vf[0], v_smem);
#pragma unroll
    for (int step = 0; step < kKSteps * 8; ++step) {
      const int kk = step / 8, n2 = step % 8, buf = step & 1;
      if (step + 1 < kKSteps * 8) {
        const int kk1 = (step + 1) / 8, n21 = (step + 1) % 8;
        ldmatrix_x4_trans(vf[buf ^ 1], v_smem + kk1 * 16 * kSmemStride + n21 * 16);
      }
      mma_bf16(o[2 * n2], p[kk], vf[buf][0], vf[buf][1]);
      mma_bf16(o[2 * n2 + 1], p[kk], vf[buf][2], vf[buf][3]);
    }
  }

  const int64_t row0 = (static_cast<int64_t>(work) * a.kv_heads + head) * a.max_rows;
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const int r = h == 0 ? r_lo : r_hi;
    if (r >= rows) continue;
    float* dst = a.part_o + (row0 + r) * kHeadDim + half * (kHeadDim / 2) + 2 * t;
#pragma unroll
    for (int n = 0; n < 16; ++n) *reinterpret_cast<float2*>(dst + n * 8) = make_float2(o[n][2 * h], o[n][2 * h + 1]);
    if (half == 1 && t == 0) *reinterpret_cast<float2*>(a.part_ml + (row0 + r) * 2) = make_float2(m[h], l[h]);
  }
}

// A row's partials combined in chunk order, normalized and rounded: one block per (row, key/value head, sequence), two
// output elements per thread.
__global__ void __launch_bounds__(kMergeThreads) k_paged_attention_merge(const Args a, uint16_t* __restrict__ out) {
  const int r = blockIdx.x, head = blockIdx.y % a.kv_heads, seq = blockIdx.y / a.kv_heads;
  const int q0 = a.q_begin[seq], n_q = a.q_begin[seq + 1] - q0;
  if (r >= n_q * a.group) return;
  const int token = r / a.group;
  const int limit = a.seq_len[seq] - (n_q - 1 - token);
  const int chunks = limit > 0 ? chunks_below(a, seq, limit) : 0;
  const int64_t stride = static_cast<int64_t>(a.kv_heads) * a.max_rows;
  const int64_t row0 = chunks_before(a, seq) * stride + static_cast<int64_t>(head) * a.max_rows + r;
  const int d = 2 * threadIdx.x;
  float m = neg_inf(), l = 0.0f, o0 = 0.0f, o1 = 0.0f;
  for (int c = 0; c < chunks; ++c) {
    const int64_t row = row0 + c * stride;
    const float2 ml = *reinterpret_cast<const float2*>(a.part_ml + row * 2);
    const float2 oc = *reinterpret_cast<const float2*>(a.part_o + row * kHeadDim + d);
    const float m_new = fmaxf(m, ml.x);
    const float wa = m == neg_inf() ? 0.0f : (m == m_new ? 1.0f : exp2f(m - m_new));
    const float wb = ml.x == m_new ? 1.0f : exp2f(ml.x - m_new);
    l = __fmaf_rn(l, wa, ml.y * wb);
    o0 = __fmaf_rn(o0, wa, oc.x * wb);
    o1 = __fmaf_rn(o1, wa, oc.y * wb);
    m = m_new;
  }
  const int64_t out_row = static_cast<int64_t>(q0 + token) * a.q_heads + head * a.group + r % a.group;
  uint32_t pair = chunks > 0 ? pack_bf16x2(o0 / l, o1 / l) : 0u;
  if (a.gate != nullptr) {  // out sigmoid(gate): the sigmoid rounded to bf16, then the product
    const uint32_t g = *reinterpret_cast<const uint32_t*>(a.gate + static_cast<int64_t>(q0 + token) * a.gate_pitch + (head * a.group + r % a.group) * kHeadDim + d);
    float x[2], s[2];
#pragma unroll
    for (int e = 0; e < 2; ++e) {
      x[e] = __bfloat162float(__ushort_as_bfloat16(static_cast<uint16_t>(pair >> (16 * e))));
      const float gate = __bfloat162float(__ushort_as_bfloat16(static_cast<uint16_t>(g >> (16 * e))));
      s[e] = __bfloat162float(__float2bfloat16_rn(1.0f / (1.0f + expf(-gate))));
    }
    pair = pack_bf16x2(x[0] * s[0], x[1] * s[1]);
  }
  *reinterpret_cast<uint32_t*>(out + out_row * kHeadDim + d) = pair;
}

template <int kRows, int kBuffers>
void launch(const Args& args, cudaStream_t stream) {
  constexpr size_t kSmemBytes = Shape<kRows, kBuffers>::kSmemBytes;
  static bool attribute_set[64] = {};  // the attribute belongs to a device's context: once per device (and per shape)
  int device = 0;
  cudaGetDevice(&device);
  if (device < 0 || device >= 64 || !attribute_set[device]) {
    if (cudaFuncSetAttribute(k_paged_attention<kRows, kBuffers>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(kSmemBytes)) != cudaSuccess) {
      throw std::runtime_error("paged attention: cannot reserve " + std::to_string(kSmemBytes) + " bytes of shared memory");
    }
    if (device >= 0 && device < 64) attribute_set[device] = true;
  }
  const dim3 grid(static_cast<unsigned>(args.max_work), static_cast<unsigned>(args.kv_heads));
  k_paged_attention<kRows, kBuffers><<<grid, Shape<kRows, kBuffers>::kThreads, kSmemBytes, stream>>>(args);
}

template <int kRows, int kBuffers>
void launch_pair(const Args& args, cudaStream_t stream) {
  constexpr size_t kSmemBytes = PairShape<kRows, kBuffers>::kSmemBytes;
  static bool attribute_set[64] = {};
  int device = 0;
  cudaGetDevice(&device);
  if (device < 0 || device >= 64 || !attribute_set[device]) {
    if (cudaFuncSetAttribute(k_paged_attention_pair<kRows, kBuffers>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(kSmemBytes)) !=
        cudaSuccess) {
      throw std::runtime_error("paged attention: cannot reserve " + std::to_string(kSmemBytes) + " bytes of shared memory");
    }
    if (device >= 0 && device < 64) attribute_set[device] = true;
  }
  const dim3 grid(static_cast<unsigned>(args.max_work), static_cast<unsigned>(args.kv_heads));
  k_paged_attention_pair<kRows, kBuffers><<<grid, PairShape<kRows, kBuffers>::kThreads, kSmemBytes, stream>>>(args);
}

// The shared memory a block of the current device may take.
size_t max_smem_per_block() {
  static int64_t known[64] = {};
  int device = 0;
  cudaGetDevice(&device);
  if (device < 0 || device >= 64) return 0;
  if (known[device] == 0) {
    int bytes = 0;
    cudaDeviceGetAttribute(&bytes, cudaDevAttrMaxSharedMemoryPerBlockOptin, device);
    known[device] = bytes;
  }
  return static_cast<size_t>(known[device]);
}

// The blocks of `block_bytes` of shared memory the current device runs at once (0: unknown).
int64_t blocks_at_once(size_t block_bytes) {
  static int64_t processors[64] = {}, shared[64] = {};  // per device
  int device = 0;
  cudaGetDevice(&device);
  if (device < 0 || device >= 64) return 0;
  if (processors[device] == 0) {
    int count = 0, bytes = 0;
    if (cudaDeviceGetAttribute(&count, cudaDevAttrMultiProcessorCount, device) != cudaSuccess ||
        cudaDeviceGetAttribute(&bytes, cudaDevAttrMaxSharedMemoryPerMultiprocessor, device) != cudaSuccess || count <= 0) {
      return 0;
    }
    shared[device] = bytes;
    processors[device] = count;
  }
  return processors[device] * std::max<int64_t>(1, shared[device] / static_cast<int64_t>(block_bytes));
}

// The blocks of the two-warp kernel the current device runs at once: what a multiprocessor's shared memory and its
// registers (65536) both hold (0: unknown).
template <int kRows, int kBuffers>
int64_t pair_blocks_at_once() {
  static int64_t known[64] = {};
  int device = 0;
  cudaGetDevice(&device);
  if (device < 0 || device >= 64) return 0;
  if (known[device] == 0) {
    int count = 0, bytes = 0;
    cudaFuncAttributes attributes;
    if (cudaDeviceGetAttribute(&count, cudaDevAttrMultiProcessorCount, device) != cudaSuccess ||
        cudaDeviceGetAttribute(&bytes, cudaDevAttrMaxSharedMemoryPerMultiprocessor, device) != cudaSuccess || count <= 0 ||
        cudaFuncGetAttributes(&attributes, k_paged_attention_pair<kRows, kBuffers>) != cudaSuccess) {
      return 0;
    }
    const int64_t by_bytes = bytes / static_cast<int64_t>(PairShape<kRows, kBuffers>::kSmemBytes);
    const int64_t by_registers = 65536 / (static_cast<int64_t>(PairShape<kRows, kBuffers>::kThreads) * std::max(attributes.numRegs, 1));
    known[device] = count * std::max<int64_t>(1, std::min(by_bytes, by_registers));
  }
  return known[device];
}

// A bound of the batch's chunks: every sequence ends with at most one partial chunk.
int64_t work_bound(int64_t sequences, int64_t max_total_keys, int64_t chunk) { return max_total_keys / chunk + sequences; }
int64_t partial_rows(int64_t sequences, int64_t kv_heads, int64_t group, int64_t max_q, int64_t max_total_keys, int64_t chunk) {
  return work_bound(sequences, max_total_keys, chunk) * kv_heads * (max_q * group);
}
// the plan's arrays: first_chunk [sequences + 1], then the order [a bound of the batch's chunks]
int64_t plan_bytes(int64_t sequences, int64_t works) { return ((sequences + 1 + works) * static_cast<int64_t>(sizeof(int32_t)) + 63) / 64 * 64; }

}  // namespace

int64_t paged_attention_scratch_bytes(int64_t sequences, int64_t kv_heads, int64_t group, int64_t max_q, int64_t max_total_keys, int64_t chunk) {
  return plan_bytes(sequences, work_bound(sequences, max_total_keys, chunk)) +
         partial_rows(sequences, kv_heads, group, max_q, max_total_keys, chunk) * (kHeadDim + 2) * static_cast<int64_t>(sizeof(float));
}

void paged_attention_bf16(const PagedAttention& p) {
  if (p.sequences <= 0) return;
  if (p.head_dim != kHeadDim) throw std::runtime_error("paged attention: head_dim must be 256");
  if (p.kv_heads <= 0 || p.q_heads % p.kv_heads != 0) throw std::runtime_error("paged attention: q_heads must be a multiple of kv_heads");
  const int64_t group = p.q_heads / p.kv_heads, max_rows = p.max_q * group;
  if (p.max_q <= 0 || max_rows > 128) throw std::runtime_error("paged attention: at most 128 query rows per key/value head (query tokens x group)");
  if (p.chunk < kKeysPerTile || (p.chunk & (p.chunk - 1)) != 0) throw std::runtime_error("paged attention: chunk must be a power of two, at least 32");
  if (p.block_size < kKeysPerTile) throw std::runtime_error("paged attention: block_size must be at least 32");
  if (p.max_total_keys <= 0 || work_bound(p.sequences, p.max_total_keys, p.chunk) > (1ll << 30)) {
    throw std::runtime_error("paged attention: max_total_keys out of range");
  }
  const auto misaligned = [](const void* ptr) { return (reinterpret_cast<uintptr_t>(ptr) & 15u) != 0; };
  if (misaligned(p.q) || misaligned(p.k) || misaligned(p.v) || ((p.block_stride | p.head_stride | p.slot_stride) & 7) != 0) {
    throw std::runtime_error("paged attention: q, k, v and the cache strides must be 16-byte aligned");
  }
  if (p.scratch_bytes < paged_attention_scratch_bytes(p.sequences, p.kv_heads, group, p.max_q, p.max_total_keys, p.chunk)) {
    throw std::runtime_error("paged attention: scratch too small");
  }
  Args a;
  a.q = p.q;
  a.k = p.k;
  a.v = p.v;
  a.block_table = p.block_table;
  a.q_begin = p.q_begin;
  a.seq_len = p.seq_len;
  a.seq_first = p.seq_first;
  a.first_chunk = nullptr;  // (the plan's, below)
  a.order = nullptr;
  a.gate = p.gate;
  a.gate_pitch = p.gate_pitch > 0 ? p.gate_pitch : p.q_heads * p.head_dim;
  a.part_o = reinterpret_cast<float*>(static_cast<char*>(p.scratch) + plan_bytes(p.sequences, work_bound(p.sequences, p.max_total_keys, p.chunk)));
  a.part_ml = a.part_o + partial_rows(p.sequences, p.kv_heads, group, p.max_q, p.max_total_keys, p.chunk) * kHeadDim;
  a.block_stride = p.block_stride;
  a.head_stride = p.head_stride;
  a.slot_stride = p.slot_stride;
  a.sequences = static_cast<int32_t>(p.sequences);
  a.table_width = static_cast<int32_t>(p.table_width);
  a.block_size = static_cast<int32_t>(p.block_size);
  a.chunk = static_cast<int32_t>(p.chunk);
  a.chunk_shift = 0;
  while ((int64_t{1} << a.chunk_shift) < p.chunk) ++a.chunk_shift;
  a.max_work = static_cast<int32_t>(work_bound(p.sequences, p.max_total_keys, p.chunk));
  a.q_heads = static_cast<int32_t>(p.q_heads);
  a.kv_heads = static_cast<int32_t>(p.kv_heads);
  a.group = static_cast<int32_t>(group);
  a.max_rows = static_cast<int32_t>(max_rows);
  a.scale2 = p.scale * kLog2e;
  const cudaStream_t stream = static_cast<cudaStream_t>(p.stream);
  // The order the blocks take the chunks: the caller's, FRT_PAGED_ORDER (experiments), or sequence order. Up to 32
  // sequences in sequence order every block counts the chunks before its own; more, or in chunk order, a small kernel
  // numbers them first.
  const char* const env_order = std::getenv("FRT_PAGED_ORDER");  // read at every launch: an A/B in one process switches it
  const int64_t forced_order = p.chunk_order ? p.chunk_order : env_order ? std::atoll(env_order) : 0;
  const auto plan = [&]() {
    const bool by_chunk = forced_order == 2;
    int32_t* const arrays = static_cast<int32_t*>(p.scratch);
    a.first_chunk = p.sequences > 32 || by_chunk ? arrays : nullptr;
    a.order = by_chunk ? arrays + p.sequences + 1 : nullptr;
    if (a.first_chunk != nullptr) k_paged_attention_plan<<<1, 256, 0, stream>>>(a);
  };
  // The block's shape: the caller's (tests), FRT_PAGED_ROWS / FRT_PAGED_BUFFERS / FRT_PAGED_PAIR (experiments), or picked.
  static const int64_t env_rows = std::getenv("FRT_PAGED_ROWS") ? std::atoll(std::getenv("FRT_PAGED_ROWS")) : 0;
  static const int64_t env_buffers = std::getenv("FRT_PAGED_BUFFERS") ? std::atoll(std::getenv("FRT_PAGED_BUFFERS")) : 0;
  static const int64_t env_pair = std::getenv("FRT_PAGED_PAIR") ? std::atoll(std::getenv("FRT_PAGED_PAIR")) : 0;
  const int64_t forced_rows = p.block_rows ? p.block_rows : env_rows, forced_buffers = p.buffers ? p.buffers : env_buffers;
  // up to 32 rows a group of 16 goes on two warps (the block's four all work); more rows, on one each
  const bool pair = (p.group_warps ? p.group_warps : env_pair) != 1 && max_rows <= 32;
  // the launch's blocks: every sequence ends with a partial chunk or none (the middle of the two), and a tenth
  // more than fit at once before the other way is taken (just past what fits, both take about the same time)
  const int64_t blocks = (p.max_total_keys / p.chunk + (p.sequences + 1) / 2) * p.kv_heads;
  int64_t shape = 16, buffers = 2;
  if (pair) {
    // Two tiles, a multiprocessor holding one block, while the launch's blocks all run at once. Past that, the block
    // a multiprocessor holds two of: of 24 rows with two tiles (a verify step of four tokens), of 32 with one. A
    // launch of more than five times the blocks that run at once reads at the device's rate either way, and there
    // the block with one tile is a little ahead.
    shape = max_rows <= 16 ? 16 : 32;
    const int64_t two = pair_blocks_at_once<32, 2>();
    if (max_rows > 16 && two > 0 && blocks * 10 > two * 11) {
      const int64_t held = max_rows <= 24 ? pair_blocks_at_once<24, 2>() : 0;
      if (held >= 2 * two && blocks <= 5 * held) {
        shape = 24;
      } else if (pair_blocks_at_once<32, 1>() >= 2 * two) {
        buffers = 1;
      }
    }
    if (forced_buffers == 1 || forced_buffers == 2) buffers = forced_buffers;
    if ((forced_rows == 16 || forced_rows == 24 || forced_rows == 32) && forced_rows >= max_rows) shape = forced_rows;
    plan();
    if (shape == 16) {
      buffers == 1 ? launch_pair<16, 1>(a, stream) : launch_pair<16, 2>(a, stream);
    } else if (shape == 24) {
      buffers == 1 ? launch_pair<24, 1>(a, stream) : launch_pair<24, 2>(a, stream);
    } else {
      buffers == 1 ? launch_pair<32, 1>(a, stream) : launch_pair<32, 2>(a, stream);
    }
  } else {
    if (forced_buffers == 1 || forced_buffers == 2) {
      buffers = forced_buffers;
    } else if (max_rows > 16) {
      const int64_t two = blocks_at_once(Shape<64, 2>::kSmemBytes);
      const int64_t one = max_rows <= 32 ? blocks_at_once(Shape<32, 1>::kSmemBytes) : blocks_at_once(Shape<64, 1>::kSmemBytes);
      if (two > 0 && blocks * 10 > two * 11 && one >= 2 * two) buffers = 1;
    }
    // with two tiles the 64-row block is the faster one for 17 to 32 rows as well; with one, the 32-row block
    shape = max_rows <= 16 ? 16 : (max_rows <= 32 && buffers == 1 ? 32 : max_rows <= 64 ? 64 : 128);
    if ((forced_rows == 16 || forced_rows == 32 || forced_rows == 64 || forced_rows == 128) && forced_rows >= max_rows) shape = forced_rows;
    // the 128-row block's two tiles where a block may take their shared memory (the 64-row block's rule otherwise)
    if (shape == 128 && forced_buffers != 1 && forced_buffers != 2) buffers = blocks_at_once(Shape<128, 2>::kSmemBytes) > 0 && max_smem_per_block() >= Shape<128, 2>::kSmemBytes ? 2 : 1;
    plan();
    if (shape == 16) {
      buffers == 1 ? launch<16, 1>(a, stream) : launch<16, 2>(a, stream);
    } else if (shape == 32) {
      buffers == 1 ? launch<32, 1>(a, stream) : launch<32, 2>(a, stream);
    } else if (shape == 64) {
      buffers == 1 ? launch<64, 1>(a, stream) : launch<64, 2>(a, stream);
    } else {
      buffers == 1 ? launch<128, 1>(a, stream) : launch<128, 2>(a, stream);
    }
  }
  const dim3 grid(static_cast<unsigned>(max_rows), static_cast<unsigned>(p.sequences * p.kv_heads));
  k_paged_attention_merge<<<grid, kMergeThreads, 0, stream>>>(a, p.out);
  const cudaError err = cudaGetLastError();
  if (err != cudaSuccess) throw std::runtime_error(std::string("paged attention launch failed: ") + cudaGetErrorString(err));
}

}  // namespace kernels
}  // namespace flashrt_train
