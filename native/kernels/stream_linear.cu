// A linear layer over a few rows: y[rows, out] = x[rows, in] w[out, in]^T, bf16 operands, fp32 accumulation.
//
// Why a kernel of its own. A decode step gives a model's projections a handful of rows, so a projection's time is the
// time to read its weights once: its floor is the weights' bytes over the device's read rate
// (benchmarks/native/bench_read_rate), and the general GEMM of a few rows stops short of it. This one does nothing but
// read: a warp owns a slab of output columns, reads their weight rows from memory straight into the registers of the
// tensor-core product (16-byte loads, no shared memory, no barrier between warps) and keeps the products'
// accumulators in registers until the end.
//
// What a row's result depends on (and nothing else): the row, the weights, and the cut of `in` into segments. Not on
// the other rows of the call, not on their number, not on where the row sits among them: the product of a 16-row
// tile computes a row's sums from that row alone, every row of a call sees the same sequence of products, and the
// number of row tiles a warp carries (16, 32 or 64 rows a pass; more rows are more passes) changes which products run
// beside each other and none of their operands. So a row computed alone at a decode step, among draft rows at a verify
// step, or among a prompt's rows gets the same bits (tests/native/kernels/test_stream_linear).
//
// Arithmetic of an element, per segment of `in` (segments are equal, contiguous and a multiple of 32 wide): the fp32
// accumulator starts at 0; for every 32 inputs in order, two products add 16 terms each to it (mma.sync
// m16n8k16, fp32 accumulation): the first the inputs 0-3, 8-11, 16-19, 24-27 of the 32, the second the others.
// (That split is what lets every lane read 16 contiguous bytes: a lane's 8 values feed its 4 slots of the two
// products.) The segments' sums are then added in order, and the result rounded to bf16 (or stored as fp32).
// The number of segments is the caller's, per layer: part of the arithmetic, never a function of the rows.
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

constexpr int kMaxSegments = 8;

struct Args {
  const uint16_t* x;
  const uint16_t* w;
  void* y;
  int64_t in, out;
  int32_t rows, segments, f32_out;
  int32_t alternate;    // some block takes its slabs in more than one turn
};

// D = A (16x16 bf16, row) * B (16x8 bf16, col) + D, fp32.
__device__ __forceinline__ void mma_bf16(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// kRowTiles tiles of 16 rows from row `row0` on, kTiles n8-tiles of output columns per warp, the loads of kDepth
// steps issued together, a group of steps ahead of their products. A block is some teams of `segments` warps: a
// team computes a slab of output columns, each of its warps one segment. The slabs are cut evenly over the grid's
// blocks, and a block's teams take the block's slabs in turns (one turn when the block has a team per slab). None of
// this changes an element's arithmetic.
template <int kRowTiles, int kTiles, int kDepth>
__global__ void k_stream_linear(const Args a, int row0) {
  constexpr int kColumns = 8 * kTiles, kFloats = kRowTiles * kTiles * 4;
  // with segments > 1: [turn parity, when a block takes several][team][segment][lane][row tile][n8-tile][4]
  extern __shared__ float partial[];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, m = lane >> 2, t = lane & 3;
  const int segment = warp % a.segments, team = warp / a.segments, teams = (blockDim.x >> 5) / a.segments;
  const int64_t slabs = (a.out + kColumns - 1) / kColumns;
  const int64_t lo = slabs * blockIdx.x / gridDim.x, hi = slabs * (blockIdx.x + 1) / gridDim.x;
  const int turns = static_cast<int>((hi - lo + teams - 1) / teams);
  const int64_t seg_len = a.in / a.segments;
  const int groups = static_cast<int>(seg_len / (32 * kDepth));
  for (int turn = 0; turn < turns; ++turn) {
    const int64_t n0 = (lo + static_cast<int64_t>(turn) * teams + team) * kColumns;
    const bool live = n0 < hi * kColumns;
    float acc[kRowTiles][kTiles][4];
#pragma unroll
    for (int r = 0; r < kRowTiles; ++r)
#pragma unroll
      for (int j = 0; j < kTiles; ++j)
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[r][j][i] = 0.0f;
    if (live) {
      // the lane's weight rows (one per n8-tile) and its two rows of every row tile; past the end: the last one, unused
      const uint4* wp[kTiles];
#pragma unroll
      for (int j = 0; j < kTiles; ++j) {
        const int64_t n = min(n0 + 8 * j + m, a.out - 1);
        wp[j] = reinterpret_cast<const uint4*>(a.w + n * a.in + segment * seg_len) + t;
      }
      const uint4* xp[kRowTiles][2];
#pragma unroll
      for (int r = 0; r < kRowTiles; ++r)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int64_t row = min(static_cast<int64_t>(row0 + 16 * r + 8 * h + m), static_cast<int64_t>(a.rows - 1));
          xp[r][h] = reinterpret_cast<const uint4*>(a.x + row * a.in + segment * seg_len) + t;
        }
      // 32 inputs a step: the lane's 16 bytes of each weight row and of each of its rows
      uint4 wv[kDepth][kTiles], xv[kDepth][kRowTiles][2];
#pragma unroll
      for (int d = 0; d < kDepth; ++d) {
#pragma unroll
        for (int j = 0; j < kTiles; ++j) wv[d][j] = wp[j][4 * d];
#pragma unroll
        for (int r = 0; r < kRowTiles; ++r) {
          xv[d][r][0] = xp[r][0][4 * d];
          xv[d][r][1] = xp[r][1][4 * d];
        }
      }
      for (int g = 0; g < groups; ++g) {
        uint4 wn[kDepth][kTiles], xn[kDepth][kRowTiles][2];
        const int next = 4 * kDepth * min(g + 1, groups - 1);  // the last group reads its own words again
#pragma unroll
        for (int d = 0; d < kDepth; ++d) {
#pragma unroll
          for (int j = 0; j < kTiles; ++j) wn[d][j] = wp[j][next + 4 * d];
#pragma unroll
          for (int r = 0; r < kRowTiles; ++r) {
            xn[d][r][0] = xp[r][0][next + 4 * d];
            xn[d][r][1] = xp[r][1][next + 4 * d];
          }
        }
#pragma unroll
        for (int d = 0; d < kDepth; ++d) {
#pragma unroll
          for (int r = 0; r < kRowTiles; ++r)
#pragma unroll
            for (int j = 0; j < kTiles; ++j) {
              mma_bf16(acc[r][j], xv[d][r][0].x, xv[d][r][1].x, xv[d][r][0].y, xv[d][r][1].y, wv[d][j].x, wv[d][j].y);
              mma_bf16(acc[r][j], xv[d][r][0].z, xv[d][r][1].z, xv[d][r][0].w, xv[d][r][1].w, wv[d][j].z, wv[d][j].w);
            }
        }
#pragma unroll
        for (int d = 0; d < kDepth; ++d) {
#pragma unroll
          for (int j = 0; j < kTiles; ++j) wv[d][j] = wn[d][j];
#pragma unroll
          for (int r = 0; r < kRowTiles; ++r) {
            xv[d][r][0] = xn[d][r][0];
            xv[d][r][1] = xn[d][r][1];
          }
        }
      }
    }

    if (a.segments > 1) {  // the segments' sums, added in order by the warp of the team's first segment
      // (a turn's sums are read while the next turn's products run: the two turns' sums lie apart)
      float* base = partial + (a.alternate ? static_cast<size_t>(turn & 1) * blockDim.x * kFloats : 0);
      float* mine = base + ((static_cast<size_t>(team) * a.segments + segment) * 32 + lane) * kFloats;
      if (live) {
#pragma unroll
        for (int r = 0; r < kRowTiles; ++r)
#pragma unroll
          for (int j = 0; j < kTiles; ++j)
#pragma unroll
            for (int i = 0; i < 4; ++i) mine[(r * kTiles + j) * 4 + i] = acc[r][j][i];
      }
      __syncthreads();
      if (segment != 0 || !live) continue;
      for (int g = 1; g < a.segments; ++g) {
        const float* other = base + ((static_cast<size_t>(team) * a.segments + g) * 32 + lane) * kFloats;
#pragma unroll
        for (int r = 0; r < kRowTiles; ++r)
#pragma unroll
          for (int j = 0; j < kTiles; ++j)
#pragma unroll
            for (int i = 0; i < 4; ++i) acc[r][j][i] += other[(r * kTiles + j) * 4 + i];
      }
    }
    if (!live) continue;
    // the lane holds columns 2t, 2t + 1 of every n8-tile for its two rows of every row tile
#pragma unroll
    for (int r = 0; r < kRowTiles; ++r)
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int64_t row = row0 + 16 * r + 8 * h + m;
        if (row >= a.rows) continue;
#pragma unroll
        for (int j = 0; j < kTiles; ++j) {
          const int64_t n = n0 + 8 * j + 2 * t;
          if (n >= a.out) continue;
          const float lo_v = acc[r][j][2 * h], hi_v = acc[r][j][2 * h + 1];
          if (a.f32_out) {
            float* dst = static_cast<float*>(a.y) + row * a.out + n;
            dst[0] = lo_v;
            if (n + 1 < a.out) dst[1] = hi_v;
          } else {
            uint16_t* dst = static_cast<uint16_t*>(a.y) + row * a.out + n;  // a row of an odd `out` starts on any 2 bytes
            dst[0] = __bfloat16_as_ushort(__float2bfloat16_rn(lo_v));
            if (n + 1 < a.out) dst[1] = __bfloat16_as_ushort(__float2bfloat16_rn(hi_v));
          }
        }
      }
  }
}

// The same products with the operands' roles exchanged: the weights are the product's 16-row operand (a warp owns a
// slab of 16 output columns, two weight rows a lane) and the call's rows its 8-column operand, kRows tiles of 8 rows a
// pass. A step's two products take the same 16 inputs each, in the same slots, as above: an element's terms and
// their order are the same. A pass of 24 rows is then three products a slab and step where two 16-row tiles take
// four, and 8 rows take half of what a 16-row tile takes.
template <int kRows, int kDepth>
__global__ void k_stream_linear_across(const Args a, int row0) {
  constexpr int kColumns = 16, kFloats = kRows * 4;
  extern __shared__ float partial[];  // with segments > 1: [turn parity, when a block takes several][team][segment][lane][row tile][4]
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int segment = warp % a.segments, team = warp / a.segments, teams = (blockDim.x >> 5) / a.segments;
  const int64_t slabs = (a.out + kColumns - 1) / kColumns;
  const int64_t lo = slabs * blockIdx.x / gridDim.x, hi = slabs * (blockIdx.x + 1) / gridDim.x;
  const int turns = static_cast<int>((hi - lo + teams - 1) / teams);
  const int64_t seg_len = a.in / a.segments;
  const int groups = static_cast<int>(seg_len / (32 * kDepth));
  for (int turn = 0; turn < turns; ++turn) {
    const int64_t n0 = (lo + static_cast<int64_t>(turn) * teams + team) * kColumns;
    const bool live = n0 < hi * kColumns;
    float acc[kRows][4];
#pragma unroll
    for (int r = 0; r < kRows; ++r)
#pragma unroll
      for (int i = 0; i < 4; ++i) acc[r][i] = 0.0f;
    if (live) {
      // the lane's two weight rows (columns g and g + 8 of the slab) and its row of every row tile; past the end: the
      // last one, unused
      const uint4* wp[2];
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int64_t n = min(n0 + 8 * h + g, a.out - 1);
        wp[h] = reinterpret_cast<const uint4*>(a.w + n * a.in + segment * seg_len) + t;
      }
      const uint4* xp[kRows];
#pragma unroll
      for (int r = 0; r < kRows; ++r) {
        const int64_t row = min(static_cast<int64_t>(row0 + 8 * r + g), static_cast<int64_t>(a.rows - 1));
        xp[r] = reinterpret_cast<const uint4*>(a.x + row * a.in + segment * seg_len) + t;
      }
      uint4 wv[kDepth][2], xv[kDepth][kRows];
#pragma unroll
      for (int d = 0; d < kDepth; ++d) {
        wv[d][0] = wp[0][4 * d];
        wv[d][1] = wp[1][4 * d];
#pragma unroll
        for (int r = 0; r < kRows; ++r) xv[d][r] = xp[r][4 * d];
      }
      for (int step = 0; step < groups; ++step) {
        uint4 wn[kDepth][2], xn[kDepth][kRows];
        const int next = 4 * kDepth * min(step + 1, groups - 1);  // the last group reads its own words again
#pragma unroll
        for (int d = 0; d < kDepth; ++d) {
          wn[d][0] = wp[0][next + 4 * d];
          wn[d][1] = wp[1][next + 4 * d];
#pragma unroll
          for (int r = 0; r < kRows; ++r) xn[d][r] = xp[r][next + 4 * d];
        }
#pragma unroll
        for (int d = 0; d < kDepth; ++d) {
#pragma unroll
          for (int r = 0; r < kRows; ++r) {
            mma_bf16(acc[r], wv[d][0].x, wv[d][1].x, wv[d][0].y, wv[d][1].y, xv[d][r].x, xv[d][r].y);
            mma_bf16(acc[r], wv[d][0].z, wv[d][1].z, wv[d][0].w, wv[d][1].w, xv[d][r].z, xv[d][r].w);
          }
        }
#pragma unroll
        for (int d = 0; d < kDepth; ++d) {
          wv[d][0] = wn[d][0];
          wv[d][1] = wn[d][1];
#pragma unroll
          for (int r = 0; r < kRows; ++r) xv[d][r] = xn[d][r];
        }
      }
    }

    if (a.segments > 1) {  // the segments' sums, added in order by the warp of the team's first segment
      float* base = partial + (a.alternate ? static_cast<size_t>(turn & 1) * blockDim.x * kFloats : 0);
      float* mine = base + ((static_cast<size_t>(team) * a.segments + segment) * 32 + lane) * kFloats;
      if (live) {
#pragma unroll
        for (int r = 0; r < kRows; ++r)
#pragma unroll
          for (int i = 0; i < 4; ++i) mine[r * 4 + i] = acc[r][i];
      }
      __syncthreads();
      if (segment != 0 || !live) continue;
      for (int other_segment = 1; other_segment < a.segments; ++other_segment) {
        const float* other = base + ((static_cast<size_t>(team) * a.segments + other_segment) * 32 + lane) * kFloats;
#pragma unroll
        for (int r = 0; r < kRows; ++r)
#pragma unroll
          for (int i = 0; i < 4; ++i) acc[r][i] += other[r * 4 + i];
      }
    }
    if (!live) continue;
    // the lane holds rows 2t, 2t + 1 of every row tile for its two columns
#pragma unroll
    for (int r = 0; r < kRows; ++r)
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int64_t n = n0 + 8 * h + g;
        if (n >= a.out) continue;
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          const int64_t row = row0 + 8 * r + 2 * t + e;
          if (row >= a.rows) continue;
          const float v = acc[r][2 * h + e];
          if (a.f32_out) {
            static_cast<float*>(a.y)[row * a.out + n] = v;
          } else {
            static_cast<uint16_t*>(a.y)[row * a.out + n] = __bfloat16_as_ushort(__float2bfloat16_rn(v));
          }
        }
      }
  }
}

// The same products once more, their operands taken from shared memory. A block owns some slabs of 16 output columns
// (the weights the products' 16-row operand, as in the layout above); a unit is a slab's segment and has a warp. The
// block goes through the segments in chunks of kTileSteps steps: a chunk of every unit's 16 weight rows and of the
// call's rows of every segment comes in through cp.async, kDepth chunks on their way, laid out by step so that a
// lane's 16 bytes of a step are where the layout above reads them from memory: the products and their operands are
// the same, bit for bit. What changes is how the bytes arrive: a load is whole lines of a weight row, nothing waits
// in registers, and the call's rows are read once a block instead of once a warp. The addresses of a thread's loads
// are computed once and stepped: what a chunk costs a multiprocessor besides its bytes is what bounds this kernel.

__device__ __forceinline__ void copy_16_async(uint32_t shared, const void* global) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(shared), "l"(global));
}

template <int kRows, int kDepth, int kTileSteps>
__global__ void k_stream_linear_tiles(const Args a, int row0, int block_slabs) {
  constexpr int kRowBytes = 64 * kTileSteps;        // a chunk of a row
  constexpr int kRowPieces = kRowBytes / 16;
  constexpr int kUnit = 16 * kRowBytes;             // a chunk of a unit's weights
  constexpr int kCall = kRows * 8 * kRowBytes;      // a chunk of the call's rows of this pass, of one segment
  constexpr int kFloats = kRows * 4;
  constexpr int kLoads = 16 * kRowBytes / 512, kCallLoads = 8 * kRows * kRowBytes / 512;  // a lane's, of a chunk
  // [kDepth][units] chunks of weights, then [kDepth + 1][segments] chunks of the call's rows; at a turn's end the
  // segments' sums [unit][lane][kFloats] lie over them
  extern __shared__ __align__(16) unsigned char ring[];
  const int unit = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int units = block_slabs * a.segments, segment = unit % a.segments, slab = unit / a.segments;
  const uint32_t ring_shared = static_cast<uint32_t>(__cvta_generic_to_shared(ring));
  const uint32_t unit_shared = ring_shared + static_cast<uint32_t>(unit) * kUnit;                 // + slot * units * kUnit
  const uint32_t call_shared = ring_shared + static_cast<uint32_t>(kDepth) * units * kUnit + static_cast<uint32_t>(segment) * kCall;  // + slot * segments * kCall
  const int64_t slabs = (a.out + 15) / 16;
  const int64_t lo = slabs * blockIdx.x / gridDim.x, hi = slabs * (blockIdx.x + 1) / gridDim.x;
  const int turns = static_cast<int>((hi - lo + block_slabs - 1) / block_slabs);
  const int chunks = static_cast<int>(a.in / 32) / a.segments / kTileSteps;
  const int64_t row_bytes = a.in * 2, segment_bytes = row_bytes / a.segments;
  // A chunk in 512-byte loads: a load takes kPerLoad rows' chunk, a lane the q-th 16 bytes of row kPerLoad i +
  // (lane / kRowPieces); where a lane's bytes of a step lie is fixed by the products (row * 64 + 16 (q mod 4) into
  // the step q / 4).
  constexpr int kPerLoad = 32 / kRowPieces;
  const int q = lane % kRowPieces, first = lane / kRowPieces;
  const uint32_t weights_to = static_cast<uint32_t>((q >> 2) * 1024 + first * 64 + (q & 3) * 16);
  const uint32_t call_to = static_cast<uint32_t>((q >> 2) * (kRows * 512) + first * 64 + (q & 3) * 16);
  const int64_t stride = kPerLoad * row_bytes;
  constexpr uint32_t kToStride = kPerLoad * 64;
  // the call's rows of a segment are loaded by the warp of the block's first slab (spread over the segment's warps
  // they come no sooner); past the call's rows: whatever lies there, no one's operand
  const int call_loads = slab == 0 ? max(0, min(kCallLoads, (a.rows - row0 - first + kPerLoad - 1) / kPerLoad)) : 0;
  const unsigned char* const call_from = reinterpret_cast<const unsigned char*>(a.x) + (row0 + first) * row_bytes + segment * segment_bytes + q * 16;
  for (int turn = 0; turn < turns; ++turn) {
    const int64_t n0 = (lo + static_cast<int64_t>(turn) * block_slabs + slab) * 16;
    const bool live = n0 < hi * 16;
    float acc[kRows][4];
#pragma unroll
    for (int r = 0; r < kRows; ++r)
#pragma unroll
      for (int i = 0; i < 4; ++i) acc[r][i] = 0.0f;
    const int loads = live ? static_cast<int>(max(int64_t{0}, min(int64_t{kLoads}, (a.out - n0 - first + kPerLoad - 1) / kPerLoad))) : 0;
    const unsigned char* from = reinterpret_cast<const unsigned char*>(a.w) + (n0 + first) * row_bytes + segment * segment_bytes + q * 16;
    const unsigned char* rows_from = call_from;
    // chunk c: the unit's weights into the unit's place of slot c mod kDepth, the call's rows into slot c mod
    // (kDepth + 1): the slot of chunk c - kDepth - 1, which every warp is past when any issues this. One group a
    // thread and chunk, empty past the last.
    auto issue = [&](int c, int call_slot) {
      if (c < chunks) {
        const uint32_t slot = unit_shared + static_cast<uint32_t>(c & (kDepth - 1)) * units * kUnit + weights_to;
#pragma unroll
        for (int i = 0; i < kLoads; ++i)
          if (i < loads) copy_16_async(slot + i * kToStride, from + i * stride);
        const uint32_t rows_slot = call_shared + static_cast<uint32_t>(call_slot) * a.segments * kCall + call_to;
#pragma unroll
        for (int i = 0; i < kCallLoads; ++i)
          if (i < call_loads) copy_16_async(rows_slot + i * kToStride, rows_from + i * stride);
        from += kRowBytes;
        rows_from += kRowBytes;
      }
      asm volatile("cp.async.commit_group;\n" ::);
    };
    int issued_slot = 0;  // the next chunk's slot of the call's rows: chunk mod (kDepth + 1)
#pragma unroll
    for (int c = 0; c < kDepth; ++c) {
      issue(c, issued_slot);
      issued_slot = issued_slot == kDepth ? 0 : issued_slot + 1;
    }
    int read_slot = 0;
    for (int c = 0; c < chunks; ++c) {
      asm volatile("cp.async.wait_group %0;\n" ::"n"(kDepth - 1));
      __syncthreads();
      if (live) {
        const uint4* ws = reinterpret_cast<const uint4*>(ring + static_cast<size_t>(unit) * kUnit + static_cast<size_t>(c & (kDepth - 1)) * units * kUnit);
        const uint4* xs = reinterpret_cast<const uint4*>(ring + static_cast<size_t>(kDepth) * units * kUnit + (static_cast<size_t>(read_slot) * a.segments + segment) * kCall);
#pragma unroll
        for (int s = 0; s < kTileSteps; ++s) {
          const uint4 w0 = ws[s * 64 + lane], w1 = ws[s * 64 + 32 + lane];
#pragma unroll
          for (int r = 0; r < kRows; ++r) {
            const uint4 xv = xs[s * (kRows * 32) + r * 32 + lane];
            mma_bf16(acc[r], w0.x, w1.x, w0.y, w1.y, xv.x, xv.y);
            mma_bf16(acc[r], w0.z, w1.z, w0.w, w1.w, xv.z, xv.w);
          }
        }
      }
      read_slot = read_slot == kDepth ? 0 : read_slot + 1;
      issue(c + kDepth, issued_slot);
      issued_slot = issued_slot == kDepth ? 0 : issued_slot + 1;
    }
    __syncthreads();  // every warp is through the chunks: the sums may lie over them
    if (a.segments > 1) {  // the segments' sums, added in order by the warp of the slab's first segment
      float* sums = reinterpret_cast<float*>(ring);
      if (live) {
#pragma unroll
        for (int r = 0; r < kRows; ++r)
#pragma unroll
          for (int i = 0; i < 4; ++i) sums[((unit * 32 + lane) * kRows + r) * 4 + i] = acc[r][i];
      }
      __syncthreads();
      if (live && segment == 0) {
        for (int other = 1; other < a.segments; ++other) {
#pragma unroll
          for (int r = 0; r < kRows; ++r)
#pragma unroll
            for (int i = 0; i < 4; ++i) acc[r][i] += sums[(((unit + other) * 32 + lane) * kRows + r) * 4 + i];
        }
      }
    }
    if (live && segment == 0) {
      // the lane holds rows 2t, 2t + 1 of every row tile for its two columns
#pragma unroll
      for (int r = 0; r < kRows; ++r)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int64_t n = n0 + 8 * h + g;
          if (n >= a.out) continue;
#pragma unroll
          for (int e = 0; e < 2; ++e) {
            const int64_t row = row0 + 8 * r + 2 * t + e;
            if (row >= a.rows) continue;
            const float v = acc[r][2 * h + e];
            if (a.f32_out) {
              static_cast<float*>(a.y)[row * a.out + n] = v;
            } else {
              static_cast<uint16_t*>(a.y)[row * a.out + n] = __bfloat16_as_ushort(__float2bfloat16_rn(v));
            }
          }
        }
    }
    __syncthreads();  // the next turn's first chunks go where this turn's sums and last chunks may still be read
  }
}

// Many rows a pass, for calls that are not a decode step's (a prompt's rows): the layout from shared memory with the
// work cut into tiles of 64 * parts rows by a group of slabs (the slabs in slab_groups even shares, block_slabs the
// largest). A slab has `parts` warps, 64 rows each, that share its
// weights; the tile's rows are shared by all the block's warps; a block takes its tiles one after the other and a
// tile's segments one after the other, the segments' sums waiting in shared memory. What a pass reads is then the
// weights once and the call's rows once a tile, and what it reads an output element shrinks with both sides of the
// tile: 64 rows a pass read the weights again for every 64. The products and their operands are those of the other
// layouts, bit for bit.
constexpr int kManyTiles = 8;  // row tiles of a warp: 64 rows

template <int kDepth>
__global__ void k_stream_linear_many(const Args a, int block_slabs, int parts, int slab_groups) {
  constexpr int kSteps = 2, kRowBytes = 64 * kSteps, kSlab = 16 * kRowBytes, kFloats = kManyTiles * 4, kPerLoad = 4;
  const int group_rows = 64 * parts;               // rows of a tile
  const int call_bytes = group_rows * kRowBytes;   // a chunk of them
  // [kDepth + 1][block_slabs] chunks of weights, [kDepth + 1] chunks of the tile's rows, the segments' sums
  // [warp][lane][kFloats]. A slab's weights and the tile's rows are read by warps other than the one that loads
  // them: a chunk goes into the slot of the chunk kDepth + 1 before it, which every warp is past (the barrier at
  // the start of a chunk) when any issues it.
  extern __shared__ __align__(16) unsigned char ring[];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int warps = blockDim.x >> 5, slab = warp / parts, part = warp % parts;
  const uint32_t ring_shared = static_cast<uint32_t>(__cvta_generic_to_shared(ring));
  const uint32_t slab_shared = ring_shared + static_cast<uint32_t>(slab) * kSlab;                     // + slot * block_slabs * kSlab
  const uint32_t call_shared = ring_shared + static_cast<uint32_t>(kDepth + 1) * block_slabs * kSlab;  // + slot * call_bytes
  unsigned char* const call_at = ring + static_cast<size_t>(kDepth + 1) * block_slabs * kSlab;
  float* const sums = reinterpret_cast<float*>(call_at + static_cast<size_t>(kDepth + 1) * call_bytes) + static_cast<size_t>(warp * 32 + lane) * kFloats;
  const int64_t slabs = (a.out + 15) / 16;
  const int64_t row_groups = (a.rows + group_rows - 1) / group_rows, tiles = slab_groups * row_groups;
  const int64_t lo = tiles * blockIdx.x / gridDim.x, hi = tiles * (blockIdx.x + 1) / gridDim.x;
  const int chunks = static_cast<int>(a.in / 32) / a.segments / kSteps;
  const int64_t row_bytes = a.in * 2, segment_bytes = row_bytes / a.segments;
  // a chunk in 512-byte loads, 4 rows' 128 bytes each: a lane the q-th 16 bytes of row 4 i + (lane / 8)
  const int q = lane & 7, first = lane >> 3;
  const uint32_t weights_to = static_cast<uint32_t>((q >> 2) * 1024 + first * 64 + (q & 3) * 16);
  const uint32_t call_to = static_cast<uint32_t>((q >> 2) * (group_rows * 64) + first * 64 + (q & 3) * 16);
  const int64_t stride = kPerLoad * row_bytes;
  for (int64_t tile = lo; tile < hi; ++tile) {
    const int64_t group = tile % slab_groups, group_first = slabs * group / slab_groups, group_end = slabs * (group + 1) / slab_groups;
    const int64_t n0 = (group_first + slab) * 16;
    const int64_t tile_row0 = (tile / slab_groups) * group_rows, row0 = tile_row0 + 64 * part;
    const bool slab_live = group_first + slab < group_end, live = slab_live && row0 < a.rows;
    float acc[kManyTiles][4];
    for (int segment = 0; segment < a.segments; ++segment) {
#pragma unroll
      for (int r = 0; r < kManyTiles; ++r)
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[r][i] = 0.0f;
      const unsigned char* from = reinterpret_cast<const unsigned char*>(a.w) + (n0 + first) * row_bytes + segment * segment_bytes + q * 16;
      const unsigned char* rows_from = reinterpret_cast<const unsigned char*>(a.x) + (tile_row0 + first) * row_bytes + segment * segment_bytes + q * 16;
      // chunk c: the slab's weights (its warps a part of the loads each) and the tile's rows (the block's warps a
      // part each) into slot c mod (kDepth + 1). One group a thread and chunk, empty past the last.
      auto issue = [&](int c, int call_slot) {
        if (c < chunks) {
          if (slab_live) {
            const uint32_t slot = slab_shared + static_cast<uint32_t>(call_slot) * block_slabs * kSlab + weights_to;
#pragma unroll
            for (int i = 0; i < 16 / kPerLoad; ++i)
              if (i % parts == part && n0 + kPerLoad * i + first < a.out) copy_16_async(slot + i * (kPerLoad * 64), from + i * stride);
          }
          const uint32_t rows_slot = call_shared + static_cast<uint32_t>(call_slot) * call_bytes + call_to;
          for (int i = warp; i < group_rows / kPerLoad; i += warps)  // rows past the call's: whatever lies there, no one's operand
            if (tile_row0 + kPerLoad * i + first < a.rows) copy_16_async(rows_slot + i * (kPerLoad * 64), rows_from + i * stride);
          from += kRowBytes;
          rows_from += kRowBytes;
        }
        asm volatile("cp.async.commit_group;\n" ::);
      };
      int issued_slot = 0;
#pragma unroll
      for (int c = 0; c < kDepth; ++c) {
        issue(c, issued_slot);
        issued_slot = issued_slot == kDepth ? 0 : issued_slot + 1;
      }
      int read_slot = 0;
      for (int c = 0; c < chunks; ++c) {
        asm volatile("cp.async.wait_group %0;\n" ::"n"(kDepth - 1));
        __syncthreads();
        if (live) {
          const uint4* ws = reinterpret_cast<const uint4*>(ring + static_cast<size_t>(slab) * kSlab + static_cast<size_t>(read_slot) * block_slabs * kSlab);
          const uint4* xs = reinterpret_cast<const uint4*>(call_at + static_cast<size_t>(read_slot) * call_bytes) + 256 * part + lane;
#pragma unroll
          for (int s = 0; s < kSteps; ++s) {
            const uint4 w0 = ws[s * 64 + lane], w1 = ws[s * 64 + 32 + lane];
#pragma unroll
            for (int r = 0; r < kManyTiles; ++r) {
              const uint4 xv = xs[s * (group_rows * 4) + r * 32];
              mma_bf16(acc[r], w0.x, w1.x, w0.y, w1.y, xv.x, xv.y);
              mma_bf16(acc[r], w0.z, w1.z, w0.w, w1.w, xv.z, xv.w);
            }
          }
        }
        read_slot = read_slot == kDepth ? 0 : read_slot + 1;
        issue(c + kDepth, issued_slot);
        issued_slot = issued_slot == kDepth ? 0 : issued_slot + 1;
      }
      __syncthreads();  // the next segment's first chunks go where this one's last may still be read
      if (live && a.segments > 1) {  // the segments' sums in order, a thread's own
        if (segment == 0) {
#pragma unroll
          for (int r = 0; r < kManyTiles; ++r)
#pragma unroll
            for (int i = 0; i < 4; ++i) sums[r * 4 + i] = acc[r][i];
        } else {
#pragma unroll
          for (int r = 0; r < kManyTiles; ++r)
#pragma unroll
            for (int i = 0; i < 4; ++i) {
              acc[r][i] = sums[r * 4 + i] + acc[r][i];
              if (segment + 1 < a.segments) sums[r * 4 + i] = acc[r][i];
            }
        }
      }
    }
    if (!live) continue;
    // the lane holds rows 2t, 2t + 1 of every row tile for its two columns
#pragma unroll
    for (int r = 0; r < kManyTiles; ++r)
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int64_t n = n0 + 8 * h + g;
        if (n >= a.out) continue;
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          const int64_t row = row0 + 8 * r + 2 * t + e;
          if (row >= a.rows) continue;
          const float v = acc[r][2 * h + e];
          if (a.f32_out) {
            static_cast<float*>(a.y)[row * a.out + n] = v;
          } else {
            static_cast<uint16_t*>(a.y)[row * a.out + n] = __bfloat16_as_ushort(__float2bfloat16_rn(v));
          }
        }
      }
  }
}

// A kernel of the two layouts: its slab of output columns, the fp32 sums a lane keeps, and the function.
template <int kRowTiles, int kTiles, int kDepth>
struct Down {
  static constexpr int kColumns = 8 * kTiles, kFloats = kRowTiles * kTiles * 4;
  static auto kernel() { return k_stream_linear<kRowTiles, kTiles, kDepth>; }
};
template <int kRows, int kDepth>
struct Across {
  static constexpr int kColumns = 16, kFloats = kRows * 4;
  static auto kernel() { return k_stream_linear_across<kRows, kDepth>; }
};

int env_int(const char* name, int fallback) {
  const char* v = std::getenv(name);
  return v ? std::atoi(v) : fallback;
}

// The current device: its multiprocessors and the shared memory a block may ask for.
struct Device {
  int multiprocessors = 0;
  size_t shared = 0;
};
Device device_shape() {
  static const int forced = env_int("FRT_STREAM_LINEAR_SMS", 0);  // experiments, and the tests of blocks that take turns
  static Device known[64];
  int device = 0;
  cudaGetDevice(&device);
  Device d;
  if (device >= 0 && device < 64) d = known[device];
  if (d.multiprocessors == 0) {
    cudaDeviceProp prop;
    const bool ok = cudaGetDeviceProperties(&prop, device) == cudaSuccess;
    d.multiprocessors = ok ? std::max(1, prop.multiProcessorCount) : 1;
    d.shared = ok ? prop.sharedMemPerBlockOptin : (48u << 10);
    if (device >= 0 && device < 64) known[device] = d;
  }
  if (forced > 0) d.multiprocessors = forced;
  return d;
}

// `spread` blocks per multiprocessor (as far as there are slabs), each with a team per slab of its even share, as far
// as the registers of a multiprocessor's blocks fit it: then every multiprocessor reads for the whole launch. With 0:
// blocks of `warps` warps, a team a slab.
template <typename Kernel>
void launch(const Args& given, int row0, int warps, int spread, cudaStream_t stream) {
  Args a = given;
  const int64_t slabs = (a.out + Kernel::kColumns - 1) / Kernel::kColumns;
  // the warps a multiprocessor holds of this kernel: by its registers, and lowered when a launch is refused
  static int most = [] {
    cudaFuncAttributes attributes;
    const int count = cudaFuncGetAttributes(&attributes, Kernel::kernel()) == cudaSuccess ? std::max(1, attributes.numRegs) : 255;
    return std::max(1, std::min(32, 65536 / (32 * ((count + 7) / 8 * 8))));
  }();
  for (;;) {
    int64_t teams = std::max(1, warps / a.segments);
    int64_t blocks = (slabs + teams - 1) / teams;
    if (spread > 0) {
      const Device device = device_shape();
      int64_t fit = std::max<int64_t>(1, most / spread / a.segments);  // teams of one block
      if (a.segments > 1) {  // and the two turns' sums of the block within its shared memory
        const size_t team_sums = static_cast<size_t>(a.segments) * 32 * Kernel::kFloats * sizeof(float) * 2;
        fit = std::max<int64_t>(1, std::min<int64_t>(fit, static_cast<int64_t>(device.shared / spread / team_sums)));
      }
      blocks = std::min<int64_t>(slabs, static_cast<int64_t>(device.multiprocessors) * spread);
      teams = std::min(fit, (slabs + blocks - 1) / blocks);
    }
    const int block_warps = static_cast<int>(teams) * a.segments;
    a.alternate = (slabs + blocks - 1) / blocks > teams ? 1 : 0;
    const size_t smem = a.segments > 1 ? static_cast<size_t>(block_warps) * 32 * Kernel::kFloats * sizeof(float) * (a.alternate ? 2 : 1) : 0;
    if (smem > (48u << 10)) {
      static size_t reserved[64] = {};  // the attribute belongs to a device's context: per device, the most asked so far
      int device = 0;
      cudaGetDevice(&device);
      if (device < 0 || device >= 64 || reserved[device] < smem) {
        if (cudaFuncSetAttribute(Kernel::kernel(), cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem)) != cudaSuccess)
          throw std::runtime_error("stream linear: cannot reserve " + std::to_string(smem) + " bytes of shared memory");
        if (device >= 0 && device < 64) reserved[device] = smem;
      }
    }
    Kernel::kernel()<<<static_cast<unsigned>(blocks), block_warps * 32, smem, stream>>>(a, row0);
    if (spread > 0 && block_warps > a.segments && cudaPeekAtLastError() == cudaErrorLaunchOutOfResources) {
      cudaGetLastError();
      most = (block_warps - a.segments) * spread;
      continue;
    }
    return;
  }
}

template <int kRowTiles>
void launch_shape(const Args& a, int row0, int warps, int tiles, int depth, int spread, cudaStream_t stream) {
  const int key = tiles * 10 + depth;
  switch (key) {
    case 11: return launch<Down<kRowTiles, 1, 1>>(a, row0, warps, spread, stream);
    case 12: return launch<Down<kRowTiles, 1, 2>>(a, row0, warps, spread, stream);
    case 14: return launch<Down<kRowTiles, 1, 4>>(a, row0, warps, spread, stream);
    case 21: return launch<Down<kRowTiles, 2, 1>>(a, row0, warps, spread, stream);
    case 22: return launch<Down<kRowTiles, 2, 2>>(a, row0, warps, spread, stream);
    case 24: return launch<Down<kRowTiles, 2, 4>>(a, row0, warps, spread, stream);
    case 41: return launch<Down<kRowTiles, 4, 1>>(a, row0, warps, spread, stream);
    case 42: return launch<Down<kRowTiles, 4, 2>>(a, row0, warps, spread, stream);
    default: throw std::runtime_error("stream linear: no kernel of " + std::to_string(tiles) + " column tiles and depth " + std::to_string(depth));
  }
}

template <int kRows>
void launch_across(const Args& a, int row0, int warps, int depth, int spread, cudaStream_t stream) {
  switch (depth) {
    case 1: return launch<Across<kRows, 1>>(a, row0, warps, spread, stream);
    case 2: return launch<Across<kRows, 2>>(a, row0, warps, spread, stream);
    case 4: return launch<Across<kRows, 4>>(a, row0, warps, spread, stream);
    default: throw std::runtime_error("stream linear: no kernel of depth " + std::to_string(depth));
  }
}

// The layout from shared memory: `spread` blocks a multiprocessor (as far as there are slabs), a block the slabs of
// its even share as far as its shared memory holds their chunks and a multiprocessor's registers their warps (more
// slabs: more turns). False: no block of this pass can be launched (the caller takes another layout).
template <int kRows, int kDepth, int kTileSteps>
bool launch_tiles_of(const Args& a, int row0, int most_slabs, int spread, cudaStream_t stream) {
  if ((a.in / 32 / a.segments) % kTileSteps != 0) return false;
  const Device device = device_shape();
  const int64_t slabs = (a.out + 15) / 16;
  const size_t unit = 16 * 64 * kTileSteps, call = static_cast<size_t>(kRows) * 8 * 64 * kTileSteps;
  const int64_t blocks = std::min<int64_t>(slabs, static_cast<int64_t>(device.multiprocessors) * std::max(1, spread));
  const size_t budget = device.shared / static_cast<size_t>(std::max(1, spread));
  const size_t rows_ring = static_cast<size_t>(kDepth + 1) * a.segments * call, slab_ring = static_cast<size_t>(kDepth) * a.segments * unit;
  static const int most_warps = [] {  // by the registers of a multiprocessor
    cudaFuncAttributes attributes;
    const int count = cudaFuncGetAttributes(&attributes, k_stream_linear_tiles<kRows, kDepth, kTileSteps>) == cudaSuccess ? std::max(1, attributes.numRegs) : 255;
    return std::max(1, std::min(32, 65536 / (32 * ((count + 7) / 8 * 8))));
  }();
  const int block_warps = std::max(1, most_warps / std::max(1, spread));
  if (budget < rows_ring + slab_ring + 2048 || block_warps < a.segments) return false;
  int64_t block_slabs = std::min<int64_t>(block_warps / a.segments, static_cast<int64_t>((budget - 2048 - rows_ring) / slab_ring));
  if (most_slabs > 0) block_slabs = std::min<int64_t>(block_slabs, most_slabs);
  block_slabs = std::max<int64_t>(1, std::min(block_slabs, (slabs + blocks - 1) / blocks));
  const int units = static_cast<int>(block_slabs) * a.segments;
  const size_t smem = std::max(static_cast<size_t>(block_slabs) * slab_ring + rows_ring, static_cast<size_t>(units) * 32 * kRows * 16);
  if (smem > (48u << 10)) {
    static size_t reserved[64] = {};  // the attribute belongs to a device's context: per device, the most asked so far
    int at = 0;
    cudaGetDevice(&at);
    if (at < 0 || at >= 64 || reserved[at] < smem) {
      if (cudaFuncSetAttribute(k_stream_linear_tiles<kRows, kDepth, kTileSteps>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem)) != cudaSuccess)
        throw std::runtime_error("stream linear: cannot reserve " + std::to_string(smem) + " bytes of shared memory");
      if (at >= 0 && at < 64) reserved[at] = smem;
    }
  }
  k_stream_linear_tiles<kRows, kDepth, kTileSteps><<<static_cast<unsigned>(blocks), static_cast<unsigned>(units) * 32, smem, stream>>>(a, row0, static_cast<int>(block_slabs));
  return true;
}

template <int kRows>
bool launch_tiles(const Args& a, int row0, int slabs, int depth, int spread, cudaStream_t stream) {
  static const int steps = env_int("FRT_STREAM_LINEAR_STEPS", 2);  // of a chunk: 2, or 4 where a segment is whole chunks of 4
  if (steps == 4) {
    bool fits = false;
    switch (depth) {
      case 1: fits = launch_tiles_of<kRows, 1, 4>(a, row0, slabs, spread, stream); break;
      case 2: fits = launch_tiles_of<kRows, 2, 4>(a, row0, slabs, spread, stream); break;
      case 4: fits = launch_tiles_of<kRows, 4, 4>(a, row0, slabs, spread, stream); break;
      default: throw std::runtime_error("stream linear: no kernel of depth " + std::to_string(depth));
    }
    if (fits) return true;
  }
  switch (depth) {
    case 1: return launch_tiles_of<kRows, 1, 2>(a, row0, slabs, spread, stream);
    case 2: return launch_tiles_of<kRows, 2, 2>(a, row0, slabs, spread, stream);
    case 4: return launch_tiles_of<kRows, 4, 2>(a, row0, slabs, spread, stream);
    default: throw std::runtime_error("stream linear: no kernel of depth " + std::to_string(depth));
  }
}

// Many rows a pass: tiles of 64 * parts rows by a group of slabs, as many slabs as a block's registers and shared
// memory allow at most, and the groups as many as make every multiprocessor's block the same number of tiles (a block
// with one tile more takes that much longer, and the launch with it). False: no block of it can be launched.
template <int kDepth>
bool launch_many(const Args& a, int most_slabs, int forced_parts, cudaStream_t stream) {
  if ((a.in / 32 / a.segments) % 2 != 0) return false;
  const Device device = device_shape();
  static const int most_warps = [] {  // by the registers of a multiprocessor
    cudaFuncAttributes attributes;
    const int count = cudaFuncGetAttributes(&attributes, k_stream_linear_many<kDepth>) == cudaSuccess ? std::max(1, attributes.numRegs) : 255;
    return std::max(1, std::min(32, 65536 / (32 * ((count + 7) / 8 * 8))));
  }();
  const int parts = forced_parts > 0 ? forced_parts : (a.rows > 64 ? 2 : 1);
  if (parts > most_warps) return false;
  const size_t rows_ring = static_cast<size_t>(kDepth + 1) * 64 * parts * 128, a_slab = static_cast<size_t>(kDepth + 1) * 2048 + (a.segments > 1 ? static_cast<size_t>(parts) * 4096 : 0);
  if (device.shared < rows_ring + a_slab + 2048) return false;
  const int64_t slabs = (a.out + 15) / 16, row_groups = (a.rows + 64 * parts - 1) / (64 * parts), sms = device.multiprocessors;
  int64_t most = std::min<int64_t>({static_cast<int64_t>(most_warps / parts), static_cast<int64_t>((device.shared - 2048 - rows_ring) / a_slab), slabs});
  if (most_slabs > 0) most = std::min<int64_t>(most, most_slabs);
  if (most < 1) return false;
  // the groups: at least what the largest group allows and what gives every multiprocessor a tile, then up to where
  // the tiles are a whole number a multiprocessor
  int64_t groups = std::max((slabs + most - 1) / most, (sms + row_groups - 1) / row_groups);
  int64_t common = sms, other = row_groups;
  while (other != 0) {
    const int64_t rest = common % other;
    common = other;
    other = rest;
  }
  const int64_t step = sms / common;
  groups = (groups + step - 1) / step * step;
  if (groups > slabs) groups = std::min(slabs, std::max((slabs + most - 1) / most, (sms + row_groups - 1) / row_groups));
  const int64_t block_slabs = (slabs + groups - 1) / groups;
  const int64_t tiles = groups * row_groups, blocks = std::min<int64_t>(tiles, sms);
  const size_t smem = rows_ring + static_cast<size_t>(block_slabs) * a_slab;
  if (smem > (48u << 10)) {
    static size_t reserved[64] = {};  // the attribute belongs to a device's context: per device, the most asked so far
    int at = 0;
    cudaGetDevice(&at);
    if (at < 0 || at >= 64 || reserved[at] < smem) {
      if (cudaFuncSetAttribute(k_stream_linear_many<kDepth>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem)) != cudaSuccess)
        throw std::runtime_error("stream linear: cannot reserve " + std::to_string(smem) + " bytes of shared memory");
      if (at >= 0 && at < 64) reserved[at] = smem;
    }
  }
  k_stream_linear_many<kDepth><<<static_cast<unsigned>(blocks), static_cast<unsigned>(block_slabs * parts) * 32, smem, stream>>>(a, static_cast<int>(block_slabs), parts,
                                                                                                                         static_cast<int>(groups));
  return true;
}

}  // namespace

bool stream_linear_fits(int64_t in, int64_t out, int64_t segments) {
  return in > 0 && out > 0 && segments >= 1 && segments <= kMaxSegments && in % (32 * segments) == 0;
}

void stream_linear_bf16(const uint16_t* x, const uint16_t* w, void* y, int64_t rows, int64_t in, int64_t out, int64_t segments, bool f32_out, void* stream) {
  if (rows <= 0) return;
  if (!stream_linear_fits(in, out, segments)) throw std::runtime_error("stream linear: `in` must be a multiple of 32 times the segments (1 to 8)");
  if ((reinterpret_cast<uintptr_t>(x) & 15u) != 0 || (reinterpret_cast<uintptr_t>(w) & 15u) != 0)
    throw std::runtime_error("stream linear: x and w must be 16-byte aligned");
  Args a;
  a.x = x;
  a.w = w;
  a.y = y;
  a.in = in;
  a.out = out;
  a.rows = static_cast<int32_t>(rows);
  a.segments = static_cast<int32_t>(segments);
  a.f32_out = f32_out ? 1 : 0;
  // The shape of the work (none of it part of the arithmetic): the warps of a block, the output columns of a warp
  // (n8-tiles: 1, 2, 4) and the steps whose loads are issued together (1, 2, 4). More steps in flight per warp is
  // what brings a pass of one or two row tiles to the read rate; a pass of four carries too many operands for it.
  // FRT_STREAM_LINEAR_WARPS / _TILES / _DEPTH / _ROWS / _SPREAD override (experiments).
  static const int forced_warps = env_int("FRT_STREAM_LINEAR_WARPS", 0), forced_rows = env_int("FRT_STREAM_LINEAR_ROWS", 0);
  static const int forced_tiles = env_int("FRT_STREAM_LINEAR_TILES", 0), forced_depth = env_int("FRT_STREAM_LINEAR_DEPTH", 0);
  static const int spread = env_int("FRT_STREAM_LINEAR_SPREAD", 1);  // blocks per multiprocessor; 0: blocks of `warps` warps
  // The weights as the products' 16-row operand ("across") for calls of up to 16 rows, as their 8-column operand
  // ("down") for more, and from shared memory ("tiles") in between and ("many") for a prompt's rows: the same
  // products of the same operands every way. FRT_STREAM_LINEAR_LAYOUT=across|down|tiles|many forces one.
  static const int forced_layout = [] {
    const char* v = std::getenv("FRT_STREAM_LINEAR_LAYOUT");
    if (v == nullptr) return 0;
    return std::string(v) == "across" ? 1 : (std::string(v) == "down" ? 2 : (std::string(v) == "tiles" ? 3 : (std::string(v) == "many" ? 4 : 0)));
  }();
  static const int forced_parts = env_int("FRT_STREAM_LINEAR_PARTS", 0);
  // Calls of more than 32 rows (a prompt's): many rows a pass, where a block of it fits. FRT_STREAM_LINEAR_LAYOUT=many
  // takes it for any call.
  if (forced_layout == 4 || (forced_layout == 0 && rows > 32)) {
    const int depth = forced_depth > 0 ? forced_depth : 2;
    const bool fits = depth == 4 ? launch_many<4>(a, forced_warps, forced_parts, static_cast<cudaStream_t>(stream))
                                 : launch_many<2>(a, forced_warps, forced_parts, static_cast<cudaStream_t>(stream));
    if (fits) {
      const cudaError err = cudaGetLastError();
      if (err != cudaSuccess) throw std::runtime_error(std::string("stream linear launch failed: ") + cudaGetErrorString(err));
      return;
    }
  }
  // Calls of 17 to 32 rows take the layout from shared memory, one pass, where a block of it fits (a segment of whole
  // chunks, the device's shared memory): beside the other two a row tile costs it little.
  if (forced_layout == 0 && rows > 16 && rows <= 32) {
    const bool fits = rows <= 24 ? launch_tiles<3>(a, 0, 0, 2, 1, static_cast<cudaStream_t>(stream)) : launch_tiles<4>(a, 0, 0, 2, 1, static_cast<cudaStream_t>(stream));
    if (fits) {
      const cudaError err = cudaGetLastError();
      if (err != cudaSuccess) throw std::runtime_error(std::string("stream linear launch failed: ") + cudaGetErrorString(err));
      return;
    }
  }
  const bool tiles_layout = forced_layout == 3;
  const bool across = !tiles_layout && (forced_layout != 0 ? forced_layout == 1 : rows <= 16);
  int warps = forced_warps > 0 ? forced_warps : 8;
  warps = std::max(static_cast<int>(segments), warps / static_cast<int>(segments) * static_cast<int>(segments));
  const int64_t steps = in / segments / 32;
  const cudaStream_t s = static_cast<cudaStream_t>(stream);
  for (int64_t row0 = 0; tiles_layout && row0 < rows;) {
    const int64_t left = rows - row0;
    int tiles = static_cast<int>(std::min<int64_t>(8, (left + 7) / 8));  // of 8 rows: 1, 2, 3, 4, 6 or 8 a pass
    if (forced_rows > 0) tiles = std::max(tiles, std::min(8, (forced_rows + 7) / 8));
    if (tiles == 5) tiles = 6;
    if (tiles == 7) tiles = 8;
    const int depth = forced_depth > 0 ? forced_depth : 2;
    const int at = static_cast<int>(row0);
    bool fits = false;
    switch (tiles) {
      case 1: fits = launch_tiles<1>(a, at, forced_warps, depth, spread, s); break;
      case 2: fits = launch_tiles<2>(a, at, forced_warps, depth, spread, s); break;
      case 3: fits = launch_tiles<3>(a, at, forced_warps, depth, spread, s); break;
      case 4: fits = launch_tiles<4>(a, at, forced_warps, depth, spread, s); break;
      case 6: fits = launch_tiles<6>(a, at, forced_warps, depth, spread, s); break;
      default: fits = launch_tiles<8>(a, at, forced_warps, depth, spread, s); break;
    }
    if (!fits) {  // the same products from memory
      const int across_depth = steps % 2 == 0 ? 2 : 1;
      switch (tiles) {
        case 1: launch_across<1>(a, at, warps, across_depth, 1, s); break;
        case 2: launch_across<2>(a, at, warps, across_depth, 1, s); break;
        case 3: launch_across<3>(a, at, warps, across_depth, 1, s); break;
        case 4: launch_across<4>(a, at, warps, across_depth, 1, s); break;
        case 6: launch_across<6>(a, at, warps, across_depth, 1, s); break;
        default: launch_across<8>(a, at, warps, across_depth, 1, s); break;
      }
    }
    row0 += 8 * tiles;
  }
  for (int64_t row0 = 0; across && row0 < rows;) {
    const int64_t left = rows - row0;
    int tiles = static_cast<int>(std::min<int64_t>(8, (left + 7) / 8));  // of 8 rows: 1, 2, 3, 4, 6 or 8 a pass
    if (forced_rows > 0) tiles = std::max(tiles, std::min(8, (forced_rows + 7) / 8));
    if (tiles == 5) tiles = 6;
    if (tiles == 7) tiles = 8;
    int depth = forced_depth > 0 ? forced_depth : (tiles == 1 || tiles == 3 || tiles == 4 ? 4 : 2);
    while (depth > 1 && steps % depth != 0) depth /= 2;
    const int at = static_cast<int>(row0);
    switch (tiles) {
      case 1: launch_across<1>(a, at, warps, depth, spread, s); break;
      case 2: launch_across<2>(a, at, warps, depth, spread, s); break;
      case 3: launch_across<3>(a, at, warps, depth, spread, s); break;
      case 4: launch_across<4>(a, at, warps, depth, spread, s); break;
      case 6: launch_across<6>(a, at, warps, depth, spread, s); break;
      default: launch_across<8>(a, at, warps, depth, spread, s); break;
    }
    row0 += 8 * tiles;
  }
  for (int64_t row0 = 0; !across && !tiles_layout && row0 < rows;) {
    const int64_t left = rows - row0;
    int pass = left > 32 ? 64 : (left > 16 ? 32 : 16);
    if (forced_rows > 0) pass = std::max(pass, forced_rows);
    const int tiles = forced_tiles > 0 ? forced_tiles : 2;
    int depth = forced_depth > 0 ? forced_depth : (pass == 64 ? 2 : 4);
    while (depth > 1 && steps % depth != 0) depth /= 2;
    if (pass == 16) {
      launch_shape<1>(a, static_cast<int>(row0), warps, tiles, depth, spread, s);
    } else if (pass == 32) {
      launch_shape<2>(a, static_cast<int>(row0), warps, tiles, depth, spread, s);
    } else {
      launch_shape<4>(a, static_cast<int>(row0), warps, tiles, depth, spread, s);
    }
    row0 += pass;
  }
  const cudaError err = cudaGetLastError();
  if (err != cudaSuccess) throw std::runtime_error(std::string("stream linear launch failed: ") + cudaGetErrorString(err));
}

}  // namespace kernels
}  // namespace flashrt_train
