// A linear layer over a few rows: y[rows, out] = x[rows, in] w[out, in]^T, bf16 operands, fp32 accumulation.
//
// Why a kernel of its own. A decode step gives a model's projections a handful of rows, so a projection's time is the
// time to read its weights once: its floor is the weights' bytes over the device's read rate
// (tests/native/bench_read_rate), and the general GEMM of a few rows stops short of it. This one does nothing but
// read: a warp owns a slab of output columns, reads their weight rows from memory straight into the registers of the
// tensor-core product (16-byte loads, no shared memory, no barrier between warps) and keeps the products'
// accumulators in registers until the end.
//
// What a row's result depends on (and nothing else): the row, the weights, and the cut of `in` into segments. Not on
// the other rows of the call, not on their number, not on where the row sits among them: the product of a 16-row
// tile computes a row's sums from that row alone, every row of a call sees the same sequence of products, and the
// number of row tiles a warp carries (16, 32 or 64 rows a pass; more rows are more passes) changes which products run
// beside each other and none of their operands. So a row computed alone at a decode step, among draft rows at a verify
// step, or among a prompt's rows gets the same bits (tests/native/test_stream_linear).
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
  // ("down") for more: the same products of the same operands either way. FRT_STREAM_LINEAR_LAYOUT=across|down forces one.
  static const int forced_layout = [] {
    const char* v = std::getenv("FRT_STREAM_LINEAR_LAYOUT");
    if (v == nullptr) return 0;
    return std::string(v) == "across" ? 1 : (std::string(v) == "down" ? 2 : 0);
  }();
  const bool across = forced_layout != 0 ? forced_layout == 1 : rows <= 16;
  int warps = forced_warps > 0 ? forced_warps : 8;
  warps = std::max(static_cast<int>(segments), warps / static_cast<int>(segments) * static_cast<int>(segments));
  const int64_t steps = in / segments / 32;
  const cudaStream_t s = static_cast<cudaStream_t>(stream);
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
  for (int64_t row0 = 0; !across && row0 < rows;) {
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
