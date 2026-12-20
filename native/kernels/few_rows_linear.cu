// A product of few rows summed in the order of a pinned cuBLASLt algorithm, reading each weight once.
//
// y[r, o] = sum over k of x[r, k] w[o, k], bf16 operands, fp32 sums, stored as they are (fp32) or rounded to bf16
// (nearest, ties to even). Every sum runs as mma.sync.m16n8k16 (bf16 operands, fp32 accumulator) over the inner
// dimension's chunks of 16 in ascending order, into one accumulator from +0 (order 0: what cuBLASLt's sm_80
// algorithms of split-K 1 and one warp along the inner dimension do, whatever their tile) or into two whose sum is the
// result (orders 1 and 2: the algorithms that slice the inner dimension over two warps of a block, each warp taking
// half of every tile of 64: order 1 the chunks 0, 1 of 4 to the first accumulator and 2, 3 to the second; order 2 the
// even chunks to the first and the odd ones to the second). Blas checks the kernel against the pinned algorithm at a
// plan's first call, each order in turn, and keeps the kernel in the first order that gives the same bytes.
//
// Structure: a block of four warps computes 32 output columns (eight a warp, one n8 tile of the mma) for every row
// (up to 4 m16 tiles); the inner dimension goes through shared memory 64 at a time, kDepth tiles in flight by
// cp.async (the rows' tile shared by the block's warps, each warp's 8 weight rows its own), the fragments taken by
// ldmatrix from rows padded to 72 elements (no bank conflicts). The weights stream at the memory's rate; a warp's
// sums are a chain of in / 16 mma, many warps a multiprocessor.
#include "kernels/kernels.h"

#include <cuda_bf16.h>
#include <cuda_runtime_api.h>

#include <stdexcept>
#include <string>

#include "core/cuda_buffer.h"
#include "core/profile.h"

namespace flashrt_train::kernels {

namespace {

constexpr int kTileK = 64;     // the inner dimension a tile
constexpr int kPad = 72;       // a tile row in shared memory (elements): 144 bytes, the ldmatrix rows on distinct banks

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
__device__ __forceinline__ void cp_async_16(void* smem, const void* gmem, bool valid) {
  const int src_size = valid ? 16 : 0;  // 0: the 16 bytes zero-filled, nothing read
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(smem_u32(smem)), "l"(gmem), "r"(src_size));
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int kPending>
__device__ __forceinline__ void cp_async_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(kPending)); }
__device__ __forceinline__ void ldsm_x4(uint32_t (&r)[4], const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(smem_u32(p)));
}
__device__ __forceinline__ void mma_bf16(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// A launch's shape: kWarps warps a block; kDepth tiles in flight; kSplit (orders 1 and 2): a pair of warps for each 8
// output columns, each warp the chunks of one accumulator (as the sliced algorithms do), their sums added at the end
// in the order of one warp's (the first accumulator's plus the second's).
template <int kWarps, bool kSplit>
__host__ __device__ constexpr int groups() {
  return kSplit ? kWarps / 2 : kWarps;  // groups of 8 output columns a block
}
template <int MT, int kWarps, bool kSplit>
__host__ __device__ constexpr int stage_elements() {
  return (16 * MT + groups<kWarps, kSplit>() * 8) * kPad;  // the rows' tile, then the groups' weight rows
}

// kAccs accumulators; chunk j (0..3) of a tile goes to accumulator slot<kOrder>(j)
template <int kOrder>
__device__ __forceinline__ constexpr int slot(int j) {
  return kOrder == 0 ? 0 : kOrder == 1 ? (j >> 1) : (j & 1);
}

template <int MT, int kOrder, int kWarps, int kDepth, bool kSplit>
__global__ void __launch_bounds__(kWarps * 32) k_few_rows_linear(const uint16_t* __restrict__ x, const uint16_t* __restrict__ w, void* __restrict__ y, int rows,
                                                                int in, int out, bool f32_out) {
  static_assert(!kSplit || kOrder != 0, "one accumulator: no pair to split it over");
  constexpr int kAccs = kOrder == 0 || kSplit ? 1 : 2;  // a warp's
  constexpr int kGroups = groups<kWarps, kSplit>();
  extern __shared__ __align__(16) uint16_t tiles[];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int group = kSplit ? warp >> 1 : warp, part = kSplit ? (warp & 1) : 0;  // part: the accumulator the warp sums
  const int o0 = blockIdx.x * (kGroups * 8) + group * 8;                         // the group's first output column
  const int tiles_k = in / kTileK;
  // a tile's loads: the rows' [16 MT][64] by the block (8 pieces of 16 bytes a row), each group's [8][64] by its warps
  auto load = [&](int k_tile, int stage) {
    uint16_t* base = tiles + stage * stage_elements<MT, kWarps, kSplit>();
    const int k0 = k_tile * kTileK;
    for (int p = tid; p < 16 * MT * 8; p += kWarps * 32) {
      const int r = p >> 3, c = (p & 7) * 8;
      cp_async_16(base + r * kPad + c, x + static_cast<int64_t>(r < rows ? r : 0) * in + k0 + c, r < rows);
    }
    uint16_t* wt = base + 16 * MT * kPad + group * 8 * kPad;
    constexpr int kPieces = kSplit ? 32 : 64;  // a warp's pieces of 16 bytes: its half of the group's [8][64], or all of it
#pragma unroll
    for (int q = 0; q < kPieces / 32; ++q) {
      const int p = lane + 32 * q + (kSplit ? 32 * part : 0);
      const int r = p & 7, c = (p >> 3) * 8;  // (a piece's row first: a warp's half is the columns 0..31 or 32..63)
      const bool valid = o0 + r < out;
      cp_async_16(wt + r * kPad + c, w + static_cast<int64_t>(valid ? o0 + r : 0) * in + k0 + c, valid);
    }
  };
  float acc[kAccs][MT][4];
#pragma unroll
  for (int s = 0; s < kAccs; ++s)
#pragma unroll
    for (int m = 0; m < MT; ++m) acc[s][m][0] = acc[s][m][1] = acc[s][m][2] = acc[s][m][3] = 0.0f;
#pragma unroll
  for (int s = 0; s < kDepth - 1; ++s) {
    if (s < tiles_k) load(s, s);
    cp_async_commit();
  }
  // ldmatrix addresses: the rows' x4 (a0..a3 of the m16n8k16 A fragment), the weights' x4 (two chunks' b0, b1)
  const int a_row = (lane & 7) + 8 * ((lane >> 3) & 1), a_col = 8 * (lane >> 4);
  const int b_row = lane & 7, b_col = 8 * (lane >> 3);
  for (int kt = 0; kt < tiles_k; ++kt) {
    cp_async_wait<kDepth - 2>();
    __syncthreads();  // the tile is in; every warp is done with the stage the next load takes
    if (kt + kDepth - 1 < tiles_k) load(kt + kDepth - 1, (kt + kDepth - 1) % kDepth);
    cp_async_commit();
    const uint16_t* base = tiles + (kt % kDepth) * stage_elements<MT, kWarps, kSplit>();
    const uint16_t* wt = base + 16 * MT * kPad + group * 8 * kPad;
#pragma unroll
    for (int jj = 0; jj < 4; jj += 2) {  // two chunks of 16 a weight ldmatrix
      if (kSplit && kOrder == 1 && (jj >> 1) != part) continue;  // order 1: chunks 0, 1 the first accumulator's, 2, 3 the second's
      uint32_t b[4];
      ldsm_x4(b, wt + b_row * kPad + 16 * jj + b_col);
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int j = jj + h;
        if (kSplit && kOrder == 2 && (j & 1) != part) continue;  // order 2: the even chunks the first's, the odd the second's
#pragma unroll
        for (int m = 0; m < MT; ++m) {
          uint32_t a[4];
          ldsm_x4(a, base + (16 * m + a_row) * kPad + 16 * j + a_col);
          mma_bf16(acc[kSplit ? 0 : slot<kOrder>(j)][m], a, b[2 * h], b[2 * h + 1]);
        }
      }
    }
  }
  cp_async_wait<0>();
  float sum[MT][4];
  if constexpr (kSplit) {  // the second warp of a pair hands its sums to the first through the stages' memory
    __syncthreads();
    float* hand = reinterpret_cast<float*>(tiles) + (group * MT * 4) * 32;
    if (part == 1)
#pragma unroll
      for (int m = 0; m < MT; ++m)
#pragma unroll
        for (int i = 0; i < 4; ++i) hand[(m * 4 + i) * 32 + lane] = acc[0][m][i];
    __syncthreads();
    if (part == 1) return;
#pragma unroll
    for (int m = 0; m < MT; ++m)
#pragma unroll
      for (int i = 0; i < 4; ++i) sum[m][i] = __fadd_rn(acc[0][m][i], hand[(m * 4 + i) * 32 + lane]);
  } else {
#pragma unroll
    for (int m = 0; m < MT; ++m)
#pragma unroll
      for (int i = 0; i < 4; ++i) sum[m][i] = kAccs == 1 ? acc[0][m][i] : __fadd_rn(acc[0][m][i], acc[kAccs - 1][m][i]);
  }
  if (o0 >= out) return;
  const int g = lane >> 2, t = lane & 3;
#pragma unroll
  for (int m = 0; m < MT; ++m) {
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int r = 16 * m + g + 8 * h;
      if (r >= rows) continue;
      const int64_t at = static_cast<int64_t>(r) * out + o0 + 2 * t;
      if (f32_out) {
        *reinterpret_cast<float2*>(static_cast<float*>(y) + at) = make_float2(sum[m][2 * h], sum[m][2 * h + 1]);
      } else {
        *reinterpret_cast<__nv_bfloat162*>(static_cast<uint16_t*>(y) + at) = __floats2bfloat162_rn(sum[m][2 * h], sum[m][2 * h + 1]);
      }
    }
  }
}

template <int MT, int kOrder, int kWarps, int kDepth, bool kSplit>
void launch(const uint16_t* x, const uint16_t* w, void* y, int64_t rows, int64_t in, int64_t out, bool f32_out) {
  constexpr size_t smem = static_cast<size_t>(kDepth) * stage_elements<MT, kWarps, kSplit>() * sizeof(uint16_t);
  static_assert(!kSplit || static_cast<size_t>(kWarps / 2) * MT * 4 * 32 * sizeof(float) <= smem, "the hand-over fits the stages");
  static bool configured[64] = {};  // the attribute is a device's: set once on each device that runs the kernel
  int device = 0;
  cudaGetDevice(&device);
  if (device < 0 || device >= 64) throw std::runtime_error("k_few_rows_linear: a device past 63");
  int most = 0;
  cudaDeviceGetAttribute(&most, cudaDevAttrMaxSharedMemoryPerBlockOptin, device);
  if (smem > static_cast<size_t>(most)) throw FewRowsShapeDoesNotFit();
  if (!configured[device]) {
    if (cudaFuncSetAttribute(k_few_rows_linear<MT, kOrder, kWarps, kDepth, kSplit>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem)) !=
        cudaSuccess)
      throw std::runtime_error("k_few_rows_linear: shared memory");
    configured[device] = true;
  }
  constexpr int kColumns = groups<kWarps, kSplit>() * 8;
  const dim3 grid(static_cast<unsigned>((out + kColumns - 1) / kColumns));
  k_few_rows_linear<MT, kOrder, kWarps, kDepth, kSplit><<<grid, kWarps * 32, smem, static_cast<cudaStream_t>(compute_stream())>>>(
      x, w, y, static_cast<int>(rows), static_cast<int>(in), static_cast<int>(out), f32_out);
  const cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) throw std::runtime_error(std::string("k_few_rows_linear launch failed: ") + cudaGetErrorName(err));
}

template <int kOrder, int kWarps, int kDepth, bool kSplit>
void by_rows(const uint16_t* x, const uint16_t* w, void* y, int64_t rows, int64_t in, int64_t out, bool f32_out) {
  if (rows <= 16) return launch<1, kOrder, kWarps, kDepth, kSplit>(x, w, y, rows, in, out, f32_out);
  if (rows <= 32) return launch<2, kOrder, kWarps, kDepth, kSplit>(x, w, y, rows, in, out, f32_out);
  if (rows <= 48) return launch<3, kOrder, kWarps, kDepth, kSplit>(x, w, y, rows, in, out, f32_out);
  launch<4, kOrder, kWarps, kDepth, kSplit>(x, w, y, rows, in, out, f32_out);
}

// a shape's launch: 0 four warps, six tiles in flight; 1 four warps, ten; 2 eight warps, six; 3 eight warps, ten;
// 4..7 the same with the accumulators split over pairs of warps (orders 1 and 2 only)
template <int kOrder>
void by_shape(int shape, const uint16_t* x, const uint16_t* w, void* y, int64_t rows, int64_t in, int64_t out, bool f32_out) {
  switch (shape) {
    case 0: return by_rows<kOrder, 4, 6, false>(x, w, y, rows, in, out, f32_out);
    case 1: return by_rows<kOrder, 4, 10, false>(x, w, y, rows, in, out, f32_out);
    case 2: return by_rows<kOrder, 8, 6, false>(x, w, y, rows, in, out, f32_out);
    case 3: return by_rows<kOrder, 8, 10, false>(x, w, y, rows, in, out, f32_out);
    default: break;
  }
  if constexpr (kOrder != 0) {
    switch (shape) {
      case 4: return by_rows<kOrder, 4, 6, true>(x, w, y, rows, in, out, f32_out);
      case 5: return by_rows<kOrder, 4, 10, true>(x, w, y, rows, in, out, f32_out);
      case 6: return by_rows<kOrder, 8, 6, true>(x, w, y, rows, in, out, f32_out);
      case 7: return by_rows<kOrder, 8, 10, true>(x, w, y, rows, in, out, f32_out);
      default: break;
    }
  }
  throw std::runtime_error("few_rows_linear_bf16: launch shapes 0..3, and 4..7 in orders 1 and 2");
}

}  // namespace

bool few_rows_linear_fits(int64_t rows, int64_t in, int64_t out) {
  return rows >= 1 && rows <= kFewRowsMax && in >= kTileK && in % kTileK == 0 && out >= 8 && out % 8 == 0 && in < (int64_t{1} << 30) && out < (int64_t{1} << 30);
}

void few_rows_linear_bf16(const uint16_t* x, const uint16_t* w, void* y, int64_t rows, int64_t in, int64_t out, bool f32_out, int order, int shape) {
  if (!few_rows_linear_fits(rows, in, out)) throw std::runtime_error("few_rows_linear_bf16: a shape it does not take");
  if ((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(w) | reinterpret_cast<uintptr_t>(y)) % 16 != 0)
    throw std::runtime_error("few_rows_linear_bf16: operands not 16-byte aligned");
  const profile::Scope scope("op:", "k_few_rows_linear", rows * out);
  switch (order) {
    case 0: return by_shape<0>(shape, x, w, y, rows, in, out, f32_out);
    case 1: return by_shape<1>(shape, x, w, y, rows, in, out, f32_out);
    case 2: return by_shape<2>(shape, x, w, y, rows, in, out, f32_out);
    default: throw std::runtime_error("few_rows_linear_bf16: orders 0, 1 and 2");
  }
}

}  // namespace flashrt_train::kernels
