// How fast can this device read memory, with nothing else to do?
// A decode step of a large model reads every weight once for a few rows of activations: its floor is the weights'
// bytes over the device's read rate. This reads a buffer larger than the cache with 16-byte loads and folds it into
// one word per thread, for several layouts of the work (bytes per block, loads in flight per thread), so the rate a
// GEMM reaches (benchmarks/native/probe_pinned_gemm) can be read against what the device gives a kernel that only reads.
// Usage: bench_read_rate [megabytes=2048] [stream|tiles|matrix|holds [from to step]]
// stream: the same bytes through cp.async into shared memory instead, as a kernel that computes from shared memory
// takes them, by the groups a thread has on their way and the blocks a multiprocessor holds.
// tiles: the same in tiles a block's warps wait for together at a barrier, by the tile's size and the tiles on their way.
// matrix: the tiles again, from memory that lies one after the other and from the rows of a matrix (a GEMM's weights).
// holds: the rate by the bytes of shared memory a block asks for: where a multiprocessor holds one block fewer.
#include <cuda_runtime_api.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "core/cuda_buffer.h"

using namespace flashrt_train;

namespace {

// Each block reads `span` 16-byte words starting at block * span; a thread reads every `threads`-th word of the block's
// part, `chains` loads per iteration into separate accumulators.
template <int kChains>
__global__ void read_kernel(const uint4* data, uint32_t* out, int64_t span) {
  const int64_t base = static_cast<int64_t>(blockIdx.x) * span;
  uint32_t acc[kChains] = {};
  const int64_t step = static_cast<int64_t>(blockDim.x) * kChains;
  for (int64_t i = threadIdx.x; i < span; i += step) {
#pragma unroll
    for (int c = 0; c < kChains; ++c) {
      const int64_t at = i + static_cast<int64_t>(c) * blockDim.x;
      if (at < span) {
        const uint4 v = data[base + at];
        acc[c] ^= v.x ^ v.y ^ v.z ^ v.w;
      }
    }
  }
  uint32_t all = 0;
#pragma unroll
  for (int c = 0; c < kChains; ++c) all ^= acc[c];
  if (all == 0x9e3779b9u) out[blockIdx.x] = all;  // keeps the loads alive without a store per thread
}

template <int kChains>
float run(const uint4* data, uint32_t* out, int64_t words, int64_t span, int threads, cudaEvent_t e0, cudaEvent_t e1) {
  const unsigned grid = static_cast<unsigned>(words / span);
  std::vector<float> ms(7);
  read_kernel<kChains><<<grid, threads>>>(data, out, span);
  for (float& m : ms) {
    cudaEventRecord(e0);
    read_kernel<kChains><<<grid, threads>>>(data, out, span);
    cudaEventRecord(e1);
    cudaEventSynchronize(e1);
    cudaEventElapsedTime(&m, e0, e1);
  }
  std::sort(ms.begin(), ms.end());
  return ms[ms.size() / 2];
}

// A warp loads 512 contiguous bytes per group, 16 a thread, into a ring of kDepth groups in shared memory; a thread
// folds its own 16 bytes of a group once the group has arrived and its place in the ring is needed again.
template <int kDepth>
__global__ void stream_kernel(const uint4* data, uint32_t* out, int64_t span) {
  extern __shared__ __align__(16) uint4 ring[];  // [kDepth][threads]
  const int64_t base = static_cast<int64_t>(blockIdx.x) * span;
  const int threads = blockDim.x;
  uint32_t acc = 0;
  int group = 0;
  for (int64_t i = threadIdx.x; i < span; i += threads, ++group) {
    uint4* place = ring + (group & (kDepth - 1)) * threads + threadIdx.x;
    if (group >= kDepth) {
      asm volatile("cp.async.wait_group %0;\n" ::"n"(kDepth - 1));
      const uint4 v = *place;
      acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(static_cast<uint32_t>(__cvta_generic_to_shared(place))), "l"(data + base + i));
    asm volatile("cp.async.commit_group;\n" ::);
  }
  asm volatile("cp.async.wait_group 0;\n" ::);
  for (int g = 0; g < min(group, kDepth); ++g) {
    const uint4 v = ring[g * threads + threadIdx.x];
    acc ^= v.x ^ v.y ^ v.z ^ v.w;
  }
  if (acc == 0x9e3779b9u) out[blockIdx.x] = acc;
}

// The same in tiles, as a kernel whose warps share what is loaded takes them: every thread issues kPer loads of a
// tile (threads * kPer * 16 bytes) as one group, kDepth tiles on their way; the block waits for the oldest tile and
// meets at a barrier before it folds the tile and issues the next into its place.
template <int kDepth, int kPer>
__global__ void tile_kernel(const uint4* data, uint32_t* out, int64_t span) {
  extern __shared__ __align__(16) uint4 ring[];  // [kDepth][kPer][threads]
  const int64_t base = static_cast<int64_t>(blockIdx.x) * span;
  const int threads = blockDim.x, tile = threads * kPer;
  uint32_t acc = 0;
  int t = 0;
  for (int64_t i = 0; i < span; i += tile, ++t) {
    uint4* place = ring + (t & (kDepth - 1)) * tile + threadIdx.x;
    if (t >= kDepth) {
      asm volatile("cp.async.wait_group %0;\n" ::"n"(kDepth - 1));
      __syncthreads();
#pragma unroll
      for (int k = 0; k < kPer; ++k) {
        const uint4 v = place[k * threads];
        acc ^= v.x ^ v.y ^ v.z ^ v.w;
      }
    }
#pragma unroll
    for (int k = 0; k < kPer; ++k) {
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(static_cast<uint32_t>(__cvta_generic_to_shared(place + k * threads))),
                   "l"(data + base + i + k * threads + threadIdx.x));
    }
    asm volatile("cp.async.commit_group;\n" ::);
  }
  asm volatile("cp.async.wait_group 0;\n" ::);
  __syncthreads();
  for (int g = 0; g < min(t, kDepth) * kPer; ++g) {
    const uint4 v = ring[g * threads + threadIdx.x];
    acc ^= v.x ^ v.y ^ v.z ^ v.w;
  }
  if (acc == 0x9e3779b9u) out[blockIdx.x] = acc;
}

// The tiles of a matrix read by its rows: the block's part is `rows` rows of `row_words` words (threads / 8 * kPer
// rows), a tile 8 words (128 bytes) of every row, a load of the warp 4 rows' 128 bytes. The same loads, groups and
// bytes on their way as tile_kernel with kPer loads a thread: only where the bytes lie differs.
template <int kDepth, int kPer>
__global__ void matrix_kernel(const uint4* data, uint32_t* out, int64_t span, int64_t row_words) {
  extern __shared__ __align__(16) uint4 ring[];  // [kDepth][kPer][threads]
  const int64_t base = static_cast<int64_t>(blockIdx.x) * span;
  const int threads = blockDim.x, tile = threads * kPer;
  uint32_t acc = 0;
  const int64_t tiles = row_words / 8;
  const uint4* from = data + base + static_cast<int64_t>(threadIdx.x >> 3) * row_words + (threadIdx.x & 7);
  const int64_t stride = static_cast<int64_t>(threads >> 3) * row_words;
  for (int64_t t = 0; t < tiles; ++t) {
    uint4* place = ring + (t & (kDepth - 1)) * tile + threadIdx.x;
    if (t >= kDepth) {
      asm volatile("cp.async.wait_group %0;\n" ::"n"(kDepth - 1));
      __syncthreads();
#pragma unroll
      for (int k = 0; k < kPer; ++k) {
        const uint4 v = place[k * threads];
        acc ^= v.x ^ v.y ^ v.z ^ v.w;
      }
    }
#pragma unroll
    for (int k = 0; k < kPer; ++k) {
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(static_cast<uint32_t>(__cvta_generic_to_shared(place + k * threads))), "l"(from + k * stride));
    }
    asm volatile("cp.async.commit_group;\n" ::);
    from += 8;
  }
  asm volatile("cp.async.wait_group 0;\n" ::);
  __syncthreads();
  for (int g = 0; g < min(static_cast<int>(tiles), kDepth) * kPer; ++g) {
    const uint4 v = ring[g * threads + threadIdx.x];
    acc ^= v.x ^ v.y ^ v.z ^ v.w;
  }
  if (acc == 0x9e3779b9u) out[blockIdx.x] = acc;
}

template <int kDepth, int kPer>
float run_matrix(const uint4* data, uint32_t* out, int64_t words, int64_t span, int threads, cudaEvent_t e0, cudaEvent_t e1) {
  const unsigned grid = static_cast<unsigned>(words / span);
  const int bytes = kDepth * kPer * threads * 16;
  const int64_t row_words = span / (threads / 8 * kPer);
  if (cudaFuncSetAttribute(matrix_kernel<kDepth, kPer>, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes) != cudaSuccess) return 0.0f;
  std::vector<float> ms(15);
  matrix_kernel<kDepth, kPer><<<grid, threads, bytes>>>(data, out, span, row_words);
  for (float& m : ms) {
    cudaEventRecord(e0);
    matrix_kernel<kDepth, kPer><<<grid, threads, bytes>>>(data, out, span, row_words);
    cudaEventRecord(e1);
    cudaEventSynchronize(e1);
    cudaEventElapsedTime(&m, e0, e1);
  }
  if (cudaGetLastError() != cudaSuccess) return 0.0f;
  std::sort(ms.begin(), ms.end());
  return ms[ms.size() / 2];
}

template <int kDepth, int kPer>
float run_tile(const uint4* data, uint32_t* out, int64_t words, int64_t span, int threads, int shared, cudaEvent_t e0, cudaEvent_t e1) {
  const unsigned grid = static_cast<unsigned>(words / span);
  const int bytes = std::max(shared, kDepth * kPer * threads * 16);
  if (cudaFuncSetAttribute(tile_kernel<kDepth, kPer>, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes) != cudaSuccess) return 0.0f;
  std::vector<float> ms(7);
  tile_kernel<kDepth, kPer><<<grid, threads, bytes>>>(data, out, span);
  for (float& m : ms) {
    cudaEventRecord(e0);
    tile_kernel<kDepth, kPer><<<grid, threads, bytes>>>(data, out, span);
    cudaEventRecord(e1);
    cudaEventSynchronize(e1);
    cudaEventElapsedTime(&m, e0, e1);
  }
  if (cudaGetLastError() != cudaSuccess) return 0.0f;
  std::sort(ms.begin(), ms.end());
  return ms[ms.size() / 2];
}

// `shared` bytes of shared memory a block (at least the ring): what sets the blocks a multiprocessor holds.
template <int kDepth>
float run_stream(const uint4* data, uint32_t* out, int64_t words, int64_t span, int threads, int shared, cudaEvent_t e0, cudaEvent_t e1) {
  const unsigned grid = static_cast<unsigned>(words / span);
  const int bytes = std::max(shared, kDepth * threads * 16);
  if (cudaFuncSetAttribute(stream_kernel<kDepth>, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes) != cudaSuccess) return 0.0f;
  std::vector<float> ms(7);
  stream_kernel<kDepth><<<grid, threads, bytes>>>(data, out, span);
  for (float& m : ms) {
    cudaEventRecord(e0);
    stream_kernel<kDepth><<<grid, threads, bytes>>>(data, out, span);
    cudaEventRecord(e1);
    cudaEventSynchronize(e1);
    cudaEventElapsedTime(&m, e0, e1);
  }
  if (cudaGetLastError() != cudaSuccess) return 0.0f;
  std::sort(ms.begin(), ms.end());
  return ms[ms.size() / 2];
}

}  // namespace

int main(int argc, char** argv) {
  const int64_t megabytes = argc > 1 ? std::atoll(argv[1]) : 2048;
  const int64_t bytes = megabytes << 20, words = bytes / 16;
  DeviceBuffer data(static_cast<size_t>(bytes)), out(size_t(1) << 22);
  cudaMemset(data.data(), 0x5a, static_cast<size_t>(bytes));
  cudaDeviceSynchronize();
  cudaEvent_t e0 = nullptr, e1 = nullptr;
  cudaEventCreate(&e0);
  cudaEventCreate(&e1);
  const uint4* d = static_cast<const uint4*>(data.data());
  uint32_t* o = static_cast<uint32_t*>(out.data());
  if (argc > 2 && std::string(argv[2]) == "holds") {
    // One group a thread on its way: the rate follows the blocks a multiprocessor holds, so its steps over the shared
    // memory asked for show where a multiprocessor goes from holding n blocks to n - 1.
    const int from = argc > 3 ? std::atoi(argv[3]) : 40000, to = argc > 4 ? std::atoi(argv[4]) : 168000, step = argc > 5 ? std::atoi(argv[5]) : 4000;
    std::printf("reading %lld MiB through shared memory, 1024 KiB a block, 128 threads, one group on its way\n%14s %9s\n", static_cast<long long>(megabytes),
                "shared bytes", "GB/s");
    for (int shared = from; shared <= to; shared += step) {
      const float ms = run_stream<1>(d, o, words, 1024 * 1024 / 16, 128, shared, e0, e1);
      std::printf("%14d %9.0f\n", shared, ms > 0.0f ? static_cast<double>(bytes) / 1e9 / (ms * 1e-3) : 0.0);
    }
    return 0;
  }
  if (argc > 2 && std::string(argv[2]) == "matrix") {
    // the same tiles from memory that lies one after the other, and from the rows of a matrix (a block's part
    // threads / 8 * loads rows): KiB a block, threads, loads a thread and tile, then ms by tiles on their way 1 / 2 / 4
    std::printf("reading %lld MiB through shared memory in tiles: one after the other | by the rows of a matrix\n%10s %8s %6s %9s %s\n", static_cast<long long>(megabytes),
                "KiB/block", "threads", "loads", "tile KiB", "ms by tiles on their way 1 / 2 / 4:  one after the other | by rows");
    for (int64_t kib : {512, 768, 1024}) {
      const int64_t span = kib * 1024 / 16;
      for (int threads : {128, 256}) {
#define FRT_MATRIX_ROW(per)                                                                                                                             \
  std::printf("%10lld %8d %6d %9d   %.4f %.4f %.4f | %.4f %.4f %.4f\n", static_cast<long long>(kib), threads, per, threads * per * 16 / 1024,          \
              run_tile<1, per>(d, o, words, span, threads, 0, e0, e1), run_tile<2, per>(d, o, words, span, threads, 0, e0, e1),                        \
              run_tile<4, per>(d, o, words, span, threads, 0, e0, e1), run_matrix<1, per>(d, o, words, span, threads, e0, e1),                         \
              run_matrix<2, per>(d, o, words, span, threads, e0, e1), run_matrix<4, per>(d, o, words, span, threads, e0, e1));
        FRT_MATRIX_ROW(4)
        FRT_MATRIX_ROW(8)
#undef FRT_MATRIX_ROW
      }
    }
    return 0;
  }
  if (argc > 2 && std::string(argv[2]) == "tiles") {
    // 1 MiB a block, 128 threads; a tile of 2 / 4 / 8 / 16 KiB (1 / 2 / 4 / 8 loads a thread), 1 / 2 / 4 / 8 tiles on their way
    std::printf("reading %lld MiB through shared memory in tiles, 1024 KiB a block, 128 threads\n%9s %10s %s\n", static_cast<long long>(megabytes), "tile KiB",
                "shared KB", "GB/s by tiles on their way 1 / 2 / 4 / 8");
    const int64_t span = 1024 * 1024 / 16;
    const auto rate = [&](float ms) { return ms > 0.0f ? static_cast<double>(bytes) / 1e9 / (ms * 1e-3) : 0.0; };
    for (int shared_kb : {40, 53, 80, 160}) {
      const int shared = shared_kb * 1000;
#define FRT_TILE_ROW(per)                                                                                                                              \
  std::printf("%9d %10d %9.0f %9.0f %9.0f %9.0f\n", 2 * per, shared_kb, 1 * per * 2048 <= shared ? rate(run_tile<1, per>(d, o, words, span, 128, shared, e0, e1)) : 0.0, \
              2 * per * 2048 <= shared ? rate(run_tile<2, per>(d, o, words, span, 128, shared, e0, e1)) : 0.0,                                         \
              4 * per * 2048 <= shared ? rate(run_tile<4, per>(d, o, words, span, 128, shared, e0, e1)) : 0.0,                                         \
              8 * per * 2048 <= shared ? rate(run_tile<8, per>(d, o, words, span, 128, shared, e0, e1)) : 0.0);
      FRT_TILE_ROW(1)
      FRT_TILE_ROW(2)
      FRT_TILE_ROW(4)
      FRT_TILE_ROW(8)
#undef FRT_TILE_ROW
    }
    return 0;
  }
  if (argc > 2 && std::string(argv[2]) == "stream") {
    std::printf("reading %lld MiB through shared memory\n%10s %8s %7s %10s %9s %9s\n", static_cast<long long>(megabytes), "KiB/block", "threads", "groups", "shared KB",
                "ms", "GB/s");
    for (int64_t kib : {64, 1024}) {
      const int64_t span = kib * 1024 / 16;
      for (int threads : {128, 256}) {
        for (int shared_kb : {0, 20, 40, 53, 80, 160}) {
          const int shared = shared_kb * 1000;
          const float ms[5] = {run_stream<1>(d, o, words, span, threads, shared, e0, e1), run_stream<2>(d, o, words, span, threads, shared, e0, e1),
                               run_stream<4>(d, o, words, span, threads, shared, e0, e1), run_stream<8>(d, o, words, span, threads, shared, e0, e1),
                               run_stream<16>(d, o, words, span, threads, shared, e0, e1)};
          const int depth[5] = {1, 2, 4, 8, 16};
          for (int i = 0; i < 5; ++i) {
            if (ms[i] <= 0.0f) continue;
            std::printf("%10lld %8d %7d %10d %9.3f %9.0f\n", static_cast<long long>(kib), threads, depth[i], std::max(shared, depth[i] * threads * 16) / 1000, ms[i],
                        static_cast<double>(bytes) / 1e9 / (ms[i] * 1e-3));
          }
        }
      }
    }
    return 0;
  }
  std::printf("reading %lld MiB\n%10s %8s %7s %9s %9s\n", static_cast<long long>(megabytes), "KiB/block", "threads", "chains", "ms", "GB/s");
  for (int64_t kib : {64, 256, 1024, 4096}) {
    const int64_t span = kib * 1024 / 16;
    for (int threads : {128, 256, 512}) {
      const float ms[3] = {run<1>(d, o, words, span, threads, e0, e1), run<4>(d, o, words, span, threads, e0, e1), run<8>(d, o, words, span, threads, e0, e1)};
      const int chains[3] = {1, 4, 8};
      for (int i = 0; i < 3; ++i)
        std::printf("%10lld %8d %7d %9.3f %9.0f\n", static_cast<long long>(kib), threads, chains[i], ms[i], static_cast<double>(bytes) / 1e9 / (ms[i] * 1e-3));
    }
  }
  return 0;
}
