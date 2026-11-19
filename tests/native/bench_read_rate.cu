// How fast can this device read memory, with nothing else to do?
// A decode step of a large model reads every weight once for a few rows of activations: its floor is the weights'
// bytes over the device's read rate. This reads a buffer larger than the cache with 16-byte loads and folds it into
// one word per thread, for several layouts of the work (bytes per block, loads in flight per thread), so the rate a
// GEMM reaches (tests/native/probe_pinned_gemm) can be read against what the device gives a kernel that only reads.
// Usage: bench_read_rate [megabytes=2048]
#include <cuda_runtime_api.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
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
