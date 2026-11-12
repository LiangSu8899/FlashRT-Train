// The per-row reductions at the step's shapes, timed alone, with the bytes they read and a digest of every output (a
// restructured reduction must keep the digests: the same arithmetic in the same order). Each launch is bracketed by
// device events and the median over the launches is reported.
// Usage: bench_row_reduce [rows=24576] [dim=1152] [iters=50]
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "core/cuda_buffer.h"
#include "core/tensor.h"
#include "kernels/kernels.h"

using namespace flashrt_train;

namespace {
template <typename F>
double time_ms(F&& f, int iters) {
  cudaStream_t stream = static_cast<cudaStream_t>(compute_stream());
  std::vector<cudaEvent_t> ev(2 * iters);
  for (auto& e : ev) check_cuda(cudaEventCreate(&e), "cudaEventCreate");
  f();
  cuda_synchronize();
  for (int i = 0; i < iters; ++i) {
    check_cuda(cudaEventRecord(ev[2 * i], stream), "cudaEventRecord");
    f();
    check_cuda(cudaEventRecord(ev[2 * i + 1], stream), "cudaEventRecord");
  }
  cuda_synchronize();
  std::vector<float> ms(iters);
  for (int i = 0; i < iters; ++i) check_cuda(cudaEventElapsedTime(&ms[i], ev[2 * i], ev[2 * i + 1]), "cudaEventElapsedTime");
  for (auto& e : ev) cudaEventDestroy(e);
  std::sort(ms.begin(), ms.end());
  return ms[iters / 2];
}

uint64_t digest(const DeviceBuffer& b, int64_t bytes) {
  std::vector<unsigned char> h(bytes);
  cuda_synchronize();
  copy_device_to_host(h.data(), b.data(), bytes);
  uint64_t x = 1469598103934665603ull;
  for (unsigned char c : h) x = (x ^ c) * 1099511628211ull;
  return x;
}

void fill_bf16(DeviceBuffer& b, int64_t n, uint32_t seed, float lo, float hi) {
  std::vector<uint16_t> host(n);
  uint32_t x = seed;
  for (auto& v : host) {
    x = x * 1664525u + 1013904223u;
    v = f32_to_bf16(lo + static_cast<float>((x >> 8) & 0xffff) / 65535.0f * (hi - lo));
  }
  copy_host_to_device(b.data(), host.data(), n * 2);
}
}  // namespace

int main(int argc, char** argv) {
  const int64_t R = argc > 1 ? std::atoll(argv[1]) : 24576, D = argc > 2 ? std::atoll(argv[2]) : 1152;
  const int iters = argc > 3 ? std::atoi(argv[3]) : 50;
  DeviceBuffer x(R * D * 2), go(R * D * 2), w(D * 2), b(D * 2), gx(R * D * 2), gw(D * 2), gb(D * 2), mean(R * 4), inv(R * 4);
  fill_bf16(x, R * D, 1, -3.0f, 3.0f);
  fill_bf16(go, R * D, 2, -1.0f, 1.0f);
  fill_bf16(w, D, 3, 0.5f, 1.5f);
  fill_bf16(b, D, 4, -0.1f, 0.1f);
  const auto* xp = static_cast<const uint16_t*>(x.data());
  const auto* gop = static_cast<const uint16_t*>(go.data());
  const auto* wp = static_cast<const uint16_t*>(w.data());
  auto* mp = static_cast<float*>(mean.data());
  auto* ip = static_cast<float*>(inv.data());
  const double mb = static_cast<double>(R * D * 2) / 1e6;  // one bf16 [R, D] stream
  std::printf("rows %lld, dim %lld: %.1f MB per bf16 stream\n", static_cast<long long>(R), static_cast<long long>(D), mb);
  const auto line = [&](const char* name, double ms, double streams, uint64_t d) {
    std::printf("  %-28s %8.2f us  %6.0f GB/s  digest %016llx\n", name, ms * 1e3, mb * streams / ms, static_cast<unsigned long long>(d));
  };
  double t = time_ms([&] { kernels::row_inv_rms(xp, ip, 1e-6f, R, D); }, iters);
  line("row_inv_rms", t, 1, digest(inv, R * 4));
  t = time_ms([&] { kernels::row_mean_inv_std(xp, mp, ip, 1e-6f, R, D); }, iters);
  line("row_mean_inv_std (2 passes)", t, 2, digest(mean, R * 4) ^ digest(inv, R * 4));
  t = time_ms([&] { kernels::layer_norm_backward_bf16(xp, mp, ip, wp, gop, static_cast<uint16_t*>(gx.data()), static_cast<uint16_t*>(gw.data()),
                                                      static_cast<uint16_t*>(gb.data()), R, D, false); }, iters);
  line("layer_norm_backward (all)", t, 3, digest(gx, R * D * 2));
  return 0;
}
