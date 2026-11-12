// The fused SigLIP attention at the step's shape, timed alone (forward, forward from kept row statistics, backward),
// with a digest of every output so a rewritten kernel can be checked against this one.
// Usage: bench_vision_attention [images=96] [iters=20] [fp32_scores=1]
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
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

uint64_t digest(const DeviceBuffer& b, size_t bytes) {
  std::vector<unsigned char> h(bytes);
  cuda_synchronize();
  copy_device_to_host(h.data(), b.data(), bytes);
  uint64_t x = 1469598103934665603ull;
  for (unsigned char c : h) x = (x ^ c) * 1099511628211ull;
  return x;
}

void fill(DeviceBuffer& b, size_t n, uint32_t seed, float scale) {
  std::vector<uint16_t> h(n);
  uint32_t x = seed;
  for (auto& v : h) {
    x = x * 1664525u + 1013904223u;
    v = f32_to_bf16((static_cast<float>((x >> 8) & 0xffff) / 65535.0f * 2.0f - 1.0f) * scale);
  }
  copy_host_to_device(b.data(), h.data(), n * 2);
}
}  // namespace

int main(int argc, char** argv) {
  const int64_t B = argc > 1 ? std::atoll(argv[1]) : 96;
  const int iters = argc > 2 ? std::atoi(argv[2]) : 20;
  const bool f32 = argc > 3 ? std::atoi(argv[3]) != 0 : true;
  const int64_t T = 256, H = 16, HD = 72, D = H * HD;
  const size_t n = static_cast<size_t>(B * T * D), rows = static_cast<size_t>(B * H * T);
  DeviceBuffer q(n * 2), k(n * 2), v(n * 2), out(n * 2), dout(n * 2), dq(n * 2), dk(n * 2), dv(n * 2), m(rows * 4), l(rows * 4), dot(rows * 4);
  fill(q, n, 1, 2.0f);
  fill(k, n, 2, 2.0f);
  fill(v, n, 3, 1.0f);
  fill(dout, n, 4, 0.1f);
  const float scale = 1.0f / std::sqrt(static_cast<float>(HD));
  auto* qp = static_cast<const uint16_t*>(q.data());
  auto* kp = static_cast<const uint16_t*>(k.data());
  auto* vp = static_cast<const uint16_t*>(v.data());
  auto* op = static_cast<uint16_t*>(out.data());
  auto* mp = static_cast<float*>(m.data());
  auto* lp = static_cast<float*>(l.data());
  const double gflop = 4.0 * B * H * T * T * HD / 1e9;  // Q K^T and P V
  std::printf("images %lld, %lld tokens, %lld heads of %lld, fp32 scores %d\n", static_cast<long long>(B), static_cast<long long>(T),
              static_cast<long long>(H), static_cast<long long>(HD), f32 ? 1 : 0);
  double t = time_ms([&] { kernels::vision_attention_forward_bf16(qp, kp, vp, op, mp, lp, scale, B, T, H, HD, D, f32); }, iters);
  std::printf("  forward                %8.3f ms  %6.1f TFLOPS (two products)  out %016llx m %016llx l %016llx\n", t, gflop / t,
              static_cast<unsigned long long>(digest(out, n * 2)), static_cast<unsigned long long>(digest(m, rows * 4)),
              static_cast<unsigned long long>(digest(l, rows * 4)));
  t = time_ms([&] { kernels::vision_attention_forward_bf16(qp, kp, vp, op, mp, lp, scale, B, T, H, HD, D, f32, true); }, iters);
  std::printf("  forward (kept stats)   %8.3f ms  out %016llx\n", t, static_cast<unsigned long long>(digest(out, n * 2)));
  t = time_ms([&] {
    kernels::vision_attention_backward_bf16(qp, kp, vp, static_cast<const uint16_t*>(dout.data()), mp, lp, static_cast<float*>(dot.data()),
                                            static_cast<uint16_t*>(dq.data()), static_cast<uint16_t*>(dk.data()), static_cast<uint16_t*>(dv.data()), scale,
                                            B, T, H, HD, D, f32, op);
  }, iters);
  std::printf("  backward               %8.3f ms  %6.1f TFLOPS (five products)  dq %016llx dk %016llx dv %016llx\n", t, gflop * 2.5 / t,
              static_cast<unsigned long long>(digest(dq, n * 2)), static_cast<unsigned long long>(digest(dk, n * 2)),
              static_cast<unsigned long long>(digest(dv, n * 2)));
  return 0;
}
