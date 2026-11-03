// Masked softmax at the joint attention's shape, timed alone, with the bytes it moves: where the kernel stands against
// the device's bandwidth, and which of its streams (mask read, bf16 probabilities, fp32 probabilities) costs what.
// Each launch is bracketed by device events and the median over the launches is reported, so a busy host (other
// processes between two launches) does not count against the kernel.
// Usage: bench_softmax [batch=8] [keys=1202] [heads=8] [iters=50] [pitch=keys] [probs_pitch=pitch]
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "core/cuda_buffer.h"
#include "core/tensor.h"
#include "kernels/kernels.h"

using namespace flashrt_train;

namespace {
// Median device time of one launch over `iters` launches (the first is a warm-up).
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
}  // namespace

int main(int argc, char** argv) {
  const int64_t B = argc > 1 ? std::atoll(argv[1]) : 8, K = argc > 2 ? std::atoll(argv[2]) : 1202, H = argc > 3 ? std::atoll(argv[3]) : 8;
  const int iters = argc > 4 ? std::atoi(argv[4]) : 50;
  const int64_t P = argc > 5 ? std::atoll(argv[5]) : K;   // row pitch (keys)
  const int64_t PP = argc > 6 ? std::atoll(argv[6]) : P;  // row pitch of the fp32 probabilities
  const int64_t Q = K;  // block A: as many queries as keys
  const int64_t rows = B * Q * H, items = rows * P;
  DeviceBuffer logits(items * 2), probs(items * 2), p32(rows * PP * 4), mask(B * Q * P), d_probs(items * 2);
  {
    std::vector<uint16_t> host(items);
    uint32_t x = 12345;
    for (auto& v : host) {
      x = x * 1664525u + 1013904223u;
      v = f32_to_bf16(static_cast<float>((x >> 8) & 0xffff) / 65535.0f * 8.0f - 4.0f);
    }
    copy_host_to_device(logits.data(), host.data(), items * 2);
    copy_host_to_device(d_probs.data(), host.data(), items * 2);
    std::vector<uint8_t> m(B * Q * P);
    for (int64_t i = 0; i < B * Q * P; ++i) m[i] = (i % 7) != 0;
    copy_host_to_device(mask.data(), m.data(), m.size());
  }
  const float scale = 1.0f / 16.0f;
  const auto* lg = static_cast<const uint16_t*>(logits.data());
  auto* pb = static_cast<uint16_t*>(probs.data());
  auto* pf = static_cast<float*>(p32.data());
  const auto* mk = static_cast<const uint8_t*>(mask.data());
  auto* dp = static_cast<uint16_t*>(d_probs.data());
  const double gb = static_cast<double>(rows * K) / 1e9;
  std::printf("batch %lld, %lld x %lld keys (pitch %lld, fp32 probs pitch %lld), %lld heads: %.1f M items per call\n", static_cast<long long>(B),
              static_cast<long long>(Q), static_cast<long long>(K), static_cast<long long>(P), static_cast<long long>(PP), static_cast<long long>(H),
              rows * K / 1e6);
  struct Row {
    const char* name;
    double ms, bytes_per_item;
  };
  std::vector<Row> rows_out;
  rows_out.push_back({"softmax, mask, bf16 + fp32 probs", time_ms([&] { kernels::masked_softmax_with_probs_bf16(lg, mk, pb, pf, scale, B, Q, H, K, P, PP); }, iters), 9.0});
  rows_out.push_back({"softmax, mask, bf16 probs", time_ms([&] { kernels::masked_softmax_bf16(lg, mk, pb, scale, B, Q, H, K, P); }, iters), 5.0});
  rows_out.push_back({"softmax, no mask, bf16 probs", time_ms([&] { kernels::masked_softmax_bf16(lg, nullptr, pb, scale, B, Q, H, K, P); }, iters), 4.0});
  rows_out.push_back({"softmax backward from fp32 probs", time_ms([&] { kernels::masked_softmax_backward_from_probs_bf16(pf, mk, dp, pb, scale, B, Q, H, K, P, PP); }, iters), 9.0});
  rows_out.push_back({"softmax backward from logits", time_ms([&] { kernels::masked_softmax_backward_bf16(lg, mk, dp, pb, scale, B, Q, H, K, P); }, iters), 7.0});
  rows_out.push_back({"cast fp32 -> bf16 (kept probs -> bf16)", time_ms([&] { kernels::cast_f32_to_bf16_rows(pf, PP, pb, P, rows, K); }, iters), 6.0});
  for (const Row& r : rows_out) {
    std::printf("  %-40s %7.3f ms  %6.0f GB/s (%.0f B/item)\n", r.name, r.ms, gb * r.bytes_per_item / r.ms * 1e3, r.bytes_per_item);
  }
  return 0;
}
