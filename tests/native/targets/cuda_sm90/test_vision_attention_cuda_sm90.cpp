// cuda_sm90's SigLIP attention forward (kernels/vision_attention/cuda_sm90, wgmma) against the shared kernel with fp32
// scores: the same bits for the output and the row statistics, with and without kept statistics, and a negative
// control (one changed key moves the output).
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

#include "core/cuda_buffer.h"
#include "core/tensor.h"
#include "kernels/kernels.h"
#include "kernels/vision_attention/cuda_sm90/vision_attention_forward_bf16_cuda_sm90.h"

using namespace flashrt_train;

namespace {
int failures = 0;
std::vector<unsigned char> host(const DeviceBuffer& b, size_t bytes) {
  std::vector<unsigned char> h(bytes);
  cuda_synchronize();
  copy_device_to_host(h.data(), b.data(), bytes);
  return h;
}
void expect(bool ok, const char* what) {
  std::printf("  %-52s %s\n", what, ok ? "ok" : "FAILED");
  failures += ok ? 0 : 1;
}
}  // namespace

int main() {
  const int64_t B = 6, T = 256, H = 16, HD = 72, D = H * HD;
  const size_t n = static_cast<size_t>(B * T * D), rows = static_cast<size_t>(B * H * T);
  std::vector<uint16_t> hq(n), hk(n), hv(n);
  uint32_t x = 3;
  auto rnd = [&](float s) { x = x * 1664525u + 1013904223u; return f32_to_bf16((((x >> 8) & 0xffff) / 65535.0f * 2.0f - 1.0f) * s); };
  for (auto& e : hq) e = rnd(2.0f);
  for (auto& e : hk) e = rnd(2.0f);
  for (auto& e : hv) e = rnd(1.0f);
  DeviceBuffer q(n * 2), k(n * 2), v(n * 2), o_ref(n * 2), o(n * 2), m_ref(rows * 4), l_ref(rows * 4), m(rows * 4), l(rows * 4);
  copy_host_to_device(q.data(), hq.data(), n * 2);
  copy_host_to_device(k.data(), hk.data(), n * 2);
  copy_host_to_device(v.data(), hv.data(), n * 2);
  const float scale = 1.0f / std::sqrt(static_cast<float>(HD));
  auto* qp = static_cast<const uint16_t*>(q.data());
  auto* kp = static_cast<const uint16_t*>(k.data());
  auto* vp = static_cast<const uint16_t*>(v.data());
  kernels::vision_attention_forward_bf16(qp, kp, vp, static_cast<uint16_t*>(o_ref.data()), static_cast<float*>(m_ref.data()),
                                         static_cast<float*>(l_ref.data()), scale, B, T, H, HD, D, true);
  const bool ran = kernels::cuda_sm90::vision_attention_forward_bf16(qp, kp, vp, static_cast<uint16_t*>(o.data()), static_cast<float*>(m.data()),
                                                                     static_cast<float*>(l.data()), scale, B, T, H, HD, D, false);
  expect(ran, "the target kernel covers the SigLIP shape");
  expect(host(o, n * 2) == host(o_ref, n * 2), "output: the same bits as the shared kernel");
  expect(host(m, rows * 4) == host(m_ref, rows * 4), "row max: the same bits");
  expect(host(l, rows * 4) == host(l_ref, rows * 4), "row sum: the same bits");
  cuda_synchronize();
  DeviceBuffer o2(n * 2);
  kernels::cuda_sm90::vision_attention_forward_bf16(qp, kp, vp, static_cast<uint16_t*>(o2.data()), static_cast<float*>(m.data()), static_cast<float*>(l.data()),
                                                    scale, B, T, H, HD, D, true);
  expect(host(o2, n * 2) == host(o_ref, n * 2), "kept statistics: the same output bits");
  hk[5 * D + 3] = f32_to_bf16(7.0f);  // negative control: one key value changed
  copy_host_to_device(k.data(), hk.data(), n * 2);
  kernels::cuda_sm90::vision_attention_forward_bf16(qp, kp, vp, static_cast<uint16_t*>(o2.data()), static_cast<float*>(m.data()), static_cast<float*>(l.data()),
                                                    scale, B, T, H, HD, D, false);
  expect(host(o2, n * 2) != host(o_ref, n * 2), "negative control: a changed key changes the output");
  expect(!kernels::cuda_sm90::vision_attention_forward_bf16(qp, kp, vp, static_cast<uint16_t*>(o2.data()), static_cast<float*>(m.data()),
                                                            static_cast<float*>(l.data()), scale, B, 128, H, HD, D, false),
         "an uncovered shape is declined");
  std::printf(failures ? "cuda_sm90 vision attention FAILED (%d failures)\n" : "cuda_sm90 vision attention OK (%d failures)\n", failures);
  return failures ? 1 : 0;
}
