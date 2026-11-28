// Does cuBLASLt compute a strided-batched bf16 product bit-identically to the same product one batch element at a time?
// Runs every joint-attention GEMM shape of the trainer (forward, recompute and backward, both query blocks) on random
// bf16 operands with batch = 1 per element and with batch = n, and counts differing output codes.
// Measured on one RTX 5090 (cuBLASLt 13): 8 of 12 shapes identical; out_b, dv_a, dk_a and dq_b differ at batch 8 and 16, also when
// the batched call is forced onto the single-element heuristic's algorithm.
// Usage: probe_batched_gemm [n=8]
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#include "core/blas.h"
#include "core/cuda_buffer.h"
#include "core/tensor.h"

using namespace flashrt_train;

namespace {

struct Shape {
  const char* name;
  bool ta;
  int64_t ar, ac;
  bool tb;
  int64_t br, bc;
};

std::vector<uint16_t> random_bf16(int64_t n, std::mt19937& rng, float sigma) {
  std::normal_distribution<float> normal(0.0f, sigma);
  std::vector<uint16_t> v(n);
  for (auto& x : v) x = f32_to_bf16(normal(rng));
  return v;
}

}  // namespace

int main(int argc, char** argv) {
  const int64_t n = argc > 1 ? std::atoll(argv[1]) : 8;
  const int64_t K = 1202, S = 50, H = 8, HD = 256;
  const Shape shapes[] = {
      {"logits_a  q*k^T", false, K * H, HD, true, K, HD},
      {"logits_b  q*k^T", false, S * H, HD, true, K, HD},
      {"out_a     p*v", false, K * H, K, false, K, HD},
      {"out_b     p*v", false, S * H, K, false, K, HD},
      {"dprobs_a  dy*v^T", false, K * H, HD, true, K, HD},
      {"dv_a      p^T*dy", true, K * H, K, false, K * H, HD},
      {"dq_a      dz*k", false, K * H, K, false, K, HD},
      {"dk_a      dz^T*q", true, K * H, K, false, K * H, HD},
      {"dprobs_b  dy*v^T", false, S * H, HD, true, K, HD},
      {"dv_b      p^T*dy", true, S * H, K, false, S * H, HD},
      {"dq_b      dz*k", false, S * H, K, false, K, HD},
      {"dk_b      dz^T*q", true, S * H, K, false, S * H, HD},
  };
  Blas blas;
  std::mt19937 rng(7);
  int failures = 0;
  for (const Shape& s : shapes) {
    const int64_t out_r = s.ta ? s.ac : s.ar, out_c = s.tb ? s.br : s.bc;
    const auto a_host = random_bf16(n * s.ar * s.ac, rng, 0.5f), b_host = random_bf16(n * s.br * s.bc, rng, 0.5f);
    DeviceBuffer a(a_host.size() * 2), b(b_host.size() * 2), c1(n * out_r * out_c * 2), c2(n * out_r * out_c * 2);
    copy_host_to_device(a.data(), a_host.data(), a.nbytes());
    copy_host_to_device(b.data(), b_host.data(), b.nbytes());
    for (int64_t i = 0; i < n; ++i) {
      blas.matmul_bf16(s.ta, static_cast<char*>(a.data()) + i * s.ar * s.ac * 2, s.ar, s.ac, s.tb, static_cast<char*>(b.data()) + i * s.br * s.bc * 2,
                       s.br, s.bc, static_cast<char*>(c1.data()) + i * out_r * out_c * 2, 1);
    }
    blas.matmul_bf16(s.ta, a.data(), s.ar, s.ac, s.tb, b.data(), s.br, s.bc, c2.data(), n);
    std::vector<uint16_t> h1(c1.nbytes() / 2), h2(c2.nbytes() / 2);
    copy_device_to_host(h1.data(), c1.data(), c1.nbytes());
    copy_device_to_host(h2.data(), c2.data(), c2.nbytes());
    size_t differ = 0;
    for (size_t i = 0; i < h1.size(); ++i) differ += h1[i] != h2[i];
    failures += differ != 0;
    std::printf("[%s] %-18s batch %lld: %zu of %zu codes differ\n", differ ? "DIFF" : "SAME", s.name, static_cast<long long>(n), differ, h1.size());
  }
  return failures == 0 ? 0 : 1;
}
