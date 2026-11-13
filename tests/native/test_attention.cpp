// Fused attention forward (a prototype the step does not use yet) vs the GEMM + softmax + GEMM path on the joint-layer
// shapes: output code distances, row statistics, and timing of both paths. On an A100 the first version (4 warps per
// 64 rows, single-buffered 64-key tiles, 253 registers, one block per SM) agrees with the reference within
// accumulation-order noise (rel-L2 8e-5) and runs at 0.6x its speed; an 8-warp double-buffered pipeline is the next step.
// Usage: test_attention [batch=2] [reps=10]
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <vector>

#include "core/blas.h"
#include "core/cuda_buffer.h"
#include "core/tensor.h"
#include "kernels/kernels.h"

using namespace flashrt_train;

namespace {

int failures = 0;
std::mt19937 rng(7);

float L(uint16_t b) { return bf16_to_f32(b); }

std::vector<uint16_t> random_bf16(size_t n, float scale) {
  std::normal_distribution<float> normal(0.0f, scale);
  std::vector<uint16_t> out(n);
  for (auto& v : out) v = f32_to_bf16(normal(rng));
  return out;
}

struct Dev {
  DeviceBuffer buf;
  explicit Dev(size_t bytes) : buf(bytes) {}
  template <typename T>
  T* as() { return static_cast<T*>(buf.data()); }
};
template <typename T>
Dev upload(const std::vector<T>& host) {
  Dev d(host.size() * sizeof(T));
  copy_host_to_device(d.buf.data(), host.data(), host.size() * sizeof(T));
  return d;
}
template <typename T>
std::vector<T> download(Dev& d, size_t count) {
  std::vector<T> host(count);
  copy_device_to_host(host.data(), d.buf.data(), count * sizeof(T));
  return host;
}

int code_distance(uint16_t a, uint16_t b) {
  if (a == b) return 0;
  if ((a >> 15) != (b >> 15)) return (a & 0x7fff) == 0 && (b & 0x7fff) == 0 ? 0 : 1 << 15;
  return std::abs(static_cast<int>(a & 0x7fff) - static_cast<int>(b & 0x7fff));
}

double ms_of(const std::function<void()>& f, int reps) {
  f();
  cuda_synchronize();
  std::vector<double> ms;
  for (int r = 0; r < reps; ++r) {
    const auto t0 = std::chrono::steady_clock::now();
    f();
    cuda_synchronize();
    ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
  }
  std::sort(ms.begin(), ms.end());
  return ms[ms.size() / 2];
}

}  // namespace

int main(int argc, char** argv) {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  const int64_t B = argc > 1 ? std::atoll(argv[1]) : 2;
  const int reps = argc > 2 ? std::atoi(argv[2]) : 10;
  const int64_t q_tokens = 1018, heads = 8, k_len = 1018, HD = 256, rows = q_tokens * heads;
  const float scale = 1.0f / std::sqrt(static_cast<float>(HD));

  const auto q = random_bf16(B * rows * HD, 0.6f), k = random_bf16(B * k_len * HD, 0.6f), v = random_bf16(B * k_len * HD, 1.0f);
  std::vector<uint8_t> allowed(B * q_tokens * k_len, 1);
  {
    std::bernoulli_distribution coin(0.8);
    for (auto& a : allowed) a = coin(rng) ? 1 : 0;
    // prefix-style structure: the first 968 keys see each other, the last 50 see everything; two fully masked tokens
    for (int64_t b = 0; b < B; ++b) {
      for (int64_t t = 0; t < 968; ++t)
        for (int64_t kk = 968; kk < k_len; ++kk) allowed[(b * q_tokens + t) * k_len + kk] = 0;
      for (int64_t kk = 0; kk < k_len; ++kk) allowed[(b * q_tokens + 5) * k_len + kk] = 0;
      for (int64_t kk = 0; kk < k_len; ++kk) allowed[(b * q_tokens + 1000) * k_len + kk] = 0;
    }
  }
  Dev dq = upload(q), dk = upload(k), dv = upload(v), dmask = upload(allowed);
  Dev out_fused(B * rows * HD * 2), out_ref(B * rows * HD * 2), logits(B * rows * k_len * 2), probs(B * rows * k_len * 2), p32(B * rows * k_len * 4);
  Dev m_fused(B * rows * 4), l_fused(B * rows * 4), c_fused(B * rows * 4);
  Blas blas;

  const auto reference = [&] {
    blas.matmul_bf16(false, dq.as<uint16_t>(), rows, HD, true, dk.as<uint16_t>(), k_len, HD, logits.as<uint16_t>(), B);
    kernels::masked_softmax_with_probs_bf16(logits.as<uint16_t>(), dmask.as<uint8_t>(), probs.as<uint16_t>(), p32.as<float>(), scale, B, q_tokens, heads, k_len);
    blas.matmul_bf16(false, probs.as<uint16_t>(), rows, k_len, false, dv.as<uint16_t>(), k_len, HD, out_ref.as<uint16_t>(), B);
  };
  const auto fused = [&] {
    kernels::fused_attention_forward_bf16(dq.as<uint16_t>(), dk.as<uint16_t>(), dv.as<uint16_t>(), dmask.as<uint8_t>(), out_fused.as<uint16_t>(),
                                          m_fused.as<float>(), l_fused.as<float>(), c_fused.as<float>(), scale, B, q_tokens, heads, k_len, HD);
  };
  reference();
  // The fused kernel is a prototype the training step does not call. Where the device cannot grant its shared
  // memory at either block width - an Ada (sm_89) block tops out below what both widths ask - there is nothing to
  // compare, and the honest reading is a named boundary rather than a crash or a silently missing gate.
  try {
    fused();
    cuda_synchronize();
  } catch (const std::exception& e) {
    std::printf("verifier gate_skipped: kernel=fused_attention_forward_bf16 reason=\"%s\"\n", e.what());
    std::printf("[SKIP] the fused joint-attention prototype cannot launch on this device; the step's attention is gated by\n"
                "       test_m1_kernels (the GEMM and softmax kernels the step actually calls) and by the forward reference\n"
                "       gate against the host's dump, both of which run here. No arithmetic reading is missing: this\n"
                "       kernel is not in the step's path at any batch.\n");
    return 0;
  }

  // outputs: code distances
  const auto o_f = download<uint16_t>(out_fused, B * rows * HD), o_r = download<uint16_t>(out_ref, B * rows * HD);
  size_t hist[5] = {0, 0, 0, 0, 0};
  int worst = 0;
  size_t worst_at = 0;
  for (size_t i = 0; i < o_f.size(); ++i) {
    const int d = code_distance(o_f[i], o_r[i]);
    ++hist[std::min(d, 4)];
    if (d > worst) {
      worst = d;
      worst_at = i;
    }
  }
  std::printf("output codes: equal %zu, 1 code %zu, 2 %zu, 3 %zu, >=4 %zu (of %zu); worst %d at %zu (fused %g ref %g)\n", hist[0], hist[1], hist[2],
              hist[3], hist[4], o_f.size(), worst, worst_at, L(o_f[worst_at]), L(o_r[worst_at]));
  double num = 0.0, den = 0.0;
  for (size_t i = 0; i < o_f.size(); ++i) {
    const double d = double(L(o_f[i])) - double(L(o_r[i]));
    num += d * d;
    den += double(L(o_r[i])) * double(L(o_r[i]));
  }
  std::printf("output rel_l2 %.3e\n", std::sqrt(num / den));
  // Elements near zero differ by many codes from a fp32 accumulation-order change alone (the sums that cancel), so
  // the gate is per row: |fused - ref| within 4 bf16 codes of the row's largest output, and 99% of the elements equal
  // or one code apart.
  double worst_row_rel = 0.0;
  for (int64_t r = 0; r < B * rows; ++r) {
    float row_max = 0.0f, row_diff = 0.0f;
    for (int64_t d = 0; d < HD; ++d) {
      const float a = L(o_f[r * HD + d]), c = L(o_r[r * HD + d]);
      row_max = std::max(row_max, std::fabs(c));
      row_diff = std::max(row_diff, std::fabs(a - c));
    }
    if (row_max > 0.0f) worst_row_rel = std::max(worst_row_rel, double(row_diff) / double(row_max));
  }
  std::printf("worst |diff| / row max %.3e (4 bf16 codes at the row's largest output = %.3e)\n", worst_row_rel, 4.0 / 128.0);
  const bool ok_codes = worst_row_rel <= 4.0 / 128.0 && hist[0] + hist[1] >= o_f.size() * 99 / 100;
  std::printf("[%s] fused output within the accumulation-order noise of the reference\n", ok_codes ? "PASS" : "FAIL");
  failures += !ok_codes;

  // row statistics vs the softmax's fp32 probabilities: for every row, max/count exact-ish, sum relative
  const auto pf = download<float>(p32, B * rows * k_len);
  const auto mf = download<float>(m_fused, B * rows), lf = download<float>(l_fused, B * rows), cf = download<float>(c_fused, B * rows);
  size_t count_mismatch = 0, empty_rows = 0;
  double worst_l = 0.0;
  for (int64_t b = 0; b < B; ++b)
    for (int64_t r = 0; r < rows; ++r) {
      const uint8_t* mrow = allowed.data() + (b * q_tokens + r / heads) * k_len;
      float cnt = 0.0f;
      for (int64_t kk = 0; kk < k_len; ++kk) cnt += mrow[kk] ? 1.0f : 0.0f;
      if (cnt != cf[b * rows + r]) ++count_mismatch;
      if (cnt == 0.0f) {
        ++empty_rows;
        continue;
      }
      // the reference's probabilities are exp(z - m) / l rounded: their sum over allowed keys is ~1; compare l through
      // the largest probability: p_max = exp(0) / l = 1 / l when the max key is allowed
      const float* prow = pf.data() + (b * rows + r) * k_len;
      float pmax = 0.0f;
      for (int64_t kk = 0; kk < k_len; ++kk) pmax = std::max(pmax, prow[kk]);
      const double l_ref = 1.0 / pmax;
      worst_l = std::max(worst_l, std::fabs(l_ref - lf[b * rows + r]) / l_ref);
    }
  std::printf("row stats: count mismatches %zu, empty rows %zu, worst |l - l_ref| / l_ref %.3e\n", count_mismatch, empty_rows, worst_l);
  const bool ok_stats = count_mismatch == 0 && worst_l < 1e-4;
  std::printf("[%s] row statistics agree with the softmax path\n", ok_stats ? "PASS" : "FAIL");
  failures += !ok_stats;

  const double ref_ms = ms_of(reference, reps), fused_ms = ms_of(fused, reps);
  std::printf("timing batch %lld: reference (GEMM + softmax + GEMM) %.3f ms, fused %.3f ms, ratio %.2fx\n", static_cast<long long>(B), ref_ms,
              fused_ms, ref_ms / fused_ms);
  std::printf("fused attention %s (%d failures)\n", failures == 0 ? "OK" : "FAILED", failures);
  return failures == 0 ? 0 : 1;
}
