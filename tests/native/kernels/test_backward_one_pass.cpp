// Backward kernels that write a forward tensor in the same pass, against the stated arithmetic:
//   masked_softmax_backward_with_probs_{bf16,f32_logits}: the gradient and the forward's bf16 probabilities, bit for bit
//     a host evaluation (z rounded as the logits' type says, exp from the device, the sums in the softmax order) and the
//     two kernels they stand for (masked_softmax_* and masked_softmax_backward_*).
// Every case has a control: the same comparison of an output from moved inputs (one element's sign turned) must differ.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "core/cuda_buffer.h"
#include "core/tensor.h"
#include "kernels/kernels.h"

using namespace flashrt_train;

namespace {

int failures = 0;
std::mt19937 rng(23);

float L(uint16_t v) { return bf16_to_f32(v); }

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
  Dev d(std::max<size_t>(host.size() * sizeof(T), 16));
  copy_host_to_device(d.buf.data(), host.data(), host.size() * sizeof(T));
  return d;
}

template <typename T>
std::vector<T> download(Dev& d, size_t count, size_t offset = 0) {
  std::vector<T> host(count);
  copy_device_to_host(host.data(), d.as<T>() + offset, count * sizeof(T));
  return host;
}

std::vector<float> device_exp(const std::vector<float>& x) {
  Dev in = upload(x), out(x.size() * sizeof(float));
  kernels::exp_f32(in.as<float>(), out.as<float>(), static_cast<int64_t>(x.size()));
  return download<float>(out, x.size());
}

size_t differing(const std::vector<uint16_t>& a, const std::vector<uint16_t>& b) {
  size_t n = 0;
  for (size_t i = 0; i < a.size(); ++i) n += a[i] != b[i];
  return n;
}

void expect_same(const std::string& what, const std::vector<uint16_t>& got, const std::vector<uint16_t>& ref) {
  const size_t n = differing(got, ref);
  std::printf("[%s] %-72s %zu of %zu differ\n", n ? "FAIL" : "PASS", what.c_str(), n, got.size());
  if (n) ++failures;
}

void expect_differs(const std::string& what, const std::vector<uint16_t>& got, const std::vector<uint16_t>& ref) {
  const size_t n = differing(got, ref);
  std::printf("[%s] %-72s %zu of %zu differ\n", n ? "PASS" : "FAIL", ("control: " + what).c_str(), n, got.size());
  if (!n) ++failures;
}

// The first k_len entries of every row of a [rows, pitch] buffer.
std::vector<uint16_t> keys_only(const std::vector<uint16_t>& v, int64_t rows, int64_t k_len, int64_t pitch) {
  std::vector<uint16_t> out(static_cast<size_t>(rows * k_len));
  for (int64_t t = 0; t < rows; ++t) std::copy(v.begin() + t * pitch, v.begin() + t * pitch + k_len, out.begin() + t * k_len);
  return out;
}

// The softmax rows' sums: 32 key sets, set c the 8-key runs 256 j + 8 c .. + 7 in key order, the set partials added in
// set order. `add(k, acc)` returns the partial after key k.
template <typename F>
float softmax_order(int64_t k_len, F add) {
  float total = 0.0f;
  for (int64_t c = 0; c < 32; ++c) {
    float acc = 0.0f;
    for (int64_t begin = c * 8; begin < k_len; begin += 256)
      for (int64_t k = begin; k < std::min(k_len, begin + 8); ++k) acc = add(k, acc);
    total += acc;
  }
  return total;
}

// ---- softmax backward writing the probabilities ----
// rows = batch * q_len * heads; the mask is [batch, q_len, pitch]; with `masked`, 30% of the keys are masked and the
// query rows of position 1 of every sample allow no key (their rows are uniform).
template <typename TL>
void test_softmax_backward_with_probs(int64_t q_len, int64_t k_len, int64_t pitch, bool masked) {
  constexpr bool kF32 = std::is_same<TL, float>::value;
  const int64_t batch = 2, heads = 2, rows = batch * q_len * heads;
  const float scale = 0.0625f;
  std::vector<TL> logits(rows * pitch);
  {
    const auto b = random_bf16(rows * pitch, 6.0f);
    std::normal_distribution<float> normal(0.0f, 6.0f);
    for (size_t i = 0; i < logits.size(); ++i) {
      if constexpr (kF32) {
        logits[i] = normal(rng);
      } else {
        logits[i] = b[i];
      }
    }
  }
  const auto dp = random_bf16(rows * pitch, 0.1f);
  std::vector<uint8_t> allowed(batch * q_len * pitch, 1);
  if (masked) {
    std::bernoulli_distribution coin(0.7);
    for (auto& a : allowed) a = coin(rng) ? 1 : 0;
    for (int64_t b = 0; b < batch; ++b) std::fill_n(allowed.begin() + (b * q_len + 1) * pitch, pitch, 0);
  }
  const auto mask_at = [&](int64_t t, int64_t k) {
    const int64_t per = q_len * heads;
    return allowed[((t / per) * q_len + (t % per) / heads) * pitch + k] != 0;
  };
  const auto on = [&](int64_t t, int64_t k) { return !masked || mask_at(t, k); };
  const auto z = [&](int64_t t, int64_t k) {
    if constexpr (kF32) {
      return logits[t * pitch + k] * scale;
    } else {
      return L(f32_to_bf16(L(logits[t * pitch + k]) * scale));
    }
  };

  // host evaluation
  std::vector<float> max_z(rows, -3.4028235e38f), count(rows, 0.0f), arg(rows * k_len);
  for (int64_t t = 0; t < rows; ++t) {
    for (int64_t k = 0; k < k_len; ++k)
      if (on(t, k)) {
        max_z[t] = std::max(max_z[t], z(t, k));
        count[t] += 1.0f;
      }
    for (int64_t k = 0; k < k_len; ++k) arg[t * k_len + k] = z(t, k) - max_z[t];
  }
  const std::vector<float> ex = device_exp(arg);
  std::vector<uint16_t> probs_ref(rows * k_len), grad_ref(rows * k_len);
  for (int64_t t = 0; t < rows; ++t) {
    const bool empty = count[t] == 0.0f;
    const float sum = softmax_order(k_len, [&](int64_t k, float acc) { return on(t, k) ? acc + ex[t * k_len + k] : acc; });
    const auto prob = [&](int64_t k) { return empty ? 1.0f / static_cast<float>(k_len) : ex[t * k_len + k] / sum; };
    const auto takes = [&](int64_t k) { return empty || on(t, k); };
    const float dot = softmax_order(k_len, [&](int64_t k, float acc) { return takes(k) ? std::fma(prob(k), L(dp[t * pitch + k]), acc) : acc; });
    for (int64_t k = 0; k < k_len; ++k) {
      probs_ref[t * k_len + k] = takes(k) ? f32_to_bf16(prob(k)) : static_cast<uint16_t>(0);
      grad_ref[t * k_len + k] = takes(k) ? f32_to_bf16(L(f32_to_bf16(prob(k) * (L(dp[t * pitch + k]) - dot))) * scale) : static_cast<uint16_t>(0);
    }
  }

  // device: the one pass in place (grad_logits over grad_probs, as the step calls it) and out of place, and the two
  // kernels it stands for
  Dev dl = upload(logits), da = upload(allowed), dg = upload(dp), dg2 = upload(dp), gout(rows * pitch * 2), probs(rows * pitch * 2);
  Dev probs2(rows * pitch * 2), fwd(rows * pitch * 2), bwd(rows * pitch * 2);
  const uint8_t* mask = masked ? da.as<uint8_t>() : nullptr;
  const auto one_pass = [&](const TL* lg, uint16_t* g_in, uint16_t* g_out, uint16_t* p_out) {
    if constexpr (kF32) {
      kernels::masked_softmax_backward_with_probs_f32_logits(lg, mask, g_in, g_out, p_out, scale, batch, q_len, heads, k_len, pitch);
    } else {
      kernels::masked_softmax_backward_with_probs_bf16(lg, mask, g_in, g_out, p_out, scale, batch, q_len, heads, k_len, pitch);
    }
  };
  one_pass(dl.as<TL>(), dg.as<uint16_t>(), dg.as<uint16_t>(), probs.as<uint16_t>());
  one_pass(dl.as<TL>(), dg2.as<uint16_t>(), gout.as<uint16_t>(), probs2.as<uint16_t>());
  if constexpr (kF32) {
    kernels::masked_softmax_f32_logits(dl.as<float>(), mask, fwd.as<uint16_t>(), scale, batch, q_len, heads, k_len, pitch);
    kernels::masked_softmax_backward_f32_logits(dl.as<float>(), mask, dg2.as<uint16_t>(), bwd.as<uint16_t>(), scale, batch, q_len, heads, k_len, pitch);
  } else {
    kernels::masked_softmax_bf16(dl.as<uint16_t>(), mask, fwd.as<uint16_t>(), scale, batch, q_len, heads, k_len, pitch);
    kernels::masked_softmax_backward_bf16(dl.as<uint16_t>(), mask, dg2.as<uint16_t>(), bwd.as<uint16_t>(), scale, batch, q_len, heads, k_len, pitch);
  }
  const auto keys = [&](Dev& d) { return keys_only(download<uint16_t>(d, rows * pitch), rows, k_len, pitch); };
  char form[128];
  std::snprintf(form, sizeof form, "%s logits rows=%lld k=%lld pitch=%lld%s", kF32 ? "fp32" : "bf16", (long long)rows, (long long)k_len,
                (long long)pitch, masked ? " masked" : "");
  const std::string f = form;
  const auto probs_got = keys(probs), grad_got = keys(dg);
  expect_same("probs vs host: " + f, probs_got, probs_ref);
  expect_same("grad (in place) vs host: " + f, grad_got, grad_ref);
  expect_same("probs vs the forward kernel: " + f, probs_got, keys(fwd));
  expect_same("grad vs the backward kernel: " + f, grad_got, keys(bwd));
  expect_same("out of place, probs and grad: " + f, keys(probs2), probs_got);
  expect_same("  grad", keys(gout), grad_got);

  // control: one logit of a row with allowed keys turned in sign moves that row's probabilities and gradient
  auto moved = logits;
  const int64_t t0 = 0, k0 = [&] {
    for (int64_t k = 0; k < k_len; ++k)
      if (on(t0, k) && z(t0, k) != 0.0f) return k;
    return int64_t{0};
  }();
  if constexpr (kF32) {
    moved[t0 * pitch + k0] = -moved[t0 * pitch + k0];
  } else {
    moved[t0 * pitch + k0] = static_cast<uint16_t>(moved[t0 * pitch + k0] ^ 0x8000u);
  }
  Dev dm = upload(moved), dgm = upload(dp), pm(rows * pitch * 2);
  one_pass(dm.as<TL>(), dgm.as<uint16_t>(), dgm.as<uint16_t>(), pm.as<uint16_t>());
  expect_differs("probs, a logit moved: " + f, keys(pm), probs_ref);
}

}  // namespace

int main() {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  // the joint attention's rows: ~1018 keys on a pitch of 1024 (four segments, 16-byte runs); a pitch equal to an even
  // key count (4-byte pieces); an odd one (elements); one segment; more than four segments; rows too long for a warp
  for (const bool masked : {true, false}) {
    test_softmax_backward_with_probs<uint16_t>(24, 1018, 1024, masked);
    test_softmax_backward_with_probs<float>(24, 1018, 1024, masked);
  }
  test_softmax_backward_with_probs<uint16_t>(16, 1018, 1018, true);
  test_softmax_backward_with_probs<uint16_t>(16, 1017, 1017, true);
  test_softmax_backward_with_probs<float>(16, 1017, 1017, true);
  test_softmax_backward_with_probs<uint16_t>(16, 200, 200, true);
  test_softmax_backward_with_probs<uint16_t>(8, 1800, 1800, true);
  test_softmax_backward_with_probs<float>(8, 1800, 1808, true);
  test_softmax_backward_with_probs<uint16_t>(4, 2100, 2104, true);
  test_softmax_backward_with_probs<float>(4, 2100, 2104, false);
  std::printf("backward one-pass kernels %s (%d failures)\n", failures == 0 ? "OK" : "FAILED", failures);
  return failures == 0 ? 0 : 1;
}
