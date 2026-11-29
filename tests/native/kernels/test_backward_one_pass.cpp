// Backward kernels that write a forward tensor in the same pass, against the stated arithmetic:
//   masked_softmax_backward_with_probs_{bf16,f32_logits}: the gradient and the forward's bf16 probabilities, bit for bit
//     a host evaluation (z rounded as the logits' type says, exp from the device, the sums in the softmax order) and the
//     two kernels they stand for (masked_softmax_* and masked_softmax_backward_*);
//   geglu_{,logistic_}backward_with_product_rows_bf16: the product and both gradients, bit for bit the forward and
//     backward kernels of the form (the logistic form's division a host cannot evaluate bit for bit);
//   gelu_tanh_backward_with_act_bf16: the activation and the gradient, bit for bit gelu_tanh_bf16 and
//     gelu_tanh_backward_bf16 over every bf16 input.
// Every case has a control: the same comparison of an output from moved inputs (one element's sign turned), or of the
// other GeGLU form, must differ.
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

// ---- GeGLU backward writing the product ----
// gate | up as one [rows, 2 * width] tensor (the fused projection's output) with the gradients written over it, as the
// step calls it; or the packed form with its own tensors at `offset` elements (off 16-byte alignment: the scalar path).
void test_geglu_backward_with_product(bool logistic, int64_t rows, int64_t width, bool fused, int64_t offset) {
  const int64_t n = rows * width, in_stride = fused ? 2 * width : width;
  auto gate_up = random_bf16(static_cast<size_t>(2 * n + offset), 2.0f);  // [rows, 2 * width], or gate then up
  const auto d = random_bf16(static_cast<size_t>(n + offset), 0.05f);
  // edge values in the gate: zeros of either sign, large magnitudes, the smallest normals
  const uint16_t edges[] = {0x0000, 0x8000, 0x4120, 0xc120, 0x4300, 0xc300, 0x0080, 0x8080, 0x3f80, 0xbf80};
  for (size_t i = 0; i < sizeof edges / sizeof edges[0] && static_cast<int64_t>(i) < width; ++i) gate_up[offset + i] = edges[i];
  const auto run = [&](bool logistic_form, const std::vector<uint16_t>& in, std::vector<uint16_t>& prod, std::vector<uint16_t>& g_gate,
                       std::vector<uint16_t>& g_up, bool one_pass) {
    Dev dgu = upload(in), dd = upload(d), dprod((n + offset) * 2);
    uint16_t* gate = dgu.as<uint16_t>() + offset;
    uint16_t* up = fused ? gate + width : gate + n;
    const uint16_t* grad_out = dd.as<uint16_t>() + offset;
    uint16_t* p = dprod.as<uint16_t>() + offset;
    if (one_pass) {
      if (logistic_form) {
        kernels::geglu_logistic_backward_with_product_rows_bf16(gate, up, in_stride, grad_out, width, p, width, up, gate, in_stride, rows, width);
      } else {
        kernels::geglu_backward_with_product_rows_bf16(gate, up, in_stride, grad_out, width, p, width, up, gate, in_stride, rows, width);
      }
    } else if (fused) {  // the step's two passes: the product, then the gradients over gate and up
      if (logistic_form) {
        kernels::geglu_logistic_rows_bf16(gate, up, in_stride, p, width, rows, width);
        kernels::geglu_logistic_backward_rows_bf16(gate, up, in_stride, grad_out, width, up, gate, in_stride, rows, width);
      } else {
        kernels::geglu_rows_bf16(gate, up, in_stride, p, width, rows, width);
        kernels::geglu_backward_rows_bf16(gate, up, in_stride, grad_out, width, up, gate, in_stride, rows, width);
      }
    } else {  // the packed kernels
      if (logistic_form) {
        kernels::geglu_logistic_bf16(gate, up, p, n);
        kernels::geglu_logistic_backward_bf16(gate, up, grad_out, up, gate, n);
      } else {
        kernels::geglu_bf16(gate, up, p, n);
        kernels::geglu_backward_bf16(gate, up, grad_out, up, gate, n);
      }
    }
    prod = download<uint16_t>(dprod, n, offset);
    g_gate.assign(n, 0);
    g_up.assign(n, 0);
    const auto all = download<uint16_t>(dgu, 2 * n, offset);
    for (int64_t r = 0; r < rows; ++r)
      for (int64_t c = 0; c < width; ++c) {
        g_gate[r * width + c] = fused ? all[r * in_stride + c] : all[r * width + c];
        g_up[r * width + c] = fused ? all[r * in_stride + width + c] : all[n + r * width + c];
      }
  };
  std::vector<uint16_t> p1, gg1, gu1, p2, gg2, gu2, p3, gg3, gu3;
  run(logistic, gate_up, p1, gg1, gu1, true);
  run(logistic, gate_up, p2, gg2, gu2, false);
  char form[128];
  std::snprintf(form, sizeof form, "%s %s rows=%lld width=%lld%s", logistic ? "logistic" : "tanh", fused ? "gate|up rows" : "packed", (long long)rows,
                (long long)width, offset ? " unaligned" : "");
  const std::string f = form;
  expect_same("geglu product: " + f, p1, p2);
  expect_same("geglu grad_gate: " + f, gg1, gg2);
  expect_same("geglu grad_up: " + f, gu1, gu2);
  // controls: the other form's two passes; one gate element's sign turned
  run(!logistic, gate_up, p3, gg3, gu3, false);
  expect_differs("geglu product vs the other form: " + f, p1, p3);
  expect_differs("geglu grad_gate vs the other form: " + f, gg1, gg3);
  auto moved = gate_up;
  moved[offset + width / 2] ^= 0x8000u;
  run(logistic, moved, p3, gg3, gu3, true);
  expect_differs("geglu product, a gate moved: " + f, p3, p2);
}

// ---- GELU backward writing the activation ----
// Every bf16 value of x (offset elements off 16-byte alignment: the element path), against gelu_tanh_bf16 and
// gelu_tanh_backward_bf16; the control is the same comparison with grad_out's codes shifted by one element.
void test_gelu_backward_with_act(int64_t offset) {
  const int64_t n = 65536 * 2;
  std::vector<uint16_t> x(n + offset), d = random_bf16(n + offset, 0.05f);
  for (int64_t i = 0; i < n; ++i) x[offset + i] = static_cast<uint16_t>(i & 0xffff);
  Dev dx = upload(x), dd = upload(d), dd2 = upload(d), act((n + offset) * 2), act_ref((n + offset) * 2), g((n + offset) * 2);
  kernels::gelu_tanh_backward_with_act_bf16(dx.as<uint16_t>() + offset, dd.as<uint16_t>() + offset, act.as<uint16_t>() + offset, dd.as<uint16_t>() + offset, n);
  kernels::gelu_tanh_bf16(dx.as<uint16_t>() + offset, act_ref.as<uint16_t>() + offset, n);
  kernels::gelu_tanh_backward_bf16(dx.as<uint16_t>() + offset, dd2.as<uint16_t>() + offset, g.as<uint16_t>() + offset, n);
  const auto keep_codes = [&](std::vector<uint16_t> v) {  // NaN outputs compared as NaN, whatever their payload
    for (auto& c : v) c = (c & 0x7fffu) > 0x7f80u ? 0x7fc0u : c;
    return v;
  };
  const std::string f = offset ? " (element path)" : " (16-byte path)";
  expect_same("gelu act, every bf16 x" + f, keep_codes(download<uint16_t>(act, n, offset)), keep_codes(download<uint16_t>(act_ref, n, offset)));
  expect_same("gelu grad, every bf16 x" + f, keep_codes(download<uint16_t>(dd, n, offset)), keep_codes(download<uint16_t>(g, n, offset)));
  auto moved = d;
  std::rotate(moved.begin() + offset, moved.begin() + offset + 1, moved.end());
  Dev dm = upload(moved), act2((n + offset) * 2);
  kernels::gelu_tanh_backward_with_act_bf16(dx.as<uint16_t>() + offset, dm.as<uint16_t>() + offset, act2.as<uint16_t>() + offset, dm.as<uint16_t>() + offset, n);
  expect_differs("gelu grad, grad_out shifted" + f, keep_codes(download<uint16_t>(dm, n, offset)), keep_codes(download<uint16_t>(g, n, offset)));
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
  for (const bool logistic : {false, true}) {
    test_geglu_backward_with_product(logistic, 96, 2048, true, 0);
    test_geglu_backward_with_product(logistic, 64, 1024, false, 0);
    test_geglu_backward_with_product(logistic, 33, 1000, false, 3);
  }
  test_gelu_backward_with_act(0);
  test_gelu_backward_with_act(3);
  std::printf("backward one-pass kernels %s (%d failures)\n", failures == 0 ? "OK" : "FAILED", failures);
  return failures == 0 ? 0 : 1;
}
