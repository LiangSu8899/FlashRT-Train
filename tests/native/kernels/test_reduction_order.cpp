// Reduction-order contract: every row / column statistic the kernels compute equals, bit for bit, a host evaluation of the
// same arithmetic in the same order (fp32 partials over chunks of kReduceChunk elements, chunk partials summed in order).
// The engine's results must not depend on how a reduction is scheduled on the device.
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
std::mt19937 rng(11);

std::vector<uint16_t> random_bf16(size_t n, float scale) {
  std::normal_distribution<float> normal(0.0f, scale);
  std::vector<uint16_t> out(n);
  for (auto& v : out) v = f32_to_bf16(normal(rng));
  return out;
}

struct Dev {
  DeviceBuffer buf;
  size_t n;
  explicit Dev(size_t bytes) : buf(bytes), n(bytes) {}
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

// exp of every element, evaluated on the device: libm's expf and the device's can differ in the last bit, and the
// order contract is about the sums.
std::vector<float> device_exp(const std::vector<float>& x) {
  Dev in = upload(x), out(x.size() * sizeof(float));
  kernels::exp_f32(in.as<float>(), out.as<float>(), static_cast<int64_t>(x.size()));
  return download<float>(out, x.size());
}

template <typename T>
void expect_bitwise(const char* what, const std::vector<T>& got, const std::vector<T>& ref) {
  size_t mismatches = 0, first = got.size();
  for (size_t i = 0; i < got.size(); ++i) {
    if (std::memcmp(&got[i], &ref[i], sizeof(T)) != 0) {
      if (!mismatches) first = i;
      ++mismatches;
    }
  }
  std::printf("[%s] %-34s %zu of %zu differ", mismatches ? "FAIL" : "PASS", what, mismatches, got.size());
  if (mismatches) {
    std::printf(" (first at %zu: device %a host %a)", first, double(got[first]), double(ref[first]));
    ++failures;
  }
  std::printf("\n");
}

// Chunked row sum in the kernels' order: fp32 partials over chunks of kReduceChunk, summed in chunk order. `term(d)`
// returns the value to add; `product(d, a, b)` sets a and b for a fused multiply-add into the partial (the kernels
// write those accumulations as std::fma).
template <typename F>
float chunked_sum(int64_t dim, F term) {
  const int64_t chunks = (dim + kernels::kReduceChunk - 1) / kernels::kReduceChunk;
  float total = 0.0f;
  for (int64_t c = 0; c < chunks; ++c) {
    float acc = 0.0f;
    const int64_t begin = c * kernels::kReduceChunk, end = std::min(dim, begin + kernels::kReduceChunk);
    for (int64_t d = begin; d < end; ++d) acc += term(d);
    total += acc;
  }
  return total;
}

// Softmax row sums in the kernels' order: 32 key sets, set c = the 8-key runs 256 j + 8 c .. +7, each summed in key
// order, the set partials summed in set order.
template <typename F>
float softmax_sum(int64_t k_len, F term) {
  float total = 0.0f;
  for (int64_t c = 0; c < 32; ++c) {
    float acc = 0.0f;
    for (int64_t begin = c * 8; begin < k_len; begin += 256)
      for (int64_t k = begin; k < std::min(k_len, begin + 8); ++k) acc += term(k);
    total += acc;
  }
  return total;
}

template <typename F>
float softmax_fma_sum(int64_t k_len, F product) {
  float total = 0.0f;
  for (int64_t c = 0; c < 32; ++c) {
    float acc = 0.0f;
    for (int64_t begin = c * 8; begin < k_len; begin += 256)
      for (int64_t k = begin; k < std::min(k_len, begin + 8); ++k) {
        float a, b;
        product(k, a, b);
        acc = std::fma(a, b, acc);
      }
    total += acc;
  }
  return total;
}

template <typename F>
float chunked_fma_sum(int64_t dim, F product) {  // product(d, a, b): acc = fma(a, b, acc)
  const int64_t chunks = (dim + kernels::kReduceChunk - 1) / kernels::kReduceChunk;
  float total = 0.0f;
  for (int64_t c = 0; c < chunks; ++c) {
    float acc = 0.0f;
    const int64_t begin = c * kernels::kReduceChunk, end = std::min(dim, begin + kernels::kReduceChunk);
    for (int64_t d = begin; d < end; ++d) {
      float a, b;
      product(d, a, b);
      acc = std::fma(a, b, acc);
    }
    total += acc;
  }
  return total;
}

float L(uint16_t v) { return bf16_to_f32(v); }

void test_norm_statistics(int64_t rows, int64_t dim) {
  const auto x = random_bf16(rows * dim, 3.0f);
  Dev dx = upload(x);
  Dev inv(rows * 4), mean(rows * 4), inv2(rows * 4);
  const float eps = 1e-6f;
  kernels::row_inv_rms(dx.as<uint16_t>(), inv.as<float>(), eps, rows, dim);
  kernels::row_mean_inv_std(dx.as<uint16_t>(), mean.as<float>(), inv2.as<float>(), eps, rows, dim);
  std::vector<float> inv_ref(rows), mean_ref(rows), inv2_ref(rows);
  for (int64_t r = 0; r < rows; ++r) {
    const uint16_t* row = x.data() + r * dim;
    inv_ref[r] = 1.0f / std::sqrt(chunked_fma_sum(dim, [&](int64_t d, float& a, float& b) { a = b = L(row[d]); }) / static_cast<float>(dim) + eps);
    mean_ref[r] = chunked_sum(dim, [&](int64_t d) { return L(row[d]); }) / static_cast<float>(dim);
    const float m = mean_ref[r];
    inv2_ref[r] = 1.0f / std::sqrt(chunked_fma_sum(dim, [&](int64_t d, float& a, float& b) { a = b = L(row[d]) - m; }) / static_cast<float>(dim) + eps);
  }
  char name[96];
  std::snprintf(name, sizeof name, "row_inv_rms rows=%lld dim=%lld", (long long)rows, (long long)dim);
  expect_bitwise(name, download<float>(inv, rows), inv_ref);
  std::snprintf(name, sizeof name, "row_mean rows=%lld dim=%lld", (long long)rows, (long long)dim);
  expect_bitwise(name, download<float>(mean, rows), mean_ref);
  std::snprintf(name, sizeof name, "row_inv_std rows=%lld dim=%lld", (long long)rows, (long long)dim);
  expect_bitwise(name, download<float>(inv2, rows), inv2_ref);
}

// A row's norm in one launch (rms_norm_rows_bf16, layer_norm_rows_bf16) against the statistic kernels followed by the
// elementwise kernel: the same bits, the outputs and the statistics both; `offset` shifts the rows off 16-byte
// alignment (the scalar loads and stores). The control is the same norm of a row with one element's sign turned.
void test_norm_rows(int64_t rows, int64_t dim, bool f32_weight, int64_t offset = 0) {
  const float eps = 1e-6f;
  auto x = random_bf16(rows * dim + offset, 3.0f);
  const auto wb = random_bf16(dim, 0.5f), bb = random_bf16(dim, 0.5f);
  std::vector<float> wf(dim);
  for (int64_t d = 0; d < dim; ++d) wf[d] = L(wb[d]);
  Dev dx = upload(x), dwb = upload(wb), dbb = upload(bb), dwf = upload(wf);
  Dev inv_a(rows * 4), inv_b(rows * 4), mean_a(rows * 4), mean_b(rows * 4), out_a((rows * dim + offset) * 2), out_b((rows * dim + offset) * 2);
  const uint16_t* xp = dx.as<uint16_t>() + offset;
  const DTensor weight = f32_weight ? DTensor{dwf.as<float>(), {dim}, DType::F32} : DTensor{dwb.as<uint16_t>(), {dim}, DType::BF16};
  char name[128];
  const char* form = offset ? ", unaligned" : (kernels::row_norm_fits(dim) ? "" : ", rows too long for a block");
  // RMS norm
  kernels::row_inv_rms(xp, inv_a.as<float>(), eps, rows, dim);
  kernels::rms_norm_from_inv_bf16(xp, inv_a.as<float>(), weight, out_a.as<uint16_t>() + offset, rows, dim);
  kernels::rms_norm_rows_bf16(xp, weight, out_b.as<uint16_t>() + offset, inv_b.as<float>(), eps, rows, dim);
  const auto rms_ref = download<uint16_t>(out_a, rows * dim + offset);
  auto rms_got = download<uint16_t>(out_b, rows * dim + offset);
  std::copy(rms_ref.begin(), rms_ref.begin() + offset, rms_got.begin());  // the bytes before the rows are not written
  // the control: one element of the first row with its sign turned changes that row's outputs
  auto moved = x;
  moved[offset + dim / 2] ^= 0x8000;
  Dev dm = upload(moved), out_c((rows * dim + offset) * 2), inv_c(rows * 4);
  kernels::rms_norm_rows_bf16(dm.as<uint16_t>() + offset, weight, out_c.as<uint16_t>() + offset, inv_c.as<float>(), eps, rows, dim);
  auto control = download<uint16_t>(out_c, rows * dim + offset);
  std::copy(rms_ref.begin(), rms_ref.begin() + offset, control.begin());
  std::snprintf(name, sizeof name, "rms norm in one launch %lldx%lld %s%s", (long long)rows, (long long)dim, f32_weight ? "f32 w" : "bf16 w", form);
  expect_bitwise(name, rms_got, rms_ref);
  if (control == rms_ref) {
    std::printf("[FAIL] %s: the control did not differ\n", name);
    ++failures;
  }
  expect_bitwise("  its inv", download<float>(inv_b, rows), download<float>(inv_a, rows));
  if (f32_weight) return;  // the layer norm's parameters are bf16
  kernels::row_mean_inv_std(xp, mean_a.as<float>(), inv_a.as<float>(), eps, rows, dim);
  kernels::layer_norm_from_stats_bf16(xp, mean_a.as<float>(), inv_a.as<float>(), dwb.as<uint16_t>(), dbb.as<uint16_t>(), out_a.as<uint16_t>() + offset,
                                      rows, dim);
  kernels::layer_norm_rows_bf16(xp, dwb.as<uint16_t>(), dbb.as<uint16_t>(), out_b.as<uint16_t>() + offset, mean_b.as<float>(), inv_b.as<float>(), eps,
                                rows, dim);
  const auto ln_ref = download<uint16_t>(out_a, rows * dim + offset);
  auto ln_got = download<uint16_t>(out_b, rows * dim + offset);
  std::copy(ln_ref.begin(), ln_ref.begin() + offset, ln_got.begin());
  kernels::layer_norm_rows_bf16(dm.as<uint16_t>() + offset, dwb.as<uint16_t>(), dbb.as<uint16_t>(), out_c.as<uint16_t>() + offset, mean_b.as<float>(),
                                inv_c.as<float>(), eps, rows, dim);
  control = download<uint16_t>(out_c, rows * dim + offset);
  std::copy(ln_ref.begin(), ln_ref.begin() + offset, control.begin());
  std::snprintf(name, sizeof name, "layer norm in one launch %lldx%lld%s", (long long)rows, (long long)dim, form);
  expect_bitwise(name, ln_got, ln_ref);
  if (control == ln_ref) {
    std::printf("[FAIL] %s: the control did not differ\n", name);
    ++failures;
  }
  kernels::layer_norm_rows_bf16(xp, dwb.as<uint16_t>(), dbb.as<uint16_t>(), out_b.as<uint16_t>() + offset, mean_b.as<float>(), inv_b.as<float>(), eps,
                                rows, dim);
  expect_bitwise("  its mean", download<float>(mean_b, rows), download<float>(mean_a, rows));
  expect_bitwise("  its inv", download<float>(inv_b, rows), download<float>(inv_a, rows));
}

// The first k_len entries of every row of a [rows, pitch] buffer.
std::vector<uint16_t> keys_only(const std::vector<uint16_t>& v, int64_t rows, int64_t k_len, int64_t pitch) {
  std::vector<uint16_t> out(static_cast<size_t>(rows * k_len));
  for (int64_t t = 0; t < rows; ++t) std::copy(v.begin() + t * pitch, v.begin() + t * pitch + k_len, out.begin() + t * k_len);
  return out;
}

void test_softmax(int64_t rows, int64_t k_len, bool masked, int64_t pitch = 0) {
  pitch = pitch > 0 ? pitch : k_len;
  // rows = batch * q_len * heads with q_len = rows / heads, heads 2, batch 1
  const int64_t heads = 2, q_len = rows / heads, batch = 1;
  const float scale = 0.125f;
  const auto logits = random_bf16(rows * pitch, 2.0f);
  std::vector<uint8_t> allowed(q_len * pitch, 1);
  if (masked) {
    std::bernoulli_distribution coin(0.7);
    for (auto& a : allowed) a = coin(rng) ? 1 : 0;
  }
  Dev dl = upload(logits), da = upload(allowed), out(rows * pitch * 2);
  kernels::masked_softmax_bf16(dl.as<uint16_t>(), masked ? da.as<uint8_t>() : nullptr, out.as<uint16_t>(), scale, batch, q_len, heads, k_len, pitch);
  // z = bf16(logit * scale); max and count are exact in any order; exp(z - max) from the device; the sum in the
  // softmax order
  const auto z = [&](int64_t t, int64_t k) { return L(f32_to_bf16(L(logits[t * pitch + k]) * scale)); };
  const auto on = [&](int64_t t, int64_t k) { return !masked || allowed[(t / heads) * pitch + k] != 0; };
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
  std::vector<uint16_t> ref(rows * pitch, 0);
  for (int64_t t = 0; t < rows; ++t) {
    const float sum = softmax_sum(k_len, [&](int64_t k) { return on(t, k) ? ex[t * k_len + k] : 0.0f; });
    for (int64_t k = 0; k < k_len; ++k) {
      const uint16_t p = f32_to_bf16(ex[t * k_len + k] / sum);
      ref[t * pitch + k] = count[t] == 0.0f ? f32_to_bf16(1.0f / static_cast<float>(k_len)) : (on(t, k) ? p : static_cast<uint16_t>(0));
    }
  }
  char name[96];
  std::snprintf(name, sizeof name, "masked_softmax %s rows=%lld k=%lld pitch=%lld", masked ? "masked" : "unmasked", (long long)rows, (long long)k_len,
                (long long)pitch);
  expect_bitwise(name, keys_only(download<uint16_t>(out, rows * pitch), rows, k_len, pitch), keys_only(ref, rows, k_len, pitch));
}

void test_column_sums(int64_t rows, int64_t cols) {
  const auto g = random_bf16(rows * cols, 0.5f), acc0 = random_bf16(cols, 0.1f);
  Dev dg = upload(g), dacc = upload(acc0);
  kernels::sum_rows_accumulate_bf16(dg.as<uint16_t>(), dacc.as<uint16_t>(), rows, cols);
  std::vector<uint16_t> ref(cols);
  for (int64_t d = 0; d < cols; ++d) ref[d] = f32_to_bf16(L(acc0[d]) + chunked_sum(rows, [&](int64_t r) { return L(g[r * cols + d]); }));
  char name[96];
  std::snprintf(name, sizeof name, "sum_rows_accumulate rows=%lld cols=%lld", (long long)rows, (long long)cols);
  expect_bitwise(name, download<uint16_t>(dacc, cols), ref);
}

void test_layer_norm_backward(int64_t rows, int64_t dim) {
  const auto x = random_bf16(rows * dim, 3.0f), w = random_bf16(dim, 0.5f), dy = random_bf16(rows * dim, 0.3f);
  const auto gw0 = random_bf16(dim, 0.05f), gb0 = random_bf16(dim, 0.05f);
  Dev dx = upload(x), dw = upload(w), ddy = upload(dy), dgw = upload(gw0), dgb = upload(gb0);
  Dev mean(rows * 4), inv(rows * 4), dgx(rows * dim * 2);
  const float eps = 1e-6f;
  kernels::row_mean_inv_std(dx.as<uint16_t>(), mean.as<float>(), inv.as<float>(), eps, rows, dim);
  const auto mean_h = download<float>(mean, rows), inv_h = download<float>(inv, rows);
  kernels::layer_norm_backward_bf16(dx.as<uint16_t>(), mean.as<float>(), inv.as<float>(), dw.as<uint16_t>(), ddy.as<uint16_t>(), dgx.as<uint16_t>(),
                                    dgw.as<uint16_t>(), dgb.as<uint16_t>(), rows, dim);
  std::vector<uint16_t> gw_ref(dim), gb_ref(dim), gx_ref(rows * dim), gx_alt(rows * dim);
  for (int64_t d = 0; d < dim; ++d) {
    const float sw = chunked_fma_sum(rows, [&](int64_t r, float& a, float& b) { a = L(dy[r * dim + d]); b = (L(x[r * dim + d]) - mean_h[r]) * inv_h[r]; });
    const float sb = chunked_sum(rows, [&](int64_t r) { return L(dy[r * dim + d]); });
    gw_ref[d] = f32_to_bf16(L(gw0[d]) + sw);
    gb_ref[d] = f32_to_bf16(L(gb0[d]) + sb);
  }
  for (int64_t r = 0; r < rows; ++r) {
    const auto g = [&](int64_t d) { return L(dy[r * dim + d]) * L(w[d]); };
    const auto xh = [&](int64_t d) { return (L(x[r * dim + d]) - mean_h[r]) * inv_h[r]; };
    const float sum_g = chunked_sum(dim, [&](int64_t d) { return g(d); });
    const float sum_gx = chunked_fma_sum(dim, [&](int64_t d, float& a, float& b) { a = g(d); b = xh(d); });
    const float mean_g = sum_g / static_cast<float>(dim), mean_gx = sum_gx / static_cast<float>(dim);
    for (int64_t d = 0; d < dim; ++d) {
      // inv * (g - mean_g - x_hat * mean_gx): the device contracts the inner multiply-subtract (probed below)
      gx_ref[r * dim + d] = f32_to_bf16(inv_h[r] * std::fma(-xh(d), mean_gx, g(d) - mean_g));
      gx_alt[r * dim + d] = f32_to_bf16(inv_h[r] * (g(d) - mean_g - xh(d) * mean_gx));
    }
  }
  char name[96];
  std::snprintf(name, sizeof name, "layer_norm_backward dw rows=%lld dim=%lld", (long long)rows, (long long)dim);
  expect_bitwise(name, download<uint16_t>(dgw, dim), gw_ref);
  std::snprintf(name, sizeof name, "layer_norm_backward db rows=%lld dim=%lld", (long long)rows, (long long)dim);
  expect_bitwise(name, download<uint16_t>(dgb, dim), gb_ref);
  std::snprintf(name, sizeof name, "layer_norm_backward dx (fma form) rows=%lld dim=%lld", (long long)rows, (long long)dim);
  const auto gx = download<uint16_t>(dgx, rows * dim);
  size_t alt_mismatch = 0;
  for (size_t i = 0; i < gx.size(); ++i) alt_mismatch += gx[i] != gx_alt[i];
  std::printf("       (unfused form of the same: %zu differ)\n", alt_mismatch);
  expect_bitwise(name, gx, gx_ref);
}

void test_rms_norm_backward(int64_t rows, int64_t dim) {
  const auto x = random_bf16(rows * dim, 3.0f), w = random_bf16(dim, 0.3f), dy = random_bf16(rows * dim, 0.3f), gw0 = random_bf16(dim, 0.05f);
  Dev dx = upload(x), dw = upload(w), ddy = upload(dy), dgw = upload(gw0), inv(rows * 4), dgx(rows * dim * 2);
  kernels::row_inv_rms(dx.as<uint16_t>(), inv.as<float>(), 1e-6f, rows, dim);
  const auto inv_h = download<float>(inv, rows);
  kernels::rms_norm_backward_bf16(dx.as<uint16_t>(), inv.as<float>(), dw.as<uint16_t>(), ddy.as<uint16_t>(), dgx.as<uint16_t>(), dgw.as<uint16_t>(), rows, dim);
  std::vector<uint16_t> gw_ref(dim), gx_ref(rows * dim);
  std::vector<uint16_t> gx_alt1(rows * dim), gx_alt2(rows * dim);
  for (int64_t d = 0; d < dim; ++d)
    gw_ref[d] = f32_to_bf16(L(gw0[d]) + chunked_fma_sum(rows, [&](int64_t r, float& a, float& b) { a = L(dy[r * dim + d]); b = L(x[r * dim + d]) * inv_h[r]; }));
  for (int64_t r = 0; r < rows; ++r) {
    const auto g = [&](int64_t d) { return L(dy[r * dim + d]) * (1.0f + L(w[d])); };
    const float sum_gx = chunked_fma_sum(dim, [&](int64_t d, float& a, float& b) { a = g(d); b = L(x[r * dim + d]); });
    const float rr = inv_h[r], coef = rr * rr * rr / static_cast<float>(dim) * sum_gx;
    for (int64_t d = 0; d < dim; ++d) {
      // rr * g - coef * x: three candidate contractions
      const float xv = L(x[r * dim + d]);
      gx_ref[r * dim + d] = f32_to_bf16(std::fma(rr, g(d), -(coef * xv)));
      gx_alt1[r * dim + d] = f32_to_bf16(std::fma(-coef, xv, rr * g(d)));
      gx_alt2[r * dim + d] = f32_to_bf16(rr * g(d) - coef * xv);
    }
  }
  char name[96];
  std::snprintf(name, sizeof name, "rms_norm_backward dw rows=%lld dim=%lld", (long long)rows, (long long)dim);
  expect_bitwise(name, download<uint16_t>(dgw, dim), gw_ref);
  const auto gx = download<uint16_t>(dgx, rows * dim);
  size_t m1 = 0, m2 = 0;
  for (size_t i = 0; i < gx.size(); ++i) {
    m1 += gx[i] != gx_alt1[i];
    m2 += gx[i] != gx_alt2[i];
  }
  std::printf("       (fma(-coef, x, rr*g): %zu differ; unfused: %zu differ)\n", m1, m2);
  std::snprintf(name, sizeof name, "rms_norm_backward dx (fma(rr,g,-coef*x)) rows=%lld dim=%lld", (long long)rows, (long long)dim);
  expect_bitwise(name, gx, gx_ref);
}

void test_softmax_backward(int64_t rows, int64_t k_len, bool masked, int64_t pitch = 0) {
  pitch = pitch > 0 ? pitch : k_len;
  const int64_t heads = 2, q_len = rows / heads, batch = 1;
  const float scale = 0.125f;
  const auto logits = random_bf16(rows * pitch, 2.0f), dp = random_bf16(rows * pitch, 0.1f);
  std::vector<uint8_t> allowed(q_len * pitch, 1);
  if (masked) {
    std::bernoulli_distribution coin(0.7);
    for (auto& a : allowed) a = coin(rng) ? 1 : 0;
  }
  Dev dl = upload(logits), da = upload(allowed), ddp = upload(dp), out(rows * pitch * 2);
  kernels::masked_softmax_backward_bf16(dl.as<uint16_t>(), masked ? da.as<uint8_t>() : nullptr, ddp.as<uint16_t>(), out.as<uint16_t>(), scale, batch, q_len,
                                        heads, k_len, pitch);
  const auto z = [&](int64_t t, int64_t k) { return L(f32_to_bf16(L(logits[t * pitch + k]) * scale)); };
  const auto on = [&](int64_t t, int64_t k) { return !masked || allowed[(t / heads) * pitch + k] != 0; };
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
  std::vector<uint16_t> ref(rows * pitch, 0);
  for (int64_t t = 0; t < rows; ++t) {
    const float sum = softmax_sum(k_len, [&](int64_t k) { return on(t, k) ? ex[t * k_len + k] : 0.0f; });
    const bool empty = count[t] == 0.0f;
    const auto prob = [&](int64_t k) { return empty ? 1.0f / static_cast<float>(k_len) : ex[t * k_len + k] / sum; };
    const auto takes = [&](int64_t k) { return empty || on(t, k); };
    const float dot = softmax_fma_sum(k_len, [&](int64_t k, float& a, float& b) {
      a = takes(k) ? prob(k) : 0.0f;
      b = takes(k) ? L(dp[t * pitch + k]) : 0.0f;
    });
    for (int64_t k = 0; k < k_len; ++k) {
      const uint16_t g = f32_to_bf16(L(f32_to_bf16(prob(k) * (L(dp[t * pitch + k]) - dot))) * scale);
      ref[t * pitch + k] = takes(k) ? g : static_cast<uint16_t>(0);
    }
  }
  char name[96];
  std::snprintf(name, sizeof name, "softmax_backward %s rows=%lld k=%lld pitch=%lld", masked ? "masked" : "unmasked", (long long)rows, (long long)k_len,
                (long long)pitch);
  expect_bitwise(name, keys_only(download<uint16_t>(out, rows * pitch), rows, k_len, pitch), keys_only(ref, rows, k_len, pitch));
}

}  // namespace

int main() {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  test_norm_statistics(256, 1152);
  test_norm_statistics(37, 2048);
  test_norm_statistics(50, 1024);
  test_norm_rows(552, 2048, true);     // the language model's RMS norm: fp32 weight
  test_norm_rows(552, 2048, false);
  test_norm_rows(256, 1152, false);    // the vision tower's layer norm
  test_norm_rows(37, 1152, false, 1);  // off 16-byte alignment
  test_norm_rows(19, 1030, true);      // a last chunk that is not whole
  test_norm_rows(19, 1030, false);
  test_norm_rows(5, 12000, false);     // rows too long for one block: the separate launches
  test_softmax(64, 256, false);
  test_softmax(64, 1018, true);
  test_softmax(16, 1018, false);
  test_softmax(16, 1017, true);
  test_softmax(8, 2100, true);
  test_softmax(64, 1018, true, 1024);
  test_column_sums(1024, 1152);
  test_column_sums(3872, 2048);
  test_column_sums(4, 1152 * 256);
  test_layer_norm_backward(256, 1152);
  test_layer_norm_backward(1024, 1152);
  test_rms_norm_backward(968, 2048);
  test_softmax_backward(64, 256, false);
  test_softmax_backward(64, 1018, true);
  test_softmax_backward(64, 256, true);
  test_softmax_backward(16, 1017, true);
  test_softmax_backward(8, 2100, false);
  test_softmax_backward(64, 1018, true, 1024);
  std::printf("reduction order %s (%d failures)\n", failures == 0 ? "OK" : "FAILED", failures);
  return failures == 0 ? 0 : 1;
}
