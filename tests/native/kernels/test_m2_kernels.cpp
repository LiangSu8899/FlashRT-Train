// M2a: backward kernels on the GPU vs host references computed with the same fp32/fp64 arithmetic.
// (Formula correctness itself is covered by the host-only finite-difference test test_backward_math.)
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <random>
#include <string>
#include <vector>

#include "core/cuda_buffer.h"
#include "kernels/kernels.h"
#include "core/tensor.h"

using namespace flashrt_train;

namespace {

int failures = 0;
std::mt19937 rng(424242);

std::vector<uint16_t> random_bf16(size_t n, float std_dev = 1.0f, float mean = 0.0f) {
  std::normal_distribution<float> normal(mean, std_dev);
  std::vector<uint16_t> out(n);
  for (auto& v : out) v = f32_to_bf16(normal(rng));
  return out;
}

template <typename T>
struct Dev {
  DeviceBuffer buffer;
  size_t count;
  explicit Dev(size_t n) : buffer(std::max<size_t>(n, 1) * sizeof(T)), count(n) {}
  explicit Dev(const std::vector<T>& host) : Dev(host.size()) {
    copy_host_to_device(buffer.data(), host.data(), host.size() * sizeof(T));
  }
  T* ptr() const { return static_cast<T*>(buffer.data()); }
  std::vector<T> download() const {
    std::vector<T> host(count);
    copy_device_to_host(host.data(), buffer.data(), count * sizeof(T));
    return host;
  }
};

float L(uint16_t v) { return bf16_to_f32(v); }
uint16_t S(float v) { return f32_to_bf16(v); }

// fp32 sum in the device reduction order: consecutive chunks of kernels::kReduceChunk, then the chunk sums in order.
template <typename F>
float chunked_sum(int64_t n, F term) {
  float total = 0.0f;
  for (int64_t c = 0; c < n; c += kernels::kReduceChunk) {
    float acc = 0.0f;
    for (int64_t j = c; j < std::min(n, c + kernels::kReduceChunk); ++j) acc += term(j);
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

int code_distance(uint16_t a, uint16_t b) {
  if (a == b) return 0;
  if ((a >> 15) != (b >> 15)) return (a & 0x7fff) == 0 && (b & 0x7fff) == 0 ? 0 : 1 << 15;
  return std::abs(static_cast<int>(a & 0x7fff) - static_cast<int>(b & 0x7fff));
}

// abs_tolerance > 0 additionally accepts entries whose absolute error is below it: nvcc contracts a * b - c * d into
// fma on the device (-fmad default) and the host does not, a sub-ulp difference that only shows up in bf16 codes where
// the output nearly cancels.
void check_codes(const char* name, const std::vector<uint16_t>& got, const std::vector<uint16_t>& ref, int tolerance = 1,
                 float abs_tolerance = 0.0f) {
  int worst = 0;
  size_t at = 0, off = 0;
  for (size_t i = 0; i < got.size(); ++i) {
    int d = code_distance(got[i], ref[i]);
    if (d > tolerance && abs_tolerance > 0.0f && std::fabs(L(got[i]) - L(ref[i])) <= abs_tolerance) d = 0;
    if (d > worst) {
      worst = d;
      at = i;
    }
    off += d > 0;
  }
  const bool ok = worst <= tolerance;
  std::printf("[%s] %-30s n=%zu max_code_dist=%d (at %zu: got %g ref %g) differing=%zu\n", ok ? "PASS" : "FAIL", name, got.size(),
              worst, at, L(got[at]), L(ref[at]), off);
  if (!ok) ++failures;
}

void test_activations() {
  const size_t n = 65537;
  auto x = random_bf16(n, 2.0f), dy = random_bf16(n, 0.5f);
  Dev<uint16_t> dx(x), ddy(dy), dout(n);
  std::vector<uint16_t> ref(n);
  kernels::gelu_tanh_backward_bf16(dx.ptr(), ddy.ptr(), dout.ptr(), n);
  for (size_t i = 0; i < n; ++i) {
    const float v = L(x[i]), x_sq = v * v;
    const float t = std::tanh(0.7978845608028654f * (v + 0.044715f * x_sq * v));
    const float left = 0.5f * (1.0f + t), right = 0.5f * v * (1.0f - t * t) * 0.7978845608028654f * (1.0f + 3.0f * 0.044715f * x_sq);
    ref[i] = S(L(dy[i]) * (left + right));
  }
  check_codes("gelu_tanh_backward", dout.download(), ref);

  kernels::silu_backward_bf16(dx.ptr(), ddy.ptr(), dout.ptr(), n);
  for (size_t i = 0; i < n; ++i) {
    const float v = L(x[i]), sg = 1.0f / (1.0f + std::exp(-v));
    ref[i] = S(L(dy[i]) * sg * (1.0f + v * (1.0f - sg)));
  }
  check_codes("silu_backward", dout.download(), ref);
}

// The fused GeGLU kernels must be bit-identical to the split kernels they replace.
void test_geglu() {
  const size_t n = size_t{1} << 20;
  auto gate = random_bf16(n, 2.0f), up = random_bf16(n, 1.0f), dy = random_bf16(n, 0.05f);
  Dev<uint16_t> dgate(gate), dup(up), ddy(dy), act(n), split(n), fused(n);
  kernels::gelu_tanh_bf16(dgate.ptr(), act.ptr(), n);
  kernels::mul_bf16(act.ptr(), dup.ptr(), split.ptr(), n);
  kernels::geglu_bf16(dgate.ptr(), dup.ptr(), fused.ptr(), n);
  check_codes("geglu forward == gelu -> mul", fused.download(), split.download(), 0);

  Dev<uint16_t> split_up(n), split_gate(n), fused_up(n), fused_gate(dy);
  kernels::mul_bf16(ddy.ptr(), act.ptr(), split_up.ptr(), n);
  kernels::mul_bf16(ddy.ptr(), dup.ptr(), split_gate.ptr(), n);
  kernels::gelu_tanh_backward_bf16(dgate.ptr(), split_gate.ptr(), split_gate.ptr(), n);
  kernels::geglu_backward_bf16(dgate.ptr(), dup.ptr(), fused_gate.ptr(), fused_up.ptr(), fused_gate.ptr(), n);  // in place, as the trainer
  check_codes("geglu backward d_up", fused_up.download(), split_up.download(), 0);
  check_codes("geglu backward d_gate (in place)", fused_gate.download(), split_gate.download(), 0);
}

std::vector<float> host_inv_rms(const std::vector<uint16_t>& x, int64_t rows, int64_t dim, float eps) {
  std::vector<float> inv(rows);
  for (int64_t r = 0; r < rows; ++r) {
    const float acc = chunked_sum(dim, [&](int64_t d) { return L(x[r * dim + d]) * L(x[r * dim + d]); });
    inv[r] = 1.0f / std::sqrt(acc / float(dim) + eps);
  }
  return inv;
}

void test_norms() {
  const float eps = 1e-6f;
  const int64_t rows = 700, dim = 2048;
  auto x = random_bf16(rows * dim, 3.0f), w = random_bf16(dim, 0.3f), dy = random_bf16(rows * dim, 0.01f);
  auto gw0 = random_bf16(dim, 0.1f);
  Dev<uint16_t> dx(x), dw(w), ddy(dy), dgx(rows * dim), dgw(gw0);
  Dev<float> dinv(rows);
  kernels::row_inv_rms(dx.ptr(), dinv.ptr(), eps, rows, dim);
  const auto inv = host_inv_rms(x, rows, dim, eps);
  auto inv_got = dinv.download();
  size_t inv_mismatch = 0;
  for (int64_t r = 0; r < rows; ++r) inv_mismatch += inv_got[r] != inv[r];
  std::printf("[%s] row_inv_rms exact (%zu mismatches)\n", inv_mismatch ? "FAIL" : "PASS", inv_mismatch);
  failures += inv_mismatch ? 1 : 0;

  kernels::rms_norm_backward_bf16(dx.ptr(), dinv.ptr(), dw.ptr(), ddy.ptr(), dgx.ptr(), dgw.ptr(), rows, dim);
  std::vector<uint16_t> gx_ref(rows * dim), gw_ref(dim);
  for (int64_t r = 0; r < rows; ++r) {
    const float sgx = chunked_sum(dim, [&](int64_t d) { return (L(dy[r * dim + d]) * (1.0f + L(w[d]))) * L(x[r * dim + d]); });
    const float coef = inv[r] * inv[r] * inv[r] / float(dim) * sgx;
    for (int64_t d = 0; d < dim; ++d) {
      const float g = L(dy[r * dim + d]) * (1.0f + L(w[d]));
      gx_ref[r * dim + d] = S(inv[r] * g - coef * L(x[r * dim + d]));
    }
  }
  for (int64_t d = 0; d < dim; ++d) {
    gw_ref[d] = S(L(gw0[d]) + chunked_sum(rows, [&](int64_t r) { return L(dy[r * dim + d]) * (L(x[r * dim + d]) * inv[r]); }));
  }
  check_codes("rms_norm_backward dx", dgx.download(), gx_ref, 1, 1e-10f);
  check_codes("rms_norm_backward dw (accum)", dgw.download(), gw_ref);

  const int64_t batch = 3, len = 50, edim = 1024;
  auto ax = random_bf16(batch * len * edim, 2.0f), mod = random_bf16(batch * 3 * edim, 0.4f);
  auto ady = random_bf16(batch * len * edim, 0.05f), agate = random_bf16(batch * edim, 0.2f);
  Dev<uint16_t> dax(ax), dmod(mod), dady(ady), dagate(agate), dagx(ax.size()), dgmod(mod.size());
  Dev<float> dainv(batch * len);
  kernels::row_inv_rms(dax.ptr(), dainv.ptr(), eps, batch * len, edim);
  const auto ainv = host_inv_rms(ax, batch * len, edim, eps);
  kernels::ada_rms_norm_backward_bf16(dax.ptr(), dainv.ptr(), dmod.ptr(), dady.ptr(), dagate.ptr(), dagx.ptr(), dgmod.ptr(), batch,
                                      len, edim);
  std::vector<uint16_t> agx_ref(ax.size()), gmod_ref(mod.size());
  for (int64_t r = 0; r < batch * len; ++r) {
    const int64_t b = r / len;
    const float sgx = chunked_sum(edim, [&](int64_t d) {
      return (L(ady[r * edim + d]) * (1.0f + L(mod[b * 3 * edim + d]))) * L(ax[r * edim + d]);
    });
    const float coef = ainv[r] * ainv[r] * ainv[r] / float(edim) * sgx;
    for (int64_t d = 0; d < edim; ++d) {
      const float g = L(ady[r * edim + d]) * (1.0f + L(mod[b * 3 * edim + d]));
      agx_ref[r * edim + d] = S(ainv[r] * g - coef * L(ax[r * edim + d]));
    }
  }
  for (int64_t b = 0; b < batch; ++b)
    for (int64_t d = 0; d < edim; ++d) {
      float ds = 0.0f, dh = 0.0f;
      for (int64_t l = 0; l < len; ++l) {
        const int64_t r = b * len + l;
        ds += L(ady[r * edim + d]) * (L(ax[r * edim + d]) * ainv[r]);
        dh += L(ady[r * edim + d]);
      }
      gmod_ref[b * 3 * edim + d] = S(ds);
      gmod_ref[b * 3 * edim + edim + d] = S(dh);
      gmod_ref[b * 3 * edim + 2 * edim + d] = agate[b * edim + d];
    }
  check_codes("ada_rms_norm_backward dx", dagx.download(), agx_ref, 1, 1e-10f);
  check_codes("ada_rms_norm_backward dmod", dgmod.download(), gmod_ref);

  const int64_t lrows = 768, ldim = 1152;
  auto lx = random_bf16(lrows * ldim, 3.0f, 0.3f), lw = random_bf16(ldim, 0.5f, 1.0f), ldy = random_bf16(lrows * ldim, 0.02f);
  auto lgw0 = random_bf16(ldim, 0.1f), lgb0 = random_bf16(ldim, 0.1f);
  Dev<uint16_t> dlx(lx), dlw(lw), dldy(ldy), dlgx(lx.size()), dlgw(lgw0), dlgb(lgb0);
  Dev<float> dmean(lrows), dlinv(lrows);
  kernels::row_mean_inv_std(dlx.ptr(), dmean.ptr(), dlinv.ptr(), eps, lrows, ldim);
  kernels::layer_norm_backward_bf16(dlx.ptr(), dmean.ptr(), dlinv.ptr(), dlw.ptr(), dldy.ptr(), dlgx.ptr(), dlgw.ptr(), dlgb.ptr(),
                                    lrows, ldim);
  std::vector<float> mean(lrows), linv(lrows);
  for (int64_t r = 0; r < lrows; ++r) {
    mean[r] = chunked_sum(ldim, [&](int64_t d) { return L(lx[r * ldim + d]); }) / float(ldim);
    const float var = chunked_sum(ldim, [&](int64_t d) {
      const float c = L(lx[r * ldim + d]) - mean[r];
      return c * c;
    });
    linv[r] = 1.0f / std::sqrt(var / float(ldim) + eps);
  }
  std::vector<uint16_t> lgx_ref(lx.size()), lgw_ref(ldim), lgb_ref(ldim);
  for (int64_t r = 0; r < lrows; ++r) {
    const float sum_g = chunked_sum(ldim, [&](int64_t d) { return L(ldy[r * ldim + d]) * L(lw[d]); });
    const float sum_gx = chunked_sum(ldim, [&](int64_t d) {
      return (L(ldy[r * ldim + d]) * L(lw[d])) * ((L(lx[r * ldim + d]) - mean[r]) * linv[r]);
    });
    const float mg = sum_g / float(ldim), mgx = sum_gx / float(ldim);
    for (int64_t d = 0; d < ldim; ++d) {
      const float g = L(ldy[r * ldim + d]) * L(lw[d]);
      const float xh = (L(lx[r * ldim + d]) - mean[r]) * linv[r];
      lgx_ref[r * ldim + d] = S(linv[r] * (g - mg - xh * mgx));
    }
  }
  for (int64_t d = 0; d < ldim; ++d) {
    const float dw = chunked_sum(lrows, [&](int64_t r) { return L(ldy[r * ldim + d]) * ((L(lx[r * ldim + d]) - mean[r]) * linv[r]); });
    const float db = chunked_sum(lrows, [&](int64_t r) { return L(ldy[r * ldim + d]); });
    lgw_ref[d] = S(L(lgw0[d]) + dw);
    lgb_ref[d] = S(L(lgb0[d]) + db);
  }
  check_codes("layer_norm_backward dx", dlgx.download(), lgx_ref, 1, 1e-10f);
  check_codes("layer_norm_backward dw (accum)", dlgw.download(), lgw_ref);
  check_codes("layer_norm_backward db (accum)", dlgb.download(), lgb_ref);
}

void test_attention() {
  const int64_t batch = 2, len = 29, heads = 8, hd = 256, half = hd / 2;
  auto dy = random_bf16(batch * len * heads * hd, 0.1f), cs = random_bf16(batch * len * hd, 0.7f), sn = random_bf16(batch * len * hd, 0.7f);
  Dev<uint16_t> ddy(dy), dcs(cs), dsn(sn), dgx(dy.size());
  kernels::rope_backward_bf16(ddy.ptr(), dcs.ptr(), dsn.ptr(), dgx.ptr(), batch, len, heads, hd);
  std::vector<uint16_t> ref(dy.size());
  for (int64_t b = 0; b < batch; ++b)
    for (int64_t l = 0; l < len; ++l)
      for (int64_t h = 0; h < heads; ++h)
        for (int64_t d = 0; d < hd; ++d) {
          const int64_t i = ((b * len + l) * heads + h) * hd + d, t = (b * len + l) * hd;
          const float direct = L(dy[i]) * L(cs[t + d]);
          const float rotated = d < half ? L(dy[i + half]) * L(sn[t + d + half]) : -L(dy[i - half]) * L(sn[t + d - half]);
          ref[i] = S(direct + rotated);
        }
  check_codes("rope_backward", dgx.download(), ref, 0);
  {  // a token range of every sample: those tokens' codes, the other tokens of the output left as they were
    const int64_t first = 19, count = len - first;
    const std::vector<uint16_t> before(dy.size(), 0x7e00);
    std::vector<uint16_t> part = before;
    for (int64_t b = 0; b < batch; ++b) {
      std::copy_n(ref.begin() + (b * len + first) * heads * hd, count * heads * hd, part.begin() + (b * len + first) * heads * hd);
    }
    Dev<uint16_t> dpart(before);
    kernels::rope_backward_tokens_bf16(ddy.ptr(), dcs.ptr(), dsn.ptr(), dpart.ptr(), batch, len, heads, hd, first, count);
    const auto got = dpart.download();
    check_codes("rope_backward over a token range", got, part, 0);
    Dev<uint16_t> dother(before);  // the control: the range one token earlier is another output
    kernels::rope_backward_tokens_bf16(ddy.ptr(), dcs.ptr(), dsn.ptr(), dother.ptr(), batch, len, heads, hd, first - 1, count);
    const bool moved = dother.download() != part;
    std::printf("[%s] rope_backward over a token range: the control (another range) differs\n", moved ? "PASS" : "FAIL");
    if (!moved) ++failures;
  }

  const int64_t q_len = 9, k_len = 1202;
  const float scale = 1.0f / 16.0f;
  auto logits = random_bf16(batch * q_len * heads * k_len, 40.0f), dp = random_bf16(batch * q_len * heads * k_len, 0.01f);
  std::vector<uint8_t> allowed(batch * q_len * k_len);
  std::bernoulli_distribution keep(0.6);
  for (auto& a : allowed) a = keep(rng);
  for (int64_t k = 0; k < k_len; ++k) allowed[(1 * q_len + 2) * k_len + k] = 0;  // fully masked row
  Dev<uint16_t> dl(logits), ddp(dp), dg(logits.size());
  Dev<uint8_t> da(allowed);
  kernels::masked_softmax_backward_bf16(dl.ptr(), da.ptr(), ddp.ptr(), dg.ptr(), scale, batch, q_len, heads, k_len);
  // in-place variant must agree
  Dev<uint16_t> dinplace(dp);
  kernels::masked_softmax_backward_bf16(dl.ptr(), da.ptr(), dinplace.ptr(), dinplace.ptr(), scale, batch, q_len, heads, k_len);
  std::vector<uint16_t> sref(logits.size());
  for (int64_t t = 0; t < batch * q_len * heads; ++t) {
    const int64_t b = t / (q_len * heads), q = (t % (q_len * heads)) / heads;
    const uint8_t* m = allowed.data() + (b * q_len + q) * k_len;
    float mx = -3.4028235e38f;
    int64_t count = 0;
    for (int64_t k = 0; k < k_len; ++k)
      if (m[k]) {
        mx = std::max(mx, L(S(L(logits[t * k_len + k]) * scale)));
        ++count;
      }
    const float sum = softmax_sum(k_len, [&](int64_t k) { return m[k] ? std::exp(L(S(L(logits[t * k_len + k]) * scale)) - mx) : 0.0f; });
    auto prob = [&](int64_t k) -> float {
      if (count == 0) return 1.0f / float(k_len);
      return std::exp(L(S(L(logits[t * k_len + k]) * scale)) - mx) / sum;
    };
    const float d = softmax_sum(k_len, [&](int64_t k) { return (count == 0 || m[k]) ? prob(k) * L(dp[t * k_len + k]) : 0.0f; });
    for (int64_t k = 0; k < k_len; ++k)
      sref[t * k_len + k] = (count == 0 || m[k]) ? S(L(S(prob(k) * (L(dp[t * k_len + k]) - d))) * scale) : 0;
  }
  check_codes("masked_softmax_backward", dg.download(), sref);
  check_codes("masked_softmax_backward inplace", dinplace.download(), sref);

  // From fp32 scores (z = logit * scale in fp32): the same backward from the fp32 logits and from the forward's kept
  // fp32 probabilities, against the reference with that rounding point.
  const auto rng_before = rng;  // the draws below leave the later tests' data unchanged
  {
    const int64_t n = logits.size();
    auto tail = random_bf16(n, 0.01f);
    std::vector<float> lf(n);
    for (int64_t i = 0; i < n; ++i) lf[i] = L(logits[i]) + L(tail[i]);
    Dev<float> dlf(lf), dp32f(n);
    Dev<uint16_t> dgf(n), dpf16(n), dfromf(n);
    kernels::masked_softmax_backward_f32_logits(dlf.ptr(), da.ptr(), ddp.ptr(), dgf.ptr(), scale, batch, q_len, heads, k_len, k_len);
    kernels::masked_softmax_with_probs_f32_logits(dlf.ptr(), da.ptr(), dpf16.ptr(), dp32f.ptr(), scale, batch, q_len, heads, k_len, k_len, k_len);
    kernels::masked_softmax_backward_from_probs_bf16(dp32f.ptr(), da.ptr(), ddp.ptr(), dfromf.ptr(), scale, batch, q_len, heads, k_len);
    std::vector<uint16_t> fref(n);
    for (int64_t t = 0; t < batch * q_len * heads; ++t) {
      const int64_t b = t / (q_len * heads), q = (t % (q_len * heads)) / heads;
      const uint8_t* m = allowed.data() + (b * q_len + q) * k_len;
      float mx = -3.4028235e38f;
      int64_t count = 0;
      for (int64_t k = 0; k < k_len; ++k)
        if (m[k]) {
          mx = std::max(mx, lf[t * k_len + k] * scale);
          ++count;
        }
      const float sum = softmax_sum(k_len, [&](int64_t k) { return m[k] ? std::exp(lf[t * k_len + k] * scale - mx) : 0.0f; });
      auto prob = [&](int64_t k) -> float { return count == 0 ? 1.0f / float(k_len) : std::exp(lf[t * k_len + k] * scale - mx) / sum; };
      const float d = softmax_sum(k_len, [&](int64_t k) { return (count == 0 || m[k]) ? prob(k) * L(dp[t * k_len + k]) : 0.0f; });
      for (int64_t k = 0; k < k_len; ++k)
        fref[t * k_len + k] = (count == 0 || m[k]) ? S(L(S(prob(k) * (L(dp[t * k_len + k]) - d))) * scale) : 0;
    }
    check_codes("masked_softmax_backward_f32_logits", dgf.download(), fref);
    check_codes("softmax backward from fp32-score probs", dfromf.download(), dgf.download(), 0);
  }
  rng = rng_before;

  // From the forward's fp32 probabilities: identical to the logits-based backward.
  Dev<uint16_t> dprobs16(logits.size()), dfrom(logits.size()), dfrom_inplace(dp);
  Dev<float> dp32(logits.size());
  kernels::masked_softmax_with_probs_bf16(dl.ptr(), da.ptr(), dprobs16.ptr(), dp32.ptr(), scale, batch, q_len, heads, k_len);
  kernels::masked_softmax_backward_from_probs_bf16(dp32.ptr(), da.ptr(), ddp.ptr(), dfrom.ptr(), scale, batch, q_len, heads, k_len);
  kernels::masked_softmax_backward_from_probs_bf16(dp32.ptr(), da.ptr(), dfrom_inplace.ptr(), dfrom_inplace.ptr(), scale, batch, q_len, heads,
                                                   k_len);
  const auto from_logits = dg.download();
  check_codes("softmax backward from probs", dfrom.download(), from_logits, 0);
  check_codes("softmax backward from probs inplace", dfrom_inplace.download(), from_logits, 0);

  // fp32 probabilities on their own (aligned) pitch: the same bf16 output and backward, the same fp32 values.
  const int64_t rows = batch * q_len * heads, pp = (k_len + 7) / 8 * 8 + 8;
  Dev<uint16_t> dprobs16p(logits.size()), dfromp(logits.size()), dcast(logits.size());
  Dev<float> dp32p(rows * pp);
  kernels::masked_softmax_with_probs_bf16(dl.ptr(), da.ptr(), dprobs16p.ptr(), dp32p.ptr(), scale, batch, q_len, heads, k_len, k_len, pp);
  kernels::masked_softmax_backward_from_probs_bf16(dp32p.ptr(), da.ptr(), ddp.ptr(), dfromp.ptr(), scale, batch, q_len, heads, k_len, k_len, pp);
  kernels::cast_f32_to_bf16_rows(dp32p.ptr(), pp, dcast.ptr(), k_len, rows, k_len);
  check_codes("softmax probs with own pitch", dprobs16p.download(), dprobs16.download(), 0);
  check_codes("softmax backward from pitched probs", dfromp.download(), from_logits, 0);
  check_codes("pitched probs cast to bf16", dcast.download(), dprobs16.download(), 0);
  const auto p32 = dp32.download(), p32p = dp32p.download();
  size_t p32_diff = 0;
  for (int64_t t = 0; t < rows; ++t)
    for (int64_t k = 0; k < k_len; ++k) p32_diff += std::memcmp(&p32[t * k_len + k], &p32p[t * pp + k], sizeof(float)) != 0;
  std::printf("[%s] %-30s %zu of %lld fp32 values differ\n", p32_diff == 0 ? "PASS" : "FAIL", "fp32 probs on own pitch", p32_diff,
              static_cast<long long>(rows * k_len));
  failures += p32_diff == 0 ? 0 : 1;
}

void test_residual_sums_embedding_loss() {
  const int64_t batch = 3, len = 50, dim = 1024;
  auto dout = random_bf16(batch * len * dim, 0.05f), y = random_bf16(batch * len * dim), gate = random_bf16(batch * dim, 0.5f);
  Dev<uint16_t> ddout(dout), dy(y), dgate(gate), dgy(dout.size()), dgg(batch * dim);
  kernels::gated_residual_backward_bf16(ddout.ptr(), dy.ptr(), dgate.ptr(), dgy.ptr(), dgg.ptr(), batch, len, dim);
  std::vector<uint16_t> gy_ref(dout.size()), gg_ref(batch * dim);
  for (int64_t b = 0; b < batch; ++b)
    for (int64_t d = 0; d < dim; ++d) {
      double acc = 0;
      for (int64_t l = 0; l < len; ++l) {
        const int64_t e = (b * len + l) * dim + d;
        acc += double(L(S(L(dout[e]) * L(y[e]))));  // the host sums the bf16 product tensor
        gy_ref[e] = S(L(dout[e]) * L(gate[b * dim + d]));
      }
      gg_ref[b * dim + d] = S(float(acc));
    }
  check_codes("gated_residual_backward dy", dgy.download(), gy_ref, 0);
  check_codes("gated_residual_backward dgate", dgg.download(), gg_ref);
  Dev<uint16_t> alias(dout), alias_gate(batch * dim);
  kernels::gated_residual_backward_bf16(alias.ptr(), dy.ptr(), dgate.ptr(), alias.ptr(), alias_gate.ptr(), batch, len, dim);
  check_codes("gated_residual_backward alias dy", alias.download(), gy_ref, 0);
  check_codes("gated_residual_backward alias dgate", alias_gate.download(), gg_ref);

  const int64_t rows = 3000, cols = 1152;
  auto g = random_bf16(rows * cols, 0.01f), acc0 = random_bf16(cols, 0.1f);
  Dev<uint16_t> dg(g), dacc(acc0);
  kernels::sum_rows_accumulate_bf16(dg.ptr(), dacc.ptr(), rows, cols);
  std::vector<uint16_t> acc_ref(cols);
  for (int64_t c = 0; c < cols; ++c) acc_ref[c] = S(L(acc0[c]) + chunked_sum(rows, [&](int64_t r) { return L(g[r * cols + c]); }));
  check_codes("sum_rows_accumulate", dacc.download(), acc_ref);

  const int64_t vocab = 3000, edim = 64, count = 1024;
  std::uniform_int_distribution<int64_t> pick(0, 200);  // many duplicates
  std::vector<int64_t> ids(count);
  for (auto& id : ids) id = pick(rng);
  std::map<int64_t, std::vector<int64_t>> groups;
  for (int64_t i = 0; i < count; ++i) groups[ids[i]].push_back(i);
  std::vector<int64_t> unique, offsets{0}, order;
  for (auto& [id, members] : groups) {
    unique.push_back(id);
    order.insert(order.end(), members.begin(), members.end());
    offsets.push_back(static_cast<int64_t>(order.size()));
  }
  auto eg = random_bf16(count * edim, 0.01f), table0 = random_bf16(vocab * edim, 0.001f);
  Dev<uint16_t> deg(eg), dtable(table0);
  Dev<int64_t> du(unique), doff(offsets), dord(order), dcount(std::vector<int64_t>{static_cast<int64_t>(unique.size())});
  // launched for `count` ids (as many as tokens): the ids past the device-side unique count return untouched
  kernels::embedding_backward_accumulate_bf16(deg.ptr(), du.ptr(), doff.ptr(), dord.ptr(), dtable.ptr(), dcount.ptr(), count, edim);
  std::vector<uint16_t> table_ref = table0;
  for (size_t u = 0; u < unique.size(); ++u)
    for (int64_t d = 0; d < edim; ++d) {
      double s = 0;
      for (int64_t j = offsets[u]; j < offsets[u + 1]; ++j) s += L(eg[order[j] * edim + d]);
      table_ref[unique[u] * edim + d] = S(float(L(table0[unique[u] * edim + d]) + s));
    }
  check_codes("embedding_backward_accumulate", dtable.download(), table_ref);

  const int64_t n = 2 * 50 * 32;
  auto pt = random_bf16(n), p0 = random_bf16(n), a = random_bf16(n);
  std::vector<float> noise(n);
  for (auto& v : noise) v = L(random_bf16(1)[0]);
  const float lscale = 2.0f / float(n);
  Dev<uint16_t> dpt(pt), dp0(p0), dact(a), dgt(n), dg0(n);
  Dev<float> dnoise(noise);
  const DTensor act_view{dact.ptr(), {n}, DType::BF16};
  kernels::squared_error_backward_bf16(dpt.ptr(), act_view, dnoise.ptr(), kernels::Target::kNoiseMinusActions, lscale, dgt.ptr(), n);
  kernels::squared_error_backward_bf16(dp0.ptr(), act_view, dnoise.ptr(), kernels::Target::kActions, lscale, dg0.ptr(), n);
  std::vector<uint16_t> gt_ref(n), g0_ref(n);
  for (int64_t i = 0; i < n; ++i) {
    gt_ref[i] = S(lscale * (L(pt[i]) - (noise[i] - L(a[i]))));
    g0_ref[i] = S(lscale * (L(p0[i]) - L(a[i])));
  }
  check_codes("squared_error_backward (velocity target)", dgt.download(), gt_ref, 0);
  check_codes("squared_error_backward (action target)", dg0.download(), g0_ref, 0);
}

}  // namespace

int main() {
  test_activations();
  test_geglu();
  test_norms();
  test_attention();
  test_residual_sums_embedding_loss();
  cuda_synchronize();
  std::printf("M2 backward kernels %s (%d failures)\n", failures == 0 ? "OK" : "FAILED", failures);
  return failures == 0 ? 0 : 1;
}
