// M1a: every forward kernel against a host reference computed with the same fp32/fp64 arithmetic.
// Elementwise-style kernels must land within one bf16 code of the reference; GEMM is checked by cosine.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

#include "core/blas.h"
#include "core/cuda_buffer.h"
#include "kernels/kernels.h"
#include "core/tensor.h"
#include "models/pi05/config.h"
#include "models/pi05/inputs.h"

using namespace flashrt_train;

namespace {

int failures = 0;
std::mt19937 rng(20260915);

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
  explicit Dev(const std::vector<T>& host) : Dev(host.size()) { upload(host); }
  T* ptr() const { return static_cast<T*>(buffer.data()); }
  void upload(const std::vector<T>& host) { copy_host_to_device(buffer.data(), host.data(), host.size() * sizeof(T)); }
  std::vector<T> download() const {
    std::vector<T> host(count);
    copy_device_to_host(host.data(), buffer.data(), count * sizeof(T));
    return host;
  }
};

int code_distance(uint16_t a, uint16_t b) {
  if (a == b) return 0;
  if ((a >> 15) != (b >> 15)) return (a & 0x7fff) == 0 && (b & 0x7fff) == 0 ? 0 : 1 << 15;
  return std::abs(static_cast<int>(a & 0x7fff) - static_cast<int>(b & 0x7fff));
}

// abs_tolerance > 0 additionally accepts entries whose absolute error is below it (fp32 accumulation noise near zero,
// where one bf16 code is far smaller than the summation error of a GEMM).
void check_codes(const char* name, const std::vector<uint16_t>& got, const std::vector<uint16_t>& ref, int tolerance = 1,
                 float abs_tolerance = 0.0f) {
  int worst = 0;
  size_t worst_at = 0, off = 0;
  for (size_t i = 0; i < got.size(); ++i) {
    int d = code_distance(got[i], ref[i]);
    if (d > tolerance && abs_tolerance > 0.0f && std::fabs(bf16_to_f32(got[i]) - bf16_to_f32(ref[i])) <= abs_tolerance) d = 0;
    if (d > worst) {
      worst = d;
      worst_at = i;
    }
    off += d > 0 ? 1 : 0;
  }
  const bool ok = worst <= tolerance;
  std::printf("[%s] %-28s n=%zu max_code_dist=%d (at %zu: got %g ref %g) differing=%zu\n", ok ? "PASS" : "FAIL", name,
              got.size(), worst, worst_at, bf16_to_f32(got[worst_at]), bf16_to_f32(ref[worst_at]), off);
  if (!ok) ++failures;
}

void check_cosine(const char* name, const std::vector<double>& got, const std::vector<double>& ref, double min_cos,
                  double max_rel) {
  double dot = 0, gn = 0, rn = 0, worst = 0;
  for (size_t i = 0; i < got.size(); ++i) {
    dot += got[i] * ref[i];
    gn += got[i] * got[i];
    rn += ref[i] * ref[i];
    worst = std::max(worst, std::fabs(got[i] - ref[i]) / std::max(1e-2, std::fabs(ref[i])));
  }
  const double cosine = dot / std::sqrt(gn * rn);
  const bool ok = cosine >= min_cos && worst <= max_rel;
  std::printf("[%s] %-28s n=%zu cosine=%.9f max_rel=%.3e\n", ok ? "PASS" : "FAIL", name, got.size(), cosine, worst);
  if (!ok) ++failures;
}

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

std::vector<double> to_double(const std::vector<uint16_t>& v) {
  std::vector<double> out(v.size());
  for (size_t i = 0; i < v.size(); ++i) out[i] = L(v[i]);
  return out;
}

void test_elementwise() {
  const size_t n = 100003;
  auto a = random_bf16(n, 2.0f), b = random_bf16(n, 2.0f);
  Dev<uint16_t> da(a), db(b), dout(n);
  std::vector<uint16_t> ref(n);

  kernels::add_bf16(da.ptr(), db.ptr(), dout.ptr(), n);
  for (size_t i = 0; i < n; ++i) ref[i] = S(L(a[i]) + L(b[i]));
  check_codes("add_bf16", dout.download(), ref, 0);

  kernels::mul_bf16(da.ptr(), db.ptr(), dout.ptr(), n);
  for (size_t i = 0; i < n; ++i) ref[i] = S(L(a[i]) * L(b[i]));
  check_codes("mul_bf16", dout.download(), ref, 0);

  const float scale = std::sqrt(2048.0f);
  kernels::scale_bf16(da.ptr(), dout.ptr(), scale, n);
  for (size_t i = 0; i < n; ++i) ref[i] = S(L(a[i]) * scale);
  check_codes("scale_bf16", dout.download(), ref, 0);

  kernels::gelu_tanh_bf16(da.ptr(), dout.ptr(), n);
  for (size_t i = 0; i < n; ++i) {
    const float x = L(a[i]);
    ref[i] = S(0.5f * x * (1.0f + std::tanh(0.7978845608028654f * (x + 0.044715f * (x * x * x)))));
  }
  check_codes("gelu_tanh_bf16", dout.download(), ref);

  kernels::silu_bf16(da.ptr(), dout.ptr(), n);
  for (size_t i = 0; i < n; ++i) ref[i] = S(L(a[i]) / (1.0f + std::exp(-L(a[i]))));
  check_codes("silu_bf16", dout.download(), ref);

  std::vector<float> f(n);
  std::vector<uint16_t> back(n);
  for (size_t i = 0; i < n; ++i) f[i] = L(a[i]);
  Dev<float> df(n);
  kernels::cast_bf16_to_f32(da.ptr(), df.ptr(), n);
  kernels::cast_f32_to_bf16(df.ptr(), dout.ptr(), n);
  check_codes("cast bf16<->f32 roundtrip", dout.download(), a, 0);
}

void test_broadcast_and_residual() {
  const int64_t rows = 3, len = 256, dim = 1152;
  auto x = random_bf16(rows * len * dim), table = random_bf16(len * dim, 0.1f);
  Dev<uint16_t> dx(x), dt(table), dout(x.size());
  kernels::add_broadcast_rows_bf16(dx.ptr(), dt.ptr(), dout.ptr(), rows, len, dim);
  std::vector<uint16_t> ref(x.size());
  for (size_t i = 0; i < x.size(); ++i) ref[i] = S(L(x[i]) + L(table[i % (len * dim)]));
  check_codes("add_broadcast_rows_bf16", dout.download(), ref, 0);

  const int64_t batch = 2, slen = 50, sdim = 1024;
  auto hx = random_bf16(batch * slen * sdim), hy = random_bf16(batch * slen * sdim), gate = random_bf16(batch * sdim, 0.5f);
  Dev<uint16_t> dhx(hx), dhy(hy), dg(gate), dr(hx.size());
  kernels::gated_residual_bf16(dhx.ptr(), dhy.ptr(), dg.ptr(), dr.ptr(), batch, slen, sdim);
  std::vector<uint16_t> rref(hx.size());
  for (size_t i = 0; i < hx.size(); ++i) {
    const size_t b = i / (slen * sdim), d = i % sdim;
    rref[i] = S(L(hx[i]) + L(S(L(hy[i]) * L(gate[b * sdim + d]))));  // y * gate rounds to bf16 before the add
  }
  check_codes("gated_residual_bf16", dr.download(), rref, 0);
}

void test_norms() {
  const int64_t rows = 1152 * 2, dim = 2048;
  const float eps = 1e-6f;
  auto x = random_bf16(rows * dim, 3.0f), w = random_bf16(dim, 0.3f);
  Dev<uint16_t> dx(x), dw(w), dout(x.size());
  kernels::rms_norm_bf16(dx.ptr(), dw.ptr(), dout.ptr(), eps, rows, dim);
  std::vector<uint16_t> ref(x.size());
  for (int64_t r = 0; r < rows; ++r) {
    const float acc = chunked_sum(dim, [&](int64_t d) { return L(x[r * dim + d]) * L(x[r * dim + d]); });
    const float inv = 1.0f / std::sqrt(acc / float(dim) + eps);
    for (int64_t d = 0; d < dim; ++d) ref[r * dim + d] = S(L(x[r * dim + d]) * inv * (1.0f + L(w[d])));
  }
  check_codes("rms_norm_bf16", dout.download(), ref);

  const int64_t batch = 3, len = 50, edim = 1024;
  auto ex = random_bf16(batch * len * edim, 2.0f), mod = random_bf16(batch * 3 * edim, 0.5f);
  Dev<uint16_t> dex(ex), dmod(mod), deout(ex.size()), dgate(batch * edim);
  kernels::ada_rms_norm_bf16(dex.ptr(), dmod.ptr(), deout.ptr(), dgate.ptr(), eps, batch, len, edim);
  std::vector<uint16_t> eref(ex.size()), gref(batch * edim);
  for (int64_t r = 0; r < batch * len; ++r) {
    const int64_t b = r / len;
    const float acc = chunked_sum(edim, [&](int64_t d) { return L(ex[r * edim + d]) * L(ex[r * edim + d]); });
    const float inv = 1.0f / std::sqrt(acc / float(edim) + eps);
    for (int64_t d = 0; d < edim; ++d) {
      eref[r * edim + d] = S(L(ex[r * edim + d]) * inv * (1.0f + L(mod[b * 3 * edim + d])) + L(mod[b * 3 * edim + edim + d]));
    }
  }
  for (int64_t b = 0; b < batch; ++b)
    for (int64_t d = 0; d < edim; ++d) gref[b * edim + d] = mod[b * 3 * edim + 2 * edim + d];
  check_codes("ada_rms_norm_bf16", deout.download(), eref);
  check_codes("ada_rms_norm gate", dgate.download(), gref, 0);

  const int64_t lrows = 768, ldim = 1152;
  auto lx = random_bf16(lrows * ldim, 4.0f, 0.5f), lw = random_bf16(ldim, 0.5f, 1.0f), lb = random_bf16(ldim, 0.1f);
  Dev<uint16_t> dlx(lx), dlw(lw), dlb(lb), dlout(lx.size());
  kernels::layer_norm_bf16(dlx.ptr(), dlw.ptr(), dlb.ptr(), dlout.ptr(), eps, lrows, ldim);
  std::vector<uint16_t> lref(lx.size());
  for (int64_t r = 0; r < lrows; ++r) {
    const float mean = chunked_sum(ldim, [&](int64_t d) { return L(lx[r * ldim + d]); }) / float(ldim);
    const float var = chunked_sum(ldim, [&](int64_t d) {
      const float c = L(lx[r * ldim + d]) - mean;
      return c * c;
    });
    const float inv = 1.0f / std::sqrt(var / float(ldim) + eps);
    for (int64_t d = 0; d < ldim; ++d) lref[r * ldim + d] = S((L(lx[r * ldim + d]) - mean) * inv * L(lw[d]) + L(lb[d]));
  }
  check_codes("layer_norm_bf16", dlout.download(), lref);
}

void test_attention_helpers() {
  const int64_t batch = 2, len = 37, heads = 8, hd = 256;
  auto x = random_bf16(batch * len * heads * hd), cs = random_bf16(batch * len * hd, 0.7f), sn = random_bf16(batch * len * hd, 0.7f);
  Dev<uint16_t> dx(x), dc(cs), ds(sn), dout(x.size());
  kernels::rope_bf16(dx.ptr(), dc.ptr(), ds.ptr(), dout.ptr(), batch, len, heads, hd);
  std::vector<uint16_t> ref(x.size());
  for (int64_t b = 0; b < batch; ++b)
    for (int64_t l = 0; l < len; ++l)
      for (int64_t h = 0; h < heads; ++h)
        for (int64_t d = 0; d < hd; ++d) {
          const int64_t i = ((b * len + l) * heads + h) * hd + d;
          const float rot = d < hd / 2 ? -L(x[i + hd / 2]) : L(x[i - hd / 2]);
          const int64_t t = (b * len + l) * hd + d;
          ref[i] = S(L(x[i]) * L(cs[t]) + rot * L(sn[t]));
        }
  check_codes("rope_bf16", dout.download(), ref, 0);

  Dev<uint16_t> dp(x.size()), dback(x.size());
  kernels::permute_blhd_to_bhld_bf16(dx.ptr(), dp.ptr(), batch, len, heads, hd);
  kernels::permute_bhld_to_blhd_bf16(dp.ptr(), dback.ptr(), batch, len, heads, hd);
  check_codes("permute roundtrip", dback.download(), x, 0);
  auto permuted = dp.download();
  std::vector<uint16_t> pref(x.size());
  for (int64_t b = 0; b < batch; ++b)
    for (int64_t h = 0; h < heads; ++h)
      for (int64_t l = 0; l < len; ++l)
        for (int64_t d = 0; d < hd; ++d)
          pref[((b * heads + h) * len + l) * hd + d] = x[((b * len + l) * heads + h) * hd + d];
  check_codes("permute blhd->bhld", permuted, pref, 0);

  const int64_t q_len = 11, k_len = 1202;
  auto logits = random_bf16(batch * q_len * heads * k_len, 40.0f);
  std::vector<uint8_t> allowed(batch * q_len * k_len);
  std::bernoulli_distribution keep(0.6);
  for (auto& a : allowed) a = keep(rng) ? 1 : 0;
  for (int64_t k = 0; k < k_len; ++k) allowed[(1 * q_len + 3) * k_len + k] = 0;  // fully masked row
  Dev<uint16_t> dl(logits), dsm(logits.size());
  Dev<uint8_t> da(allowed);
  const float scale = 1.0f / 16.0f;
  kernels::masked_softmax_bf16(dl.ptr(), da.ptr(), dsm.ptr(), scale, batch, q_len, heads, k_len);
  std::vector<uint16_t> sref(logits.size());
  for (int64_t t = 0; t < batch * q_len * heads; ++t) {
    const int64_t b = t / (q_len * heads), q = (t % (q_len * heads)) / heads;
    const uint8_t* m = allowed.data() + (b * q_len + q) * k_len;
    float max_z = -INFINITY;
    int64_t count = 0;
    for (int64_t k = 0; k < k_len; ++k)
      if (m[k]) {
        max_z = std::max(max_z, L(S(L(logits[t * k_len + k]) * scale)));
        ++count;
      }
    if (!count) {
      for (int64_t k = 0; k < k_len; ++k) sref[t * k_len + k] = S(1.0f / k_len);
      continue;
    }
    const float sum = softmax_sum(k_len, [&](int64_t k) { return m[k] ? std::exp(L(S(L(logits[t * k_len + k]) * scale)) - max_z) : 0.0f; });
    for (int64_t k = 0; k < k_len; ++k) {
      if (!m[k]) {
        sref[t * k_len + k] = 0;
        continue;
      }
      const float z = L(S(L(logits[t * k_len + k]) * scale));
      sref[t * k_len + k] = S(std::exp(z - max_z) / sum);
    }
  }
  check_codes("masked_softmax_bf16", dsm.download(), sref);

  // The variant that also returns the fp32 probabilities gives the same codes, and those probabilities round to them.
  Dev<uint16_t> dsm_probs(logits.size());
  Dev<float> dp32(logits.size());
  kernels::masked_softmax_with_probs_bf16(dl.ptr(), da.ptr(), dsm_probs.ptr(), dp32.ptr(), scale, batch, q_len, heads, k_len);
  const auto with_probs = dsm_probs.download();
  check_codes("masked_softmax_with_probs codes", with_probs, dsm.download(), 0);
  const auto p32 = dp32.download();
  std::vector<uint16_t> rounded(p32.size());
  for (size_t i = 0; i < p32.size(); ++i) rounded[i] = S(p32[i]);
  check_codes("masked_softmax fp32 probs round", rounded, with_probs, 0);

  // fp32 scores (Step's fp32 attention logits): z = logit * scale in fp32, the rest as above. Rows of 1202 keys (the
  // warp kernels) and of 2300 (the long-row kernels); the logits are not bf16-representable.
  const auto rng_before = rng;  // the draws below leave the later tests' data unchanged
  for (int64_t kl : {int64_t{1202}, int64_t{2300}}) {
    const int64_t n = batch * q_len * heads * kl;
    auto base = random_bf16(n, 40.0f), tail = random_bf16(n, 0.01f);
    std::vector<float> lf(n);
    for (int64_t i = 0; i < n; ++i) lf[i] = L(base[i]) + L(tail[i]);
    std::vector<uint8_t> al(batch * q_len * kl);
    for (auto& a : al) a = keep(rng) ? 1 : 0;
    for (int64_t k = 0; k < kl; ++k) al[(1 * q_len + 3) * kl + k] = 0;
    Dev<float> dlf(lf), dp32f(n);
    Dev<uint8_t> daf(al);
    Dev<uint16_t> dsmf(n), dsmf_probs(n);
    kernels::masked_softmax_f32_logits(dlf.ptr(), daf.ptr(), dsmf.ptr(), scale, batch, q_len, heads, kl, kl);
    kernels::masked_softmax_with_probs_f32_logits(dlf.ptr(), daf.ptr(), dsmf_probs.ptr(), dp32f.ptr(), scale, batch, q_len, heads, kl, kl, kl);
    std::vector<uint16_t> fref(n);
    for (int64_t t = 0; t < batch * q_len * heads; ++t) {
      const int64_t b = t / (q_len * heads), q = (t % (q_len * heads)) / heads;
      const uint8_t* m = al.data() + (b * q_len + q) * kl;
      float max_z = -INFINITY;
      int64_t count = 0;
      for (int64_t k = 0; k < kl; ++k)
        if (m[k]) {
          max_z = std::max(max_z, lf[t * kl + k] * scale);
          ++count;
        }
      if (!count) {
        for (int64_t k = 0; k < kl; ++k) fref[t * kl + k] = S(1.0f / kl);
        continue;
      }
      const float sum = softmax_sum(kl, [&](int64_t k) { return m[k] ? std::exp(lf[t * kl + k] * scale - max_z) : 0.0f; });
      for (int64_t k = 0; k < kl; ++k) fref[t * kl + k] = m[k] ? S(std::exp(lf[t * kl + k] * scale - max_z) / sum) : 0;
    }
    const std::string name = "masked_softmax_f32_logits k=" + std::to_string(kl);
    check_codes(name.c_str(), dsmf.download(), fref);
    const auto fprobs = dsmf_probs.download();
    check_codes((name + " with probs codes").c_str(), fprobs, dsmf.download(), 0);
    const auto f32 = dp32f.download();
    std::vector<uint16_t> fr(f32.size());
    for (size_t i = 0; i < f32.size(); ++i) fr[i] = S(f32[i]);
    check_codes((name + " fp32 probs round").c_str(), fr, fprobs, 0);
  }
  rng = rng_before;
}

void test_inputs_and_loss() {
  const int64_t vocab = 5000, dim = 2048, count = 3 * 384;
  auto table = random_bf16(vocab * dim);
  std::vector<int64_t> ids(count);
  std::uniform_int_distribution<int64_t> pick(0, vocab - 1);
  for (auto& id : ids) id = pick(rng);
  Dev<uint16_t> dt(table), dout(count * dim);
  Dev<int64_t> di(ids);
  kernels::embedding_gather_bf16(dt.ptr(), di.ptr(), dout.ptr(), count, dim);
  std::vector<uint16_t> ref(count * dim);
  for (int64_t i = 0; i < count; ++i)
    for (int64_t d = 0; d < dim; ++d) ref[i * dim + d] = table[ids[i] * dim + d];
  check_codes("embedding_gather_bf16", dout.download(), ref, 0);

  const int64_t batch = 2, ch = 3, size = 224, patch = 14, grid = size / patch;
  auto images = random_bf16(batch * ch * size * size);
  Dev<uint16_t> dimg(images), dcol(batch * grid * grid * ch * patch * patch);
  kernels::im2col_patches_bf16(dimg.ptr(), dcol.ptr(), batch, ch, size, patch);
  std::vector<uint16_t> cref(dcol.count);
  size_t o = 0;
  for (int64_t b = 0; b < batch; ++b)
    for (int64_t py = 0; py < grid; ++py)
      for (int64_t px = 0; px < grid; ++px)
        for (int64_t c = 0; c < ch; ++c)
          for (int64_t ky = 0; ky < patch; ++ky)
            for (int64_t kx = 0; kx < patch; ++kx)
              cref[o++] = images[((b * ch + c) * size + py * patch + ky) * size + px * patch + kx];
  check_codes("im2col_patches_bf16", dcol.download(), cref, 0);

  const int64_t n = 2 * 50 * 48;
  auto actions = random_bf16(n);
  std::vector<float> noise(n);
  std::normal_distribution<float> normal(0.0f, 1.0f);
  for (auto& v : noise) v = normal(rng);
  Dev<uint16_t> dact(actions), dxt(n);
  Dev<float> dnoise(noise);
  // per-sample blend x = (1 - t) * actions + t * noise (flow matching), two samples with different times
  const int64_t per_sample = n / 2;
  std::vector<float> times = {0.25f, 0.9f};
  Dev<float> dtime(times);
  kernels::blend_actions_noise_bf16(dact.ptr(), dnoise.ptr(), dtime.ptr(), 1.0f, -1.0f, 0.0f, 1.0f, dxt.ptr(), per_sample, n);
  std::vector<uint16_t> xref(n);
  for (int64_t i = 0; i < n; ++i) {
    const float t = times[i / per_sample];
    xref[i] = S((1.0f - t) * L(actions[i]) + t * noise[i]);
  }
  check_codes("blend_actions_noise_bf16", dxt.download(), xref, 0);

  auto pt = random_bf16(n), p0 = random_bf16(n);
  Dev<uint16_t> dpt(pt), dp0(p0);
  Dev<float> dloss(n);
  const DTensor act_view{dact.ptr(), {n}, DType::BF16};
  kernels::squared_error_f32(dpt.ptr(), act_view, dnoise.ptr(), kernels::Target::kNoiseMinusActions, false, dloss.ptr(), n);
  kernels::squared_error_f32(dp0.ptr(), act_view, dnoise.ptr(), kernels::Target::kActions, true, dloss.ptr(), n);
  auto got = dloss.download();
  std::vector<double> gd(n), rd(n);
  for (int64_t i = 0; i < n; ++i) {
    const float a = L(actions[i]), d1 = L(pt[i]) - (noise[i] - a), d0 = L(p0[i]) - a;
    rd[i] = d1 * d1 + d0 * d0;
    gd[i] = got[i];
  }
  check_cosine("squared_error_f32 (two targets, accumulated)", gd, rd, 0.99999999, 1e-6);
}

// GEMM outputs are bf16: the reference is the exact product rounded to bf16 (cuBLAS accumulates in fp32, so a value
// sitting on a rounding boundary may take the neighbouring code).
void test_matmul() {
  Blas blas;
  const int64_t batch = 3, m = 50 * 8, k = 256, n = 1202;
  auto a = random_bf16(batch * m * k, 0.5f), bmat = random_bf16(batch * n * k, 0.5f);  // A [m,k], B stored [n,k] (use B^T)
  Dev<uint16_t> da(a), db(bmat), dc(batch * m * n);
  blas.matmul_bf16(false, da.ptr(), m, k, true, db.ptr(), n, k, dc.ptr(), batch);
  std::vector<uint16_t> cref(batch * m * n);
  for (int64_t b = 0; b < batch; ++b)
    for (int64_t i = 0; i < m; ++i)
      for (int64_t j = 0; j < n; ++j) {
        double s = 0;
        for (int64_t t = 0; t < k; ++t) s += double(L(a[(b * m + i) * k + t])) * L(bmat[(b * n + j) * k + t]);
        cref[(b * m + i) * n + j] = S(float(s));
      }
  check_codes("matmul A*B^T batched", dc.download(), cref, 1, 1e-5f);

  const int64_t rows = 7, in = 1024, out = 4096;
  auto x = random_bf16(rows * in), w = random_bf16(out * in, 0.05f);
  Dev<uint16_t> dx(x), dw(w), dy(rows * out), dg(out * in);
  blas.linear_bf16(dx.ptr(), dw.ptr(), nullptr, dy.ptr(), rows, in, out);
  auto y = dy.download();
  std::vector<uint16_t> yref(rows * out);
  for (int64_t r = 0; r < rows; ++r)
    for (int64_t o2 = 0; o2 < out; ++o2) {
      double s = 0;
      for (int64_t i = 0; i < in; ++i) s += double(L(x[r * in + i])) * L(w[o2 * in + i]);
      yref[r * out + o2] = S(float(s));
    }
  check_codes("linear_bf16 no bias", y, yref);

  // wgrad form: dW[out, in] = dY^T * X
  blas.matmul_bf16(true, dy.ptr(), rows, out, false, dx.ptr(), rows, in, dg.ptr(), 1);
  std::vector<uint16_t> wref(out * in);
  for (int64_t o2 = 0; o2 < out; ++o2)
    for (int64_t i = 0; i < in; ++i) {
      double s = 0;
      for (int64_t r = 0; r < rows; ++r) s += double(L(y[r * out + o2])) * L(x[r * in + i]);
      wref[o2 * in + i] = S(float(s));
    }
  check_codes("matmul dY^T * X (wgrad)", dg.download(), wref);
}


// Image history: the frame <-> time-major permutes, the causal mask, the temporal embedding (the host's fp32 formula)
// and its per-frame add.
void test_image_history() {
  const int64_t S = 2, F = 6, T = 5, H = 3, HD = 16, D = H * HD;
  auto x = random_bf16(S * F * T * D);
  Dev<uint16_t> dx(x), dt(x.size()), dback(x.size());
  kernels::frames_to_time_major_bf16(dx.ptr(), dt.ptr(), S, F, T, H, HD);
  kernels::time_major_to_frames_bf16(dt.ptr(), dback.ptr(), S, F, T, H, HD);
  check_codes("frames/time-major roundtrip", dback.download(), x, 0);
  std::vector<uint16_t> tref(x.size());
  for (int64_t s = 0; s < S; ++s)
    for (int64_t f = 0; f < F; ++f)
      for (int64_t t = 0; t < T; ++t)
        for (int64_t h = 0; h < H; ++h)
          for (int64_t d = 0; d < HD; ++d)
            tref[(((s * T + t) * H + h) * F + f) * HD + d] = x[(((s * F + f) * T + t) * H + h) * HD + d];
  check_codes("frames->time-major", dt.download(), tref, 0);

  Dev<uint8_t> dm(S * T * H * F * F);
  kernels::causal_mask(dm.ptr(), S * T * H, F);
  auto mask = dm.download();
  bool mask_ok = true;
  for (int64_t b = 0; b < S * T * H; ++b)
    for (int64_t q = 0; q < F; ++q)
      for (int64_t k = 0; k < F; ++k) mask_ok = mask_ok && mask[(b * F + q) * F + k] == (k <= q ? 1 : 0);
  std::printf("%-40s %s\n", "causal_mask", mask_ok ? "ok" : "MISMATCH");
  if (!mask_ok) ++failures;

  const int64_t PD = 64;
  Dev<uint16_t> dpe(F * PD);
  kernels::temporal_posemb_bf16(dpe.ptr(), F, PD);
  std::vector<uint16_t> pref(F * PD);
  for (int64_t f = 0; f < F; ++f)
    for (int64_t d = 0; d < PD; ++d) {
      const int64_t half = PD / 2, j = d < half ? d : d - half;
      const float omega = 1.0f / std::pow(10000.0f, static_cast<float>(j) / static_cast<float>(half));
      const float angle = static_cast<float>(f - (F - 1)) * omega;
      pref[f * PD + d] = f32_to_bf16(d < half ? std::sin(angle) : std::cos(angle) - 1.0f);
    }
  check_codes("temporal_posemb", dpe.download(), pref, 1);
  auto pe = dpe.download();
  bool current_zero = true;
  for (int64_t d = 0; d < PD; ++d) current_zero = current_zero && (pe[(F - 1) * PD + d] & 0x7fff) == 0;
  std::printf("%-40s %s\n", "temporal_posemb e(0) = 0", current_zero ? "ok" : "MISMATCH");
  if (!current_zero) ++failures;

  auto y = random_bf16(S * F * T * PD);
  Dev<uint16_t> dy(y);
  kernels::add_frame_table_bf16(dy.ptr(), dpe.ptr(), S, F, T, PD);
  std::vector<uint16_t> aref(y.size());
  for (int64_t s = 0; s < S; ++s)
    for (int64_t f = 0; f < F; ++f)
      for (int64_t t = 0; t < T; ++t)
        for (int64_t d = 0; d < PD; ++d) {
          const size_t i = ((s * F + f) * T + t) * PD + d;
          aref[i] = f32_to_bf16(bf16_to_f32(y[i]) + bf16_to_f32(pe[f * PD + d]));
        }
  check_codes("add_frame_table", dy.download(), aref, 0);
}

// The fused causal attention over frames against a CPU model of the replaced path's rounding points (fp32 dots in
// sequential order here, a warp butterfly there: one code of tolerance).
void test_temporal_attention() {
  const int64_t S = 2, F = 6, T = 5, H = 3, HD = 72, D = H * HD, R = S * F * T;
  const float scale = 1.0f / std::sqrt(static_cast<float>(HD));
  auto q = random_bf16(R * D), k = random_bf16(R * D), v = random_bf16(R * D), dout = random_bf16(R * D);
  Dev<uint16_t> dq(q), dk(k), dv(v), ddout(dout), dres(R * D), gq(R * D), gk(R * D), gv(R * D);
  kernels::temporal_attention_forward_bf16(dq.ptr(), dk.ptr(), dv.ptr(), dres.ptr(), scale, S, F, T, H, HD);
  kernels::temporal_attention_backward_bf16(dq.ptr(), dk.ptr(), dv.ptr(), ddout.ptr(), gq.ptr(), gk.ptr(), gv.ptr(), scale, S, F, T, H, HD);
  const auto rb = [](float x) { return bf16_to_f32(f32_to_bf16(x)); };
  const auto row = [&](int64_t s, int64_t f, int64_t t, int64_t h) { return ((s * F + f) * T + t) * D + h * HD; };
  std::vector<uint16_t> out_ref(R * D), dq_ref(R * D), dk_ref(R * D), dv_ref(R * D);
  for (int64_t s = 0; s < S; ++s)
    for (int64_t t = 0; t < T; ++t)
      for (int64_t h = 0; h < H; ++h) {
        std::vector<float> dk_acc(F * HD, 0.0f), dv_acc(F * HD, 0.0f);
        for (int64_t i = 0; i < F; ++i) {
          const uint16_t* qi = &q[row(s, i, t, h)];
          const uint16_t* di = &dout[row(s, i, t, h)];
          std::vector<float> z(i + 1), p(i + 1), dp(i + 1);
          float m = -3.0e38f;
          for (int64_t j = 0; j <= i; ++j) {
            float dot = 0.0f;
            for (int64_t d = 0; d < HD; ++d) dot = std::fma(bf16_to_f32(qi[d]), bf16_to_f32(k[row(s, j, t, h) + d]), dot);
            z[j] = rb(rb(dot) * scale);
            m = std::max(m, z[j]);
          }
          float l = 0.0f;
          for (int64_t j = 0; j <= i; ++j) {
            z[j] = std::exp(z[j] - m);
            l += z[j];
          }
          float sum_pdp = 0.0f;
          for (int64_t j = 0; j <= i; ++j) {
            p[j] = z[j] / l;
            float dot = 0.0f;
            for (int64_t d = 0; d < HD; ++d) dot = std::fma(bf16_to_f32(di[d]), bf16_to_f32(v[row(s, j, t, h) + d]), dot);
            dp[j] = rb(dot);
            sum_pdp = std::fma(p[j], dp[j], sum_pdp);
          }
          for (int64_t d = 0; d < HD; ++d) {
            float o = 0.0f, gq_d = 0.0f;
            for (int64_t j = 0; j <= i; ++j) {
              const float pb = rb(p[j]), g = rb(rb(p[j] * (dp[j] - sum_pdp)) * scale);
              o = std::fma(pb, bf16_to_f32(v[row(s, j, t, h) + d]), o);
              gq_d = std::fma(g, bf16_to_f32(k[row(s, j, t, h) + d]), gq_d);
              dk_acc[j * HD + d] = std::fma(g, bf16_to_f32(qi[d]), dk_acc[j * HD + d]);
              dv_acc[j * HD + d] = std::fma(pb, bf16_to_f32(di[d]), dv_acc[j * HD + d]);
            }
            out_ref[row(s, i, t, h) + d] = f32_to_bf16(o);
            dq_ref[row(s, i, t, h) + d] = f32_to_bf16(gq_d);
          }
        }
        for (int64_t j = 0; j < F; ++j)
          for (int64_t d = 0; d < HD; ++d) {
            dk_ref[row(s, j, t, h) + d] = f32_to_bf16(dk_acc[j * HD + d]);
            dv_ref[row(s, j, t, h) + d] = f32_to_bf16(dv_acc[j * HD + d]);
          }
      }
  check_codes("temporal_attention fwd", dres.download(), out_ref, 1, 1e-3f);
  check_codes("temporal_attention d_q", gq.download(), dq_ref, 1, 1e-3f);
  check_codes("temporal_attention d_k", gk.download(), dk_ref, 1, 1e-3f);
  check_codes("temporal_attention d_v", gv.download(), dv_ref, 1, 1e-3f);
}

// The fused SigLIP attention (256 tokens, heads of 72, token-major rows) against a CPU model of the replaced path's
// rounding points; fp32 accumulation orders differ (tensor cores, row sums), so two codes and a small absolute slack.
// Forward and backward against a host evaluation of the same rounding points: the eager path's (bf16 scores) or, with
// f32 scores, the fused SDPA kernels' (fp32 scores and dp, the score gradient rounded once). ref_f32 selects the
// reference's rounding points independently, for the negative control.
struct VisionAttentionResult {
  std::vector<uint16_t> out, dq, dk, dv, out_ref, dq_ref, dk_ref, dv_ref;
};

VisionAttentionResult run_vision_attention(bool f32, bool ref_f32) {
  const int64_t B = 2, H = 2, T = 256, HD = 72, D = H * HD, R = B * T;
  const float scale = 1.0f / std::sqrt(static_cast<float>(HD));
  auto q = random_bf16(R * D), k = random_bf16(R * D), v = random_bf16(R * D), dout = random_bf16(R * D);
  Dev<uint16_t> dq(q), dk(k), dv(v), ddout(dout), dres(R * D), gq(R * D), gk(R * D), gv(R * D);
  Dev<float> dm(B * H * T), dl(B * H * T), ddot(B * H * T);
  kernels::vision_attention_forward_bf16(dq.ptr(), dk.ptr(), dv.ptr(), dres.ptr(), dm.ptr(), dl.ptr(), scale, B, T, H, HD, D, f32);
  kernels::vision_attention_backward_bf16(dq.ptr(), dk.ptr(), dv.ptr(), ddout.ptr(), dm.ptr(), dl.ptr(), ddot.ptr(), gq.ptr(), gk.ptr(), gv.ptr(), scale, B,
                                          T, H, HD, D, f32, dres.ptr());
  const std::vector<uint16_t> kernel_out = dres.download();  // the backward's D is formed from the forward's actual output
  const auto rb = [](float x) { return bf16_to_f32(f32_to_bf16(x)); };
  const auto row = [&](int64_t b, int64_t t, int64_t h) { return (b * T + t) * D + h * HD; };
  std::vector<uint16_t> out_ref(R * D), dq_ref(R * D), dk_ref(R * D), dv_ref(R * D);
  std::vector<float> dk_acc(T * HD), dv_acc(T * HD), z(T), p(T), dp(T);
  for (int64_t b = 0; b < B; ++b)
    for (int64_t h = 0; h < H; ++h) {
      std::fill(dk_acc.begin(), dk_acc.end(), 0.0f);
      std::fill(dv_acc.begin(), dv_acc.end(), 0.0f);
      for (int64_t i = 0; i < T; ++i) {
        const uint16_t* qi = &q[row(b, i, h)];
        const uint16_t* di = &dout[row(b, i, h)];
        float m = -3.0e38f;
        for (int64_t j = 0; j < T; ++j) {
          float dot = 0.0f;
          const uint16_t* kj = &k[row(b, j, h)];
          for (int64_t d = 0; d < HD; ++d) dot = std::fma(bf16_to_f32(qi[d]), bf16_to_f32(kj[d]), dot);
          z[j] = ref_f32 ? dot * scale : rb(rb(dot) * scale);
          m = std::max(m, z[j]);
        }
        float l = 0.0f;
        for (int64_t j = 0; j < T; ++j) {
          z[j] = std::exp(z[j] - m);
          l += z[j];
        }
        float sum_pdp = 0.0f;
        for (int64_t j = 0; j < T; ++j) {
          p[j] = z[j] / l;
          float dot = 0.0f;
          const uint16_t* vj = &v[row(b, j, h)];
          for (int64_t d = 0; d < HD; ++d) dot = std::fma(bf16_to_f32(di[d]), bf16_to_f32(vj[d]), dot);
          dp[j] = ref_f32 ? dot : rb(dot);
          sum_pdp = std::fma(p[j], dp[j], sum_pdp);
        }
        if (ref_f32) {  // D = sum_d dO_d O_d from the forward's bf16 output, as the fused SDPA kernels' backward forms it
          sum_pdp = 0.0f;
          for (int64_t d = 0; d < HD; ++d) sum_pdp = std::fma(bf16_to_f32(di[d]), bf16_to_f32(kernel_out[row(b, i, h) + d]), sum_pdp);
        }
        for (int64_t d = 0; d < HD; ++d) {
          float o = 0.0f, gq_d = 0.0f;
          for (int64_t j = 0; j < T; ++j) {
            const float pb = rb(p[j]);  // the backward's bf16 probabilities
            const float pf = pb;  // the forward's bf16 probabilities: the normalized ones (two passes)
            const float g = ref_f32 ? rb(p[j] * (dp[j] - sum_pdp) * scale) : rb(rb(p[j] * (dp[j] - sum_pdp)) * scale);
            o = std::fma(pf, bf16_to_f32(v[row(b, j, h) + d]), o);
            gq_d = std::fma(g, bf16_to_f32(k[row(b, j, h) + d]), gq_d);
            dk_acc[j * HD + d] = std::fma(g, bf16_to_f32(qi[d]), dk_acc[j * HD + d]);
            dv_acc[j * HD + d] = std::fma(pb, bf16_to_f32(di[d]), dv_acc[j * HD + d]);
          }
          out_ref[row(b, i, h) + d] = f32_to_bf16(o);
          dq_ref[row(b, i, h) + d] = f32_to_bf16(gq_d);
        }
      }
      for (int64_t j = 0; j < T; ++j)
        for (int64_t d = 0; d < HD; ++d) {
          dk_ref[row(b, j, h) + d] = f32_to_bf16(dk_acc[j * HD + d]);
          dv_ref[row(b, j, h) + d] = f32_to_bf16(dv_acc[j * HD + d]);
        }
    }
  return {dres.download(), gq.download(), gk.download(), gv.download(), out_ref, dq_ref, dk_ref, dv_ref};
}

void test_vision_attention() {
  for (const bool f32 : {false, true}) {
    const VisionAttentionResult r = run_vision_attention(f32, f32);
    const std::string tag = f32 ? " (fp32 scores)" : "";
    check_codes(("vision_attention fwd" + tag).c_str(), r.out, r.out_ref, 2, 1e-3f);
    check_codes(("vision_attention d_q" + tag).c_str(), r.dq, r.dq_ref, 2, 1e-3f);
    check_codes(("vision_attention d_k" + tag).c_str(), r.dk, r.dk_ref, 2, 1e-3f);
    check_codes(("vision_attention d_v" + tag).c_str(), r.dv, r.dv_ref, 2, 1e-3f);
  }
  // negative control: the fp32-score kernels against the eager rounding points' reference must leave the tolerance
  const VisionAttentionResult n = run_vision_attention(true, false);
  int64_t beyond = 0;
  for (size_t i = 0; i < n.dq.size(); ++i) {
    const int d = code_distance(n.dq[i], n.dq_ref[i]);
    if (d > 2 && std::fabs(bf16_to_f32(n.dq[i]) - bf16_to_f32(n.dq_ref[i])) > 1e-3f) ++beyond;
  }
  const bool ok = beyond > 0;
  std::printf("[%s] negative control: fp32-score d_q against the eager reference, %lld codes beyond the tolerance\n", ok ? "PASS" : "FAIL",
              static_cast<long long>(beyond));
  if (!ok) ++failures;
}



}  // namespace


// The joint attention's masks built on the device against build_attention_allowed's rows, bit for bit (one and two
// suffix blocks, with and without a soft prompt, text pad masks with holes), and the RoPE rows gathered from the
// per-position table against the per-row host evaluation the step used before. Negative controls: a mask from a pad
// mask with one text column flipped, and a RoPE row of a shifted position, must differ.
void test_joint_tables() {
  using pi05::arch::kHeadDim;
  const int64_t B = 3, img = pi05::arch::kCameras * pi05::arch::kVisionTokens;
  for (int blocks : {1, 2}) {
    for (int64_t soft : {int64_t{0}, int64_t{4}}) {
      pi05::Config config;
      config.text_tokens = 48;
      config.suffix_len = 10;
      config.soft_prompt_tokens = soft;
      const int64_t text_len = 40, S = config.suffix_len, P = img + text_len + soft, J = P + blocks * S, K_A = P + S;
      const int64_t pitch = (K_A + 7) / 8 * 8;
      std::vector<uint8_t> lang(B * config.text_tokens, 0);
      std::bernoulli_distribution hole(0.1);
      for (int64_t b = 0; b < B; ++b)
        for (int64_t t = 0; t < 30 - 7 * b; ++t) lang[b * config.text_tokens + t] = hole(rng) ? 0 : 1;
      const auto allowed = pi05::build_attention_allowed(lang, B, config, text_len, blocks, soft);
      std::vector<uint8_t> want_a(B * K_A * pitch, 0), want_s(B * S * pitch, 0), want_b(B * S * pitch, 0);
      for (int64_t b = 0; b < B; ++b) {
        const uint8_t* rows = allowed.data() + b * J * J;
        for (int64_t q = 0; q < K_A; ++q)
          for (int64_t k = 0; k < K_A; ++k) want_a[(b * K_A + q) * pitch + k] = rows[q * J + k];
        for (int64_t q = 0; q < S; ++q)
          for (int64_t k = 0; k < K_A; ++k) want_s[(b * S + q) * pitch + k] = rows[(P + q) * J + k];
        for (int64_t q = 0; blocks == 2 && q < S; ++q) {
          for (int64_t k = 0; k < P; ++k) want_b[(b * S + q) * pitch + k] = rows[(K_A + q) * J + k];
          for (int64_t k = 0; k < S; ++k) want_b[(b * S + q) * pitch + P + k] = rows[(K_A + q) * J + K_A + k];
        }
      }
      const auto device_mask = [&](const std::vector<uint8_t>& pad, int mode) {
        Dev<uint8_t> lm(pad), out((mode == 0 ? K_A : S) * B * pitch);
        kernels::joint_attention_mask_u8(lm.ptr(), out.ptr(), mode, B, config.text_tokens, img, text_len, P, S, pitch);
        return out.download();
      };
      const std::string tag = " blocks " + std::to_string(blocks) + " soft " + std::to_string(soft);
      const auto report = [&](const std::string& name, bool ok) {
        std::printf("[%s] %s%s\n", ok ? "PASS" : "FAIL", name.c_str(), tag.c_str());
        if (!ok) ++failures;
      };
      report("joint_attention_mask_u8 mask_a exact", device_mask(lang, 0) == want_a);
      report("joint_attention_mask_u8 mask_s exact", device_mask(lang, 1) == want_s);
      if (blocks == 2) report("joint_attention_mask_u8 mask_b exact", device_mask(lang, 2) == want_b);
      auto flipped = lang;
      flipped[1 * config.text_tokens + 5] ^= 1;
      report("negative control: a flipped text column changes mask_a", device_mask(flipped, 0) != want_a);

      // RoPE rows: the per-(sample, token) host evaluation against the gather from the per-position table
      const auto positions = pi05::build_position_ids(lang, B, config, text_len, blocks, soft);
      const int64_t HD = kHeadDim, half = HD / 2;
      std::vector<uint16_t> want_cos(B * J * HD), want_sin(B * J * HD), table(2 * J * half);
      for (int64_t j = 0; j < half; ++j) {
        const float inv_freq = 1.0f / static_cast<float>(std::pow(10000.0, static_cast<double>(2 * j) / static_cast<double>(HD)));
        const float inv_freq_bf16 = bf16_to_f32(f32_to_bf16(inv_freq));
        for (int64_t r = 0; r < B * J; ++r) {
          const float freq = inv_freq_bf16 * static_cast<float>(positions[r]);
          want_cos[r * HD + j] = want_cos[r * HD + j + half] = f32_to_bf16(static_cast<float>(std::cos(freq)));
          want_sin[r * HD + j] = want_sin[r * HD + j + half] = f32_to_bf16(static_cast<float>(std::sin(freq)));
        }
        for (int64_t p = 0; p < J; ++p) {
          const float freq = inv_freq_bf16 * static_cast<float>(p);
          table[p * half + j] = f32_to_bf16(static_cast<float>(std::cos(freq)));
          table[(J + p) * half + j] = f32_to_bf16(static_cast<float>(std::sin(freq)));
        }
      }
      const auto gather = [&](const std::vector<int64_t>& pos) {
        Dev<int64_t> dp(pos);
        Dev<uint16_t> dt(table), c(B * J * HD), sn(B * J * HD);
        kernels::rope_tables_from_positions_bf16(dp.ptr(), dt.ptr(), dt.ptr() + J * half, c.ptr(), sn.ptr(), B * J, HD);
        return std::make_pair(c.download(), sn.download());
      };
      const auto [got_cos, got_sin] = gather(positions);
      report("rope_tables_from_positions_bf16 cos exact", got_cos == want_cos);
      report("rope_tables_from_positions_bf16 sin exact", got_sin == want_sin);
      auto shifted = positions;
      shifted[J + 3] += 1;
      report("negative control: a shifted position changes the RoPE rows", gather(shifted).first != want_cos);
    }
  }
}

int main() {
  test_elementwise();
  test_broadcast_and_residual();
  test_norms();
  test_attention_helpers();
  test_inputs_and_loss();
  test_matmul();
  test_image_history();
  test_temporal_attention();
  test_vision_attention();
  test_joint_tables();
  cuda_synchronize();
  std::printf("M1 kernels %s (%d failures)\n", failures == 0 ? "OK" : "FAILED", failures);
  return failures == 0 ? 0 : 1;
}
