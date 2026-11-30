// The normalizations' and the reductions' speed settings (native/targets/<target>/target.h) and the residual sums'
// vector kernels: each schedule of the kernels against a host evaluation of the stated arithmetic, bit for bit, under
// whatever values the environment sets (FRT_TRAIN_COL_COMBINE, FRT_TRAIN_NORM_VECTORS, FRT_TRAIN_ROW_REDUCE,
// FRT_TRAIN_ROW_NORM). Run it once per value: every run must pass, so every schedule gives the same bits. Each check
// has a control, a host evaluation of a neighbouring arithmetic (another order or rounding), which must differ from the
// kernel's result.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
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
  explicit Dev(size_t bytes) : buf(bytes > 0 ? bytes : 1) {}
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

template <typename T>
size_t differing(const std::vector<T>& a, const std::vector<T>& b) {
  size_t n = 0;
  for (size_t i = 0; i < a.size(); ++i) n += std::memcmp(&a[i], &b[i], sizeof(T)) != 0;
  return n;
}

// The kernel's result equals the stated arithmetic, and differs from the control's.
template <typename T>
void expect(const std::string& what, const std::vector<T>& got, const std::vector<T>& ref, const std::vector<T>& control) {
  const size_t bad = differing(got, ref), moved = differing(got, control);
  const bool ok = bad == 0 && moved > 0;
  std::printf("[%s] %-58s %zu of %zu differ (control: %zu differ%s)\n", ok ? "PASS" : "FAIL", what.c_str(), bad, got.size(), moved,
              moved ? "" : ", the check cannot tell");
  if (!ok) ++failures;
}

// fp32 sums over chunks of kReduceChunk terms in order, the chunks' partials summed in chunk order; `reversed` sums the
// partials from the last chunk (the control).
template <typename F>
float chunked(int64_t n, F term, bool reversed = false) {
  const int64_t chunks = (n + kernels::kReduceChunk - 1) / kernels::kReduceChunk;
  std::vector<float> parts(chunks);
  for (int64_t c = 0; c < chunks; ++c) {
    float acc = 0.0f;
    for (int64_t i = c * kernels::kReduceChunk; i < std::min(n, (c + 1) * kernels::kReduceChunk); ++i) acc = term(i, acc);
    parts[c] = acc;
  }
  float total = 0.0f;
  for (int64_t c = 0; c < chunks; ++c) total += parts[reversed ? chunks - 1 - c : c];
  return total;
}

// ---- column reductions: the chunk partials combined in chunk order ----
// fp32 outputs (the parameters' gradients of an fp32 master copy), so an order's last bit shows.
std::vector<float> to_f32(const std::vector<uint16_t>& v) {
  std::vector<float> out(v.size());
  for (size_t i = 0; i < v.size(); ++i) out[i] = L(v[i]);
  return out;
}

void test_column_sums(int64_t rows, int64_t cols) {
  std::normal_distribution<float> normal(0.0f, 1.0f);
  std::vector<float> g(rows * cols), acc0(cols);
  for (auto& v : g) v = normal(rng);
  for (auto& v : acc0) v = normal(rng);
  Dev dg = upload(g), dacc = upload(acc0);
  kernels::sum_rows_accumulate(DTensor{dg.as<float>(), {rows, cols}, DType::F32}, DTensor{dacc.as<float>(), {cols}, DType::F32}, rows, cols);
  std::vector<float> ref(cols), control(cols);
  for (int64_t d = 0; d < cols; ++d) {
    const auto term = [&](int64_t r, float acc) { return acc + g[r * cols + d]; };
    ref[d] = acc0[d] + chunked(rows, term);
    control[d] = acc0[d] + chunked(rows, term, true);
  }
  expect("sum_rows_accumulate rows=" + std::to_string(rows) + " cols=" + std::to_string(cols), download<float>(dacc, cols), ref, control);
}

// The RMS norm's weight gradient (one output a column) and LayerNorm's weight and bias gradients (two).
void test_norm_weight_grads(int64_t rows, int64_t dim) {
  const auto xb = random_bf16(rows * dim, 2.0f), dyb = random_bf16(rows * dim, 0.3f);
  const auto x = to_f32(xb), w = to_f32(random_bf16(dim, 0.5f)), dy = to_f32(dyb);
  std::vector<float> mean(rows), inv(rows);
  for (int64_t r = 0; r < rows; ++r) {
    mean[r] = 0.01f * static_cast<float>(r % 7);
    inv[r] = 0.5f + 0.001f * static_cast<float>(r % 13);
  }
  Dev dxb = upload(xb), ddyb = upload(dyb), dx = upload(x), dw = upload(w), ddy = upload(dy), dmean = upload(mean), dinv = upload(inv);
  Dev dgxb(rows * dim * 2), dgx(rows * dim * 4), dgw(dim * 4), dgb(dim * 4), dgr(dim * 4);
  const std::string shape = " rows=" + std::to_string(rows) + " dim=" + std::to_string(dim);

  kernels::rms_norm_backward_bf16(dxb.as<uint16_t>(), dinv.as<float>(), DTensor{dw.as<float>(), {dim}, DType::F32}, ddyb.as<uint16_t>(),
                                  dgxb.as<uint16_t>(), DTensor{dgr.as<float>(), {dim}, DType::F32}, rows, dim, false);
  std::vector<float> gr(dim), gr_c(dim);
  for (int64_t d = 0; d < dim; ++d) {
    const auto term = [&](int64_t r, float acc) { return std::fma(dy[r * dim + d], x[r * dim + d] * inv[r], acc); };
    gr[d] = chunked(rows, term);
    gr_c[d] = chunked(rows, term, true);
  }
  expect("rms_norm_backward dw (f32)" + shape, download<float>(dgr, dim), gr, gr_c);

  kernels::layer_norm_backward_f32(dx.as<float>(), dmean.as<float>(), dinv.as<float>(), dw.as<float>(), ddy.as<float>(), dgx.as<float>(),
                                   dgw.as<float>(), dgb.as<float>(), rows, dim, false);
  std::vector<float> gw(dim), gb(dim), gw_c(dim), gb_c(dim);
  for (int64_t d = 0; d < dim; ++d) {
    const auto dw_term = [&](int64_t r, float acc) { return std::fma(dy[r * dim + d], (x[r * dim + d] - mean[r]) * inv[r], acc); };
    const auto db_term = [&](int64_t r, float acc) { return acc + dy[r * dim + d]; };
    gw[d] = chunked(rows, dw_term);
    gb[d] = chunked(rows, db_term);
    gw_c[d] = chunked(rows, dw_term, true);
    gb_c[d] = chunked(rows, db_term, true);
  }
  expect("layer_norm_backward dw (f32)" + shape, download<float>(dgw, dim), gw, gw_c);
  expect("layer_norm_backward db (f32)" + shape, download<float>(dgb, dim), gb, gb_c);
}

// ---- the normalizations' elementwise halves: the stated element arithmetic ----
// Every apply and input gradient against the host's evaluation of its expression with its rounding points; the
// control is the same expression rounded elsewhere (another association or contraction). `offset` moves the
// activations off 16-byte alignment and an odd `dim` off whole vectors: the scalar kernels.
struct Shape {
  int64_t rows, dim, offset;
  std::string str() const {
    return " rows=" + std::to_string(rows) + " dim=" + std::to_string(dim) + (offset ? " unaligned" : "");
  }
};

std::vector<float> row_values(int64_t rows, float base, float step, int period) {
  std::vector<float> v(rows);
  for (int64_t r = 0; r < rows; ++r) v[r] = base + step * static_cast<float>(r % period);
  return v;
}

std::vector<uint16_t> tail(const Dev& d, int64_t offset, int64_t n) {
  std::vector<uint16_t> all(n + offset);
  copy_device_to_host(all.data(), const_cast<Dev&>(d).buf.data(), all.size() * 2);
  return {all.begin() + offset, all.end()};
}

void test_applies(const Shape& sh) {
  const int64_t rows = sh.rows, dim = sh.dim, off = sh.offset, n = rows * dim;
  const auto xb = random_bf16(n + off, 2.0f), wb = random_bf16(dim, 0.5f), bb = random_bf16(dim, 0.5f);
  const auto xf = to_f32(xb), wf = to_f32(wb), bf = to_f32(bb);
  const int64_t batch = 3, len = rows / batch;
  const auto mb = random_bf16(batch * 3 * dim, 0.5f);
  const auto mf = to_f32(mb);
  const auto inv = row_values(rows, 0.37f, 0.013f, 11), mean = row_values(rows, -0.21f, 0.017f, 7);
  Dev dxb = upload(xb), dxf = upload(xf), dwb = upload(wb), dwf = upload(wf), dbb = upload(bb), dbf = upload(bf), dmb = upload(mb), dmf = upload(mf);
  Dev dinv = upload(inv), dmean = upload(mean), out((n + off) * 2), gate(batch * dim * 2);
  const uint16_t* x = dxb.as<uint16_t>() + off;
  uint16_t* o = out.as<uint16_t>() + off;
  std::vector<uint16_t> ref(n), control(n);
  const auto X = [&](int64_t i) { return L(xb[off + i]); };

  // the RMS norm, bf16 and fp32 weights (the bf16 activations) and the fp32 activations: bf16((x * inv) * (1 + w))
  for (int form = 0; form < 3; ++form) {
    if (form == 0) kernels::rms_norm_from_inv_bf16(x, dinv.as<float>(), DTensor{dwb.as<uint16_t>(), {dim}, DType::BF16}, o, rows, dim);
    if (form == 1) kernels::rms_norm_from_inv_bf16(x, dinv.as<float>(), DTensor{dwf.as<float>(), {dim}, DType::F32}, o, rows, dim);
    if (form == 2) kernels::rms_norm_from_inv_f32_to_bf16(dxf.as<float>() + off, dinv.as<float>(), dwf.as<float>(), o, rows, dim);
    for (int64_t i = 0; i < n; ++i) {
      const float xv = X(i), r = inv[i / dim], w = wf[i % dim];
      ref[i] = f32_to_bf16((xv * r) * (1.0f + w));
      control[i] = f32_to_bf16(xv * (r * (1.0f + w)));
    }
    const char* names[] = {"rms_norm_from_inv bf16 weight", "rms_norm_from_inv f32 weight", "rms_norm_from_inv f32 rows"};
    expect(names[form] + sh.str(), tail(out, off, n), ref, control);
  }

  // LayerNorm, bf16 and fp32 activations: bf16(fma((x - mean) * inv, w, b))
  for (int form = 0; form < 2; ++form) {
    if (form == 0) kernels::layer_norm_from_stats_bf16(x, dmean.as<float>(), dinv.as<float>(), dwb.as<uint16_t>(), dbb.as<uint16_t>(), o, rows, dim);
    if (form == 1)
      kernels::layer_norm_from_stats_f32_to_bf16(dxf.as<float>() + off, dmean.as<float>(), dinv.as<float>(), dwf.as<float>(), dbf.as<float>(), o, rows, dim);
    for (int64_t i = 0; i < n; ++i) {
      const int64_t r = i / dim, d = i % dim;
      const float h = (X(i) - mean[r]) * inv[r];
      ref[i] = f32_to_bf16(std::fma(h, wf[d], bf[d]));
      control[i] = f32_to_bf16(h * wf[d] + bf[d]);
    }
    expect(std::string(form ? "layer_norm_from_stats f32 rows" : "layer_norm_from_stats bf16") + sh.str(), tail(out, off, n), ref, control);
  }

  // the adaptive RMS norm, bf16 and fp32 modulations: bf16(fma(x * inv, 1 + scale, shift))
  for (int form = 0; form < 2; ++form) {
    const DTensor mod = form ? DTensor{dmf.as<float>(), {batch, 3 * dim}, DType::F32} : DTensor{dmb.as<uint16_t>(), {batch, 3 * dim}, DType::BF16};
    kernels::ada_rms_norm_from_inv_bf16(x, dinv.as<float>(), mod, o, gate.as<uint16_t>(), batch, len, dim);
    const int64_t m = batch * len * dim;
    std::vector<uint16_t> ref_a(m), control_a(m);
    for (int64_t i = 0; i < m; ++i) {
      const int64_t r = i / dim, d = i % dim, b = r / len;
      const float h = X(i) * inv[r], sc = mf[b * 3 * dim + d], sh_ = mf[b * 3 * dim + dim + d];
      ref_a[i] = f32_to_bf16(std::fma(h, 1.0f + sc, sh_));
      control_a[i] = f32_to_bf16(h * (1.0f + sc) + sh_);
    }
    expect(std::string(form ? "ada_rms_norm_from_inv f32 modulation" : "ada_rms_norm_from_inv bf16 modulation") + sh.str(), tail(out, off, m), ref_a,
           control_a);
    // the gate: bf16 of the modulation's third part; control: its second
    std::vector<uint16_t> ref_g(batch * dim), control_g(batch * dim);
    for (int64_t i = 0; i < batch * dim; ++i) {
      ref_g[i] = f32_to_bf16(mf[(i / dim) * 3 * dim + 2 * dim + i % dim]);
      control_g[i] = f32_to_bf16(mf[(i / dim) * 3 * dim + dim + i % dim]);
    }
    expect(std::string(form ? "ada gate f32 modulation" : "ada gate bf16 modulation") + sh.str(), download<uint16_t>(gate, batch * dim), ref_g, control_g);
    // the tree form's apply: bf16(fma(x * inv, 1 + scale, shift)) as instructions (no subnormals here); the same gate
    copy_host_to_device(gate.as<uint16_t>(), std::vector<uint16_t>(batch * dim, 0).data(), batch * dim * 2);
    kernels::ada_rms_norm_fma_from_inv_bf16(x, dinv.as<float>(), mod, o, gate.as<uint16_t>(), batch, len, dim);
    expect(std::string(form ? "ada_rms_norm_fma_from_inv f32 modulation" : "ada_rms_norm_fma_from_inv bf16 modulation") + sh.str(), tail(out, off, m), ref_a,
           control_a);
    expect(std::string(form ? "ada fma gate f32 modulation" : "ada fma gate bf16 modulation") + sh.str(), download<uint16_t>(gate, batch * dim), ref_g,
           control_g);
  }

  // the tree form's LayerNorm apply: bf16(fma(inv * (x - mean), w, b)); control: the product rounded before the sum
  kernels::layer_norm_fma_from_stats_bf16(x, dmean.as<float>(), dinv.as<float>(), dwb.as<uint16_t>(), dbb.as<uint16_t>(), o, rows, dim);
  for (int64_t i = 0; i < n; ++i) {
    const int64_t r = i / dim, d = i % dim;
    const float h = inv[r] * (X(i) - mean[r]);
    ref[i] = f32_to_bf16(std::fma(h, wf[d], bf[d]));
    control[i] = f32_to_bf16(h * wf[d] + bf[d]);
  }
  expect("layer_norm_fma_from_stats" + sh.str(), tail(out, off, n), ref, control);
}

// The input gradients, the row sums from the kernels' reductions in chunk order.
void test_input_grads(const Shape& sh) {
  const int64_t rows = sh.rows, dim = sh.dim, off = sh.offset, n = rows * dim;
  // The output gradient near a multiple of the input and the statistics the rows' own: the two terms of each gradient
  // nearly cancel, where a rounding point shows past bf16.
  const auto xb = random_bf16(n + off, 2.0f), noise = random_bf16(n + off, 0.02f), wb = random_bf16(dim, 0.05f);
  std::vector<uint16_t> dyb(n + off);
  for (int64_t i = 0; i < n + off; ++i) dyb[i] = f32_to_bf16(0.5f * L(xb[i]) + L(noise[i]));
  const auto wf = to_f32(wb);
  const auto res = random_bf16(n + off, 0.2f);  // a residual stream's gradient
  std::vector<uint16_t> wl(dim);  // LayerNorm's weight near 1 (the RMS norms' 1 + w is)
  for (int64_t d = 0; d < dim; ++d) wl[d] = f32_to_bf16(1.0f + L(wb[d]));
  const auto wlf = to_f32(wl);
  const int64_t batch = 3, len = rows / batch;
  const auto mb = random_bf16(batch * 3 * dim, 0.05f), gg = random_bf16(batch * dim, 0.1f);
  const auto mf = to_f32(mb);
  std::vector<float> inv(rows), mean(rows), inv_c(rows);
  for (int64_t r = 0; r < rows; ++r) {
    double s1 = 0.0, s2 = 0.0;
    for (int64_t d = 0; d < dim; ++d) {
      const double v = L(xb[off + r * dim + d]);
      s1 += v;
      s2 += v * v;
    }
    mean[r] = static_cast<float>(s1 / dim);
    inv[r] = static_cast<float>(1.0 / std::sqrt(s2 / dim + 1e-6));                                 // the RMS norms'
    inv_c[r] = static_cast<float>(1.0 / std::sqrt(s2 / dim - (s1 / dim) * (s1 / dim) + 1e-6));  // LayerNorm's
  }
  Dev dxb = upload(xb), ddy = upload(dyb), dwb = upload(wb), dwl = upload(wl), dwf = upload(wf), dmb = upload(mb), dmf = upload(mf), dgg = upload(gg);
  Dev dinv = upload(inv), dinvc = upload(inv_c), dmean = upload(mean), gx((n + off) * 2), gw(dim * 4), gb(dim * 4), gm(batch * 3 * dim * 4);
  const uint16_t* x = dxb.as<uint16_t>() + off;
  const uint16_t* dy = ddy.as<uint16_t>() + off;
  uint16_t* g_x = gx.as<uint16_t>() + off;
  const auto X = [&](int64_t i) { return L(xb[off + i]); };
  const auto DY = [&](int64_t i) { return L(dyb[off + i]); };

  // the RMS norms: dx = fma(r, g, -(coef * x)), coef = ((r * r * r) / dim) * sum(g * x), g = dy * (1 + s)
  for (int form = 0; form < 3; ++form) {  // fp32 weight; the adaptive norm with a bf16 and an fp32 modulation
    if (form == 0)
      kernels::rms_norm_backward_bf16(x, dinv.as<float>(), DTensor{dwf.as<float>(), {dim}, DType::F32}, dy, g_x, DTensor{gw.as<float>(), {dim}, DType::F32},
                                      rows, dim, false);
    if (form == 1)
      kernels::ada_rms_norm_backward_bf16(x, dinv.as<float>(), DTensor{dmb.as<uint16_t>(), {batch, 3 * dim}, DType::BF16}, dy, dgg.as<uint16_t>(), g_x,
                                          DTensor{gm.as<uint16_t>(), {batch, 3 * dim}, DType::BF16}, batch, len, dim);
    if (form == 2)
      kernels::ada_rms_norm_backward_bf16(x, dinv.as<float>(), DTensor{dmf.as<float>(), {batch, 3 * dim}, DType::F32}, dy, dgg.as<uint16_t>(), g_x,
                                          DTensor{gm.as<float>(), {batch, 3 * dim}, DType::F32}, batch, len, dim);
    const int64_t used = form ? batch * len : rows;
    std::vector<uint16_t> ref(used * dim), control(used * dim);
    for (int64_t r = 0; r < used; ++r) {
      const auto S = [&](int64_t d) { return form ? mf[(r / len) * 3 * dim + d] : wf[d]; };
      const auto G = [&](int64_t d) { return DY(r * dim + d) * (1.0f + S(d)); };
      const float sum_gx = chunked(dim, [&](int64_t d, float acc) { return std::fma(G(d), X(r * dim + d), acc); });
      const float rr = inv[r], coef = ((rr * rr * rr) / static_cast<float>(dim)) * sum_gx;
      for (int64_t d = 0; d < dim; ++d) {
        ref[r * dim + d] = f32_to_bf16(std::fma(rr, G(d), -(coef * X(r * dim + d))));
        control[r * dim + d] = f32_to_bf16(std::fma(-coef, X(r * dim + d), rr * G(d)));
      }
    }
    const char* names[] = {"rms_norm_backward dx f32 weight", "ada_rms_norm_backward dx bf16 modulation", "ada_rms_norm_backward dx f32 modulation"};
    expect(names[form] + sh.str(), tail(gx, off, used * dim), ref, control);
    if (form == 0) {  // into the residual stream's gradient, in place: bf16(bf16(dx) + residual); control: one rounding
      copy_host_to_device(gx.as<uint16_t>(), res.data(), res.size() * 2);
      kernels::rms_norm_backward_bf16(x, dinv.as<float>(), DTensor{dwf.as<float>(), {dim}, DType::F32}, dy, g_x, DTensor{gw.as<float>(), {dim}, DType::F32},
                                      rows, dim, false, g_x);
      std::vector<uint16_t> ref_r(n), control_r(n);
      for (int64_t r = 0; r < rows; ++r) {
        const auto G = [&](int64_t d) { return DY(r * dim + d) * (1.0f + wf[d]); };
        const float sum_gx = chunked(dim, [&](int64_t d, float acc) { return std::fma(G(d), X(r * dim + d), acc); });
        const float rr = inv[r], coef = ((rr * rr * rr) / static_cast<float>(dim)) * sum_gx;
        for (int64_t d = 0; d < dim; ++d) {
          const float dx = std::fma(rr, G(d), -(coef * X(r * dim + d))), rv = L(res[off + r * dim + d]);
          ref_r[r * dim + d] = f32_to_bf16(L(f32_to_bf16(dx)) + rv);
          control_r[r * dim + d] = f32_to_bf16(dx + rv);
        }
      }
      expect("rms_norm_backward dx + residual" + sh.str(), tail(gx, off, n), ref_r, control_r);
    }
  }

  // LayerNorm: dx = inv * fma(-x_hat, mean_gx, g - mean_g), g = dy * w, x_hat = (x - mean) * inv
  kernels::layer_norm_backward_bf16(x, dmean.as<float>(), dinvc.as<float>(), dwl.as<uint16_t>(), dy, g_x, gw.as<uint16_t>(), gb.as<uint16_t>(), rows, dim,
                                    false);
  std::vector<uint16_t> ref(n), control(n);
  for (int64_t r = 0; r < rows; ++r) {
    const auto G = [&](int64_t d) { return DY(r * dim + d) * wlf[d]; };
    const auto XH = [&](int64_t d) { return (X(r * dim + d) - mean[r]) * inv_c[r]; };
    const float sum_g = chunked(dim, [&](int64_t d, float acc) { return acc + G(d); });
    const float sum_gx = chunked(dim, [&](int64_t d, float acc) { return std::fma(G(d), XH(d), acc); });
    const float mean_g = sum_g / static_cast<float>(dim), mean_gx = sum_gx / static_cast<float>(dim);
    for (int64_t d = 0; d < dim; ++d) {
      ref[r * dim + d] = f32_to_bf16(inv_c[r] * std::fma(-XH(d), mean_gx, G(d) - mean_g));
      control[r * dim + d] = f32_to_bf16(inv_c[r] * (G(d) - mean_g - XH(d) * mean_gx));
    }
  }
  expect("layer_norm_backward dx" + sh.str(), tail(gx, off, n), ref, control);

  // into the residual stream's gradient (another buffer): bf16(bf16(dx) + residual); control: one rounding
  Dev dres = upload(res);
  kernels::layer_norm_backward_bf16(x, dmean.as<float>(), dinvc.as<float>(), dwl.as<uint16_t>(), dy, g_x, gw.as<uint16_t>(), gb.as<uint16_t>(), rows, dim,
                                    false, dres.as<uint16_t>() + off);
  std::vector<uint16_t> ref_r(n), control_r(n);
  for (int64_t r = 0; r < rows; ++r) {
    const auto G = [&](int64_t d) { return DY(r * dim + d) * wlf[d]; };
    const auto XH = [&](int64_t d) { return (X(r * dim + d) - mean[r]) * inv_c[r]; };
    const float sum_g = chunked(dim, [&](int64_t d, float acc) { return acc + G(d); });
    const float sum_gx = chunked(dim, [&](int64_t d, float acc) { return std::fma(G(d), XH(d), acc); });
    const float mean_g = sum_g / static_cast<float>(dim), mean_gx = sum_gx / static_cast<float>(dim);
    for (int64_t d = 0; d < dim; ++d) {
      const float dx = inv_c[r] * std::fma(-XH(d), mean_gx, G(d) - mean_g), rv = L(res[off + r * dim + d]);
      ref_r[r * dim + d] = f32_to_bf16(L(f32_to_bf16(dx)) + rv);
      control_r[r * dim + d] = f32_to_bf16(dx + rv);
    }
  }
  expect("layer_norm_backward dx + residual" + sh.str(), tail(gx, off, n), ref_r, control_r);
}

// ---- the row statistics and a row normalization's launches ----
// row_inv_rms, row_mean_inv_std and the row norms (rms_norm_rows_bf16, layer_norm_rows_bf16: one launch or two) against
// the host's chunk-order sums and the applies above; controls: the chunk partials summed from the last (statistics),
// LayerNorm's output unfused, the RMS norm's with the weight one element on (its rounding points are checked above
// at sizes where another association shows).
void test_row_norms(int64_t rows, int64_t dim, int64_t off) {
  const float eps = 1e-6f;
  const int64_t n = rows * dim;
  const auto xb = random_bf16(n + off, 2.0f), wb = random_bf16(dim, 0.5f), bb = random_bf16(dim, 0.5f);
  const auto wf = to_f32(wb), bf = to_f32(bb);
  Dev dx = upload(xb), dwf = upload(wf), dwb = upload(wb), dbb = upload(bb), out((n + off) * 2), inv(rows * 4), mean(rows * 4);
  const uint16_t* x = dx.as<uint16_t>() + off;
  uint16_t* o = out.as<uint16_t>() + off;
  const auto X = [&](int64_t i) { return L(xb[off + i]); };
  const std::string shape = " rows=" + std::to_string(rows) + " dim=" + std::to_string(dim) + (off ? " unaligned" : "");
  std::vector<float> inv_r(rows), inv_c(rows), mean_r(rows), mean_c(rows), std_r(rows), std_c(rows);
  for (int64_t r = 0; r < rows; ++r) {
    const auto sq = [&](int64_t d, float acc) { return std::fma(X(r * dim + d), X(r * dim + d), acc); };
    const auto plain = [&](int64_t d, float acc) { return acc + X(r * dim + d); };
    inv_r[r] = 1.0f / std::sqrt(chunked(dim, sq) / static_cast<float>(dim) + eps);
    inv_c[r] = 1.0f / std::sqrt(chunked(dim, sq, true) / static_cast<float>(dim) + eps);
    mean_r[r] = chunked(dim, plain) / static_cast<float>(dim);
    mean_c[r] = chunked(dim, plain, true) / static_cast<float>(dim);
    const auto centered = [&](int64_t d, float acc) {
      const float v = X(r * dim + d) - mean_r[r];
      return std::fma(v, v, acc);
    };
    std_r[r] = 1.0f / std::sqrt(chunked(dim, centered) / static_cast<float>(dim) + eps);
    std_c[r] = 1.0f / std::sqrt(chunked(dim, centered, true) / static_cast<float>(dim) + eps);
  }
  kernels::row_inv_rms(x, inv.as<float>(), eps, rows, dim);
  expect("row_inv_rms" + shape, download<float>(inv, rows), inv_r, inv_c);
  kernels::row_mean_inv_std(x, mean.as<float>(), inv.as<float>(), eps, rows, dim);
  expect("row_mean" + shape, download<float>(mean, rows), mean_r, mean_c);
  expect("row_inv_std" + shape, download<float>(inv, rows), std_r, std_c);

  std::vector<uint16_t> ref(n), control(n);
  for (int form = 0; form < 2; ++form) {  // the RMS norm with an fp32 and a bf16 weight
    kernels::rms_norm_rows_bf16(x, form ? DTensor{dwb.as<uint16_t>(), {dim}, DType::BF16} : DTensor{dwf.as<float>(), {dim}, DType::F32}, o,
                                inv.as<float>(), eps, rows, dim);
    for (int64_t i = 0; i < n; ++i) {
      ref[i] = f32_to_bf16((X(i) * inv_r[i / dim]) * (1.0f + wf[i % dim]));
      control[i] = f32_to_bf16((X(i) * inv_r[i / dim]) * (1.0f + wf[(i + 1) % dim]));
    }
    expect(std::string(form ? "rms_norm_rows bf16 weight" : "rms_norm_rows f32 weight") + shape, tail(out, off, n), ref, control);
    expect(std::string("rms_norm_rows inv") + shape, download<float>(inv, rows), inv_r, inv_c);
  }
  kernels::layer_norm_rows_bf16(x, dwb.as<uint16_t>(), dbb.as<uint16_t>(), o, mean.as<float>(), inv.as<float>(), eps, rows, dim);
  for (int64_t i = 0; i < n; ++i) {
    const int64_t r = i / dim, d = i % dim;
    ref[i] = f32_to_bf16(std::fma((X(i) - mean_r[r]) * std_r[r], wf[d], bf[d]));
    control[i] = f32_to_bf16((X(i) - mean_r[r]) * std_r[r] * wf[d] + bf[d]);
  }
  expect("layer_norm_rows" + shape, tail(out, off, n), ref, control);
  expect("layer_norm_rows mean" + shape, download<float>(mean, rows), mean_r, mean_c);
  expect("layer_norm_rows inv" + shape, download<float>(inv, rows), std_r, std_c);
}

// ---- the residual sums with a bias or a table (elementwise.cu): 16-byte vectors where the shapes allow ----
// add_rows_bias_bf16: bf16((a + b) + bias), control bf16(bf16(a + b) + bias); add_broadcast_rows (bf16, f32): x + table,
// control the table one element on. Aligned whole-vector shapes take the vector kernels, `off` and an odd width the
// scalar ones; each result is also compared with the scalar kernel's on the same values off alignment.
void test_bias_sums(int64_t rows, int64_t dim, int64_t off) {
  const int64_t n = rows * dim;
  const auto ab = random_bf16(n + 1, 1.0f), bb = random_bf16(n + 1, 0.1f), biasb = random_bf16(dim + 1, 0.3f);
  const std::string shape = " rows=" + std::to_string(rows) + " dim=" + std::to_string(dim) + (off ? " unaligned" : "");
  Dev da = upload(ab), db = upload(bb), dbias = upload(biasb), out((n + 1) * 2), out_s((n + 1) * 2);
  const auto A = [&](int64_t i) { return L(ab[off + i]); };
  const auto B = [&](int64_t i) { return L(bb[off + i]); };
  // the scalar kernel's result on the same values, one element off alignment
  std::vector<uint16_t> shifted_a(ab.begin() + off, ab.begin() + off + n), shifted_b(bb.begin() + off, bb.begin() + off + n);
  shifted_a.insert(shifted_a.begin(), 1, uint16_t{0});
  shifted_b.insert(shifted_b.begin(), 1, uint16_t{0});
  Dev sa = upload(shifted_a), sb = upload(shifted_b);
  std::vector<uint16_t> shifted_bias(biasb.begin() + off, biasb.begin() + off + dim);
  shifted_bias.insert(shifted_bias.begin(), 1, uint16_t{0});
  Dev sbias = upload(shifted_bias);

  kernels::add_rows_bias_bf16(da.as<uint16_t>() + off, db.as<uint16_t>() + off, dbias.as<uint16_t>() + off, out.as<uint16_t>() + off, rows, dim);
  kernels::add_rows_bias_bf16(sa.as<uint16_t>() + 1, sb.as<uint16_t>() + 1, sbias.as<uint16_t>() + 1, out_s.as<uint16_t>() + 1, rows, dim);
  std::vector<uint16_t> ref(n), control(n);
  for (int64_t i = 0; i < n; ++i) {
    const float bias = L(biasb[off + i % dim]);
    ref[i] = f32_to_bf16((A(i) + B(i)) + bias);
    control[i] = f32_to_bf16(L(f32_to_bf16(A(i) + B(i))) + bias);
  }
  expect("add_rows_bias_bf16" + shape, tail(out, off, n), ref, control);
  expect("add_rows_bias_bf16 = the scalar kernel's" + shape, tail(out, off, n), tail(out_s, 1, n), control);

  // x [rows, dim] + table [dim] (row_len 1)
  kernels::add_broadcast_rows_bf16(da.as<uint16_t>() + off, dbias.as<uint16_t>() + off, out.as<uint16_t>() + off, rows, 1, dim);
  kernels::add_broadcast_rows_bf16(sa.as<uint16_t>() + 1, sbias.as<uint16_t>() + 1, out_s.as<uint16_t>() + 1, rows, 1, dim);
  for (int64_t i = 0; i < n; ++i) {
    ref[i] = f32_to_bf16(A(i) + L(biasb[off + i % dim]));
    control[i] = f32_to_bf16(A(i) + L(biasb[off + (i + 1) % dim]));
  }
  expect("add_broadcast_rows_bf16" + shape, tail(out, off, n), ref, control);
  expect("add_broadcast_rows_bf16 = the scalar kernel's" + shape, tail(out, off, n), tail(out_s, 1, n), control);

  const auto af = to_f32(ab), tf = to_f32(biasb);
  std::vector<float> saf(af.begin() + off, af.begin() + off + n), stf(tf.begin() + off, tf.begin() + off + dim);
  saf.insert(saf.begin(), 1, 0.0f);
  stf.insert(stf.begin(), 1, 0.0f);
  Dev dfa = upload(af), dft = upload(tf), dsa = upload(saf), dst = upload(stf), outf((n + 1) * 4), outf_s((n + 1) * 4);
  kernels::add_broadcast_rows_f32(dfa.as<float>() + off, dft.as<float>() + off, outf.as<float>() + off, rows, 1, dim);
  kernels::add_broadcast_rows_f32(dsa.as<float>() + 1, dst.as<float>() + 1, outf_s.as<float>() + 1, rows, 1, dim);
  std::vector<float> reff(n), controlf(n);
  for (int64_t i = 0; i < n; ++i) {
    reff[i] = af[off + i] + tf[off + i % dim];
    controlf[i] = af[off + i] + tf[off + (i + 1) % dim];
  }
  const auto got = download<float>(outf, n + off), got_s = download<float>(outf_s, n + 1);
  expect("add_broadcast_rows_f32" + shape, std::vector<float>(got.begin() + off, got.end()), reff, controlf);
  expect("add_broadcast_rows_f32 = the scalar kernel's" + shape, std::vector<float>(got.begin() + off, got.end()),
         std::vector<float>(got_s.begin() + 1, got_s.end()), controlf);
}

// ---- a rounded product's bias folded into the next pass (FRT_TRAIN_BIAS_FOLD) ----
// bias_gelu_tanh_bf16 against add_broadcast_rows_bf16 then gelu_tanh_bf16 (and the biased rows against the host's
// bf16(y + b)); add_bias_rows_to_bf16 against the host's bf16(y + b). Controls: the GELU of the
// unbiased product; the bias one element on.
void test_bias_folds(int64_t rows, int64_t dim, int64_t off) {
  const int64_t n = rows * dim;
  const auto yb = random_bf16(n + off, 1.5f), bb = random_bf16(dim + off, 0.5f);
  const std::string shape = " rows=" + std::to_string(rows) + " dim=" + std::to_string(dim) + (off ? " unaligned" : "");
  const auto Y = [&](int64_t i) { return L(yb[off + i]); };
  const auto Bv = [&](int64_t d) { return L(bb[off + d]); };
  std::vector<uint16_t> ref(n), control(n);
  for (int64_t i = 0; i < n; ++i) {
    ref[i] = f32_to_bf16(Y(i) + Bv(i % dim));
    control[i] = f32_to_bf16(Y(i) + Bv((i + 1) % dim));
  }
  {
    Dev x = upload(yb), sep = upload(yb), bias = upload(bb), act((n + off) * 2), act_sep((n + off) * 2), act_plain((n + off) * 2);
    uint16_t* xp = x.as<uint16_t>() + off;
    kernels::bias_gelu_tanh_bf16(xp, bias.as<uint16_t>() + off, act.as<uint16_t>() + off, rows, dim);
    kernels::add_broadcast_rows_bf16(sep.as<uint16_t>() + off, bias.as<uint16_t>() + off, sep.as<uint16_t>() + off, rows, 1, dim);
    kernels::gelu_tanh_bf16(sep.as<uint16_t>() + off, act_sep.as<uint16_t>() + off, n);
    Dev plain = upload(yb);
    kernels::gelu_tanh_bf16(plain.as<uint16_t>() + off, act_plain.as<uint16_t>() + off, n);
    expect("bias_gelu_tanh biased rows" + shape, tail(x, off, n), ref, control);
    expect("bias_gelu_tanh = bias then gelu" + shape, tail(act, off, n), tail(act_sep, off, n), tail(act_plain, off, n));
    Dev x2 = upload(yb);
    kernels::bias_gelu_tanh_bf16(x2.as<uint16_t>() + off, bias.as<uint16_t>() + off, nullptr, rows, dim);
    expect("bias_gelu_tanh bias alone" + shape, tail(x2, off, n), ref, control);
  }
  {  // into every other row block of a sequence twice as long: batch 2, count rows / 2
    const int64_t count = rows / 2, m = 2 * count * dim;
    Dev src = upload(yb), bias = upload(bb), dst((4 * count * dim + off) * 2);
    kernels::add_bias_rows_to_bf16(src.as<uint16_t>() + off, bias.as<uint16_t>() + off, dst.as<uint16_t>() + off, 2, count, dim, count * dim,
                                   2 * count * dim);
    const auto all = tail(dst, off, 4 * count * dim);
    std::vector<uint16_t> got(m), r(m), ctl(m);
    for (int64_t b = 0; b < 2; ++b)
      for (int64_t e = 0; e < count * dim; ++e) {
        got[b * count * dim + e] = all[b * 2 * count * dim + e];
        r[b * count * dim + e] = ref[b * count * dim + e];
        ctl[b * count * dim + e] = control[b * count * dim + e];
      }
    expect("add_bias_rows_to" + shape, got, r, ctl);
  }
}

// ---- several ordered linears in one launch (linear_ordered_list_f32) ----
// Against linear_ordered_f32 with 32 lanes for every linear, and the first two against the host's evaluation of the
// stated sum (lane chains with fmaf, the xor butterfly, then the bias). Control: the one-lane chain.
float host_lanes(const float* x, const float* w, int64_t in, float bias, bool has_bias) {
  float p[32];
  for (int c = 0; c < 32; ++c) {
    float acc = 0.0f;
    for (int64_t k = c; k < in; k += 32) acc = std::fma(x[k], w[k], acc);
    p[c] = acc;
  }
  for (int step = 1; step < 32; step <<= 1) {
    float q[32];
    for (int c = 0; c < 32; ++c) q[c] = p[c] + p[c ^ step];
    std::copy(q, q + 32, p);
  }
  return has_bias ? p[0] + bias : p[0];
}

void test_ordered_list(int count, int64_t rows, int64_t out_features, bool bf16_x, bool with_bias) {
  const int64_t in = 1024;
  std::normal_distribution<float> normal(0.0f, 1.0f);
  std::vector<float> x(rows * in), w(count * out_features * in), b(count * out_features);
  for (auto& v : x) v = bf16_x ? L(f32_to_bf16(normal(rng))) : normal(rng);
  for (auto& v : w) v = 0.03f * normal(rng);
  for (auto& v : b) v = normal(rng);
  std::vector<uint16_t> xb(rows * in);
  for (size_t i = 0; i < x.size(); ++i) xb[i] = f32_to_bf16(x[i]);
  Dev dx = bf16_x ? upload(xb) : upload(x), dw = upload(w), db = upload(b), dout(count * rows * out_features * 4), dref(count * rows * out_features * 4),
      dchain(rows * out_features * 4);
  const DTensor xt{dx.buf.data(), {rows, in}, bf16_x ? DType::BF16 : DType::F32};
  std::vector<const float*> wp(count), bp(count);
  std::vector<float*> op(count);
  for (int l = 0; l < count; ++l) {
    wp[l] = dw.as<float>() + l * out_features * in;
    bp[l] = db.as<float>() + l * out_features;
    op[l] = dout.as<float>() + l * rows * out_features;
    kernels::linear_ordered_f32(xt, wp[l], with_bias ? bp[l] : nullptr, dref.as<float>() + l * rows * out_features, rows, in, out_features, 32);
  }
  kernels::linear_ordered_list_f32(xt, wp.data(), with_bias ? bp.data() : nullptr, op.data(), count, rows, in, out_features);
  kernels::linear_ordered_f32(xt, wp[0], with_bias ? bp[0] : nullptr, dchain.as<float>(), rows, in, out_features, 1);
  const auto got = download<float>(dout, count * rows * out_features), ref = download<float>(dref, count * rows * out_features);
  auto control = got;
  const auto chain = download<float>(dchain, rows * out_features);
  std::copy(chain.begin(), chain.end(), control.begin());
  const std::string shape = " count=" + std::to_string(count) + " rows=" + std::to_string(rows) + " out=" + std::to_string(out_features) +
                            (bf16_x ? " bf16 x" : "") + (with_bias ? "" : " no bias");
  expect("linear_ordered_list = linear_ordered_f32" + shape, got, ref, control);
  const int host_count = std::min(count, 2);
  std::vector<float> host(host_count * rows * out_features), host_got(host.size()), host_ctl(host.size());
  for (int l = 0; l < host_count; ++l)
    for (int64_t r = 0; r < rows; ++r)
      for (int64_t o = 0; o < out_features; ++o) {
        const size_t i = (l * rows + r) * out_features + o;
        host[i] = host_lanes(&x[r * in], &w[(l * out_features + o) * in], in, b[l * out_features + o], with_bias);
        host_got[i] = got[i];
        host_ctl[i] = l == 0 ? chain[r * out_features + o] : host[i] + 1.0f;
      }
  expect("linear_ordered_list = the host's lanes" + shape, host_got, host, host_ctl);
}

// The one-lane chain (linear_ordered_f32 with lanes 1) against the host's fmaf chain; control: the 32-lane sum.
void test_ordered_chain(int64_t rows, int64_t in, int64_t out_features, bool bf16_x) {
  std::normal_distribution<float> normal(0.0f, 1.0f);
  std::vector<float> x(rows * in), w(out_features * in), b(out_features);
  for (auto& v : x) v = bf16_x ? L(f32_to_bf16(normal(rng))) : normal(rng);
  for (auto& v : w) v = 0.2f * normal(rng);
  for (auto& v : b) v = normal(rng);
  std::vector<uint16_t> xb(rows * in);
  for (size_t i = 0; i < x.size(); ++i) xb[i] = f32_to_bf16(x[i]);
  Dev dx = bf16_x ? upload(xb) : upload(x), dw = upload(w), db = upload(b), dout(rows * out_features * 4), dl(rows * out_features * 4);
  const DTensor xt{dx.buf.data(), {rows, in}, bf16_x ? DType::BF16 : DType::F32};
  const bool lanes_ok = in <= 32 * 64;
  kernels::linear_ordered_f32(xt, dw.as<float>(), db.as<float>(), dout.as<float>(), rows, in, out_features, 1);
  if (lanes_ok) kernels::linear_ordered_f32(xt, dw.as<float>(), db.as<float>(), dl.as<float>(), rows, in, out_features, 32);
  std::vector<float> ref(rows * out_features);
  for (int64_t r = 0; r < rows; ++r)
    for (int64_t o = 0; o < out_features; ++o) {
      float acc = 0.0f;
      for (int64_t k = 0; k < in; ++k) acc = std::fma(x[r * in + k], w[o * in + k], acc);
      ref[r * out_features + o] = acc + b[o];
    }
  const std::string shape = " rows=" + std::to_string(rows) + " in=" + std::to_string(in) + " out=" + std::to_string(out_features) + (bf16_x ? " bf16 x" : "");
  expect("linear_ordered_f32 one chain" + shape, download<float>(dout, rows * out_features), ref, download<float>(dl, rows * out_features));
}

// ---- the tree-ordered row sums: a warp a row (many rows) against a block a row ----
// Under FRT_TRAIN_TREE_ROWS=warp a LayerNorm call over at least 4096 rows takes the warp form and one over fewer the block
// form (the RMS sums keep the block form: their check is the rows' independence):
// the rows' sums and statistics of one call over 5000 rows against two calls over 2500. Control: the rows one on.
void test_tree_forms(int64_t dim, int run) {
  const int64_t rows = 5000, half = 2500;
  const auto x = random_bf16(rows * dim, 2.0f);
  Dev dx = upload(x), inv(rows * 4), sums(rows * 8), mean(rows * 4), inv_h(rows * 4), sums_h(rows * 8), mean_h(rows * 4);
  const std::string shape = " dim=" + std::to_string(dim) + " run=" + std::to_string(run);
  const auto shifted = [](std::vector<float> v) {
    std::rotate(v.begin(), v.begin() + 1, v.end());
    return v;
  };
  kernels::row_inv_rms_tree(dx.as<uint16_t>(), inv.as<float>(), 1e-6f, rows, dim, run, sums.as<float>());
  for (int k = 0; k < 2; ++k)
    kernels::row_inv_rms_tree(dx.as<uint16_t>() + k * half * dim, inv_h.as<float>() + k * half, 1e-6f, half, dim, run, sums_h.as<float>() + k * half);
  const auto a = download<float>(sums, rows), b = download<float>(sums_h, rows);
  expect("row_inv_rms_tree sums, 5000 rows = 2 x 2500" + shape, a, b, shifted(b));
  const auto ia = download<float>(inv, rows), ib = download<float>(inv_h, rows);
  expect("row_inv_rms_tree inv, 5000 rows = 2 x 2500" + shape, ia, ib, shifted(ib));
  if (run != 2) return;
  {  // the rows off 4-byte alignment (each element loaded alone) against the aligned rows (a pair a load)
    std::vector<uint16_t> shifted_x(x.size() + 1, 0);
    std::copy(x.begin(), x.end(), shifted_x.begin() + 1);
    Dev dsx = upload(shifted_x), inv_u(rows * 4), mean_u(rows * 4), sums_u(rows * 8);
    kernels::row_inv_rms_tree(dsx.as<uint16_t>() + 1, inv_u.as<float>(), 1e-6f, rows, dim, run, sums_u.as<float>());
    const auto su = download<float>(sums_u, rows);
    expect("row_inv_rms_tree sums, unaligned = aligned" + shape, su, a, shifted(a));
    kernels::row_mean_inv_std_tree(dx.as<uint16_t>(), mean.as<float>(), inv.as<float>(), 1e-6f, rows, dim, sums.as<float>());
    kernels::row_mean_inv_std_tree(dsx.as<uint16_t>() + 1, mean_u.as<float>(), inv_u.as<float>(), 1e-6f, rows, dim, sums_u.as<float>());
    const auto s1 = download<float>(sums, 2 * rows), s2 = download<float>(sums_u, 2 * rows);
    expect("row_mean_inv_std_tree sums, unaligned = aligned" + shape, s2, s1, shifted(s1));
  }
  kernels::row_mean_inv_std_tree(dx.as<uint16_t>(), mean.as<float>(), inv.as<float>(), 1e-6f, rows, dim, sums.as<float>());
  for (int k = 0; k < 2; ++k)
    kernels::row_mean_inv_std_tree(dx.as<uint16_t>() + k * half * dim, mean_h.as<float>() + k * half, inv_h.as<float>() + k * half, 1e-6f, half, dim,
                                   sums_h.as<float>() + 2 * k * half);
  const auto sa = download<float>(sums, 2 * rows), sb = download<float>(sums_h, 2 * rows);
  expect("row_mean_inv_std_tree sums, 5000 rows = 2 x 2500" + shape, sa, sb, shifted(sb));
  const auto ma = download<float>(mean, rows), mb = download<float>(mean_h, rows);
  expect("row_mean_inv_std_tree mean" + shape, ma, mb, shifted(mb));
  const auto va = download<float>(inv, rows), vb = download<float>(inv_h, rows);
  expect("row_mean_inv_std_tree inv" + shape, va, vb, shifted(vb));
}

}  // namespace

int main() {
  for (const char* v : {"FRT_TRAIN_COL_COMBINE", "FRT_TRAIN_NORM_VECTORS", "FRT_TRAIN_ROW_REDUCE", "FRT_TRAIN_ROW_NORM", "FRT_TRAIN_ORDERED_SCHEDULE", "FRT_TRAIN_TREE_ROWS"}) std::printf("%s=%s\n", v, std::getenv(v) ? std::getenv(v) : "(the target's)");
  test_column_sums(1024, 1152);
  test_column_sums(8200, 1000);  // three tiles of chunks, the last part of one; a last block of 8 columns
  test_column_sums(300, 37);
  test_norm_weight_grads(4500, 1152);
  test_norm_weight_grads(3000, 72);
  for (const Shape& sh : {Shape{300, 2048, 0}, Shape{99, 1152, 0}, Shape{48, 1024, 0}, Shape{99, 1152, 1}, Shape{30, 1030, 0}}) {
    test_applies(sh);
    test_input_grads(sh);
  }
  test_row_norms(256, 1152, 0);   // the vision tower's LayerNorm
  test_row_norms(200, 2048, 0);   // the language model's RMS norm
  test_row_norms(64, 1024, 0);    // the action expert's
  test_row_norms(37, 1152, 1);    // off alignment: scalar loads
  test_row_norms(19, 1030, 0);    // a last chunk that is not whole
  test_row_norms(5, 12000, 0);    // rows too long for one block
  test_bias_sums(512, 1152, 0);   // the vector kernels
  test_bias_sums(40, 1024, 0);
  test_bias_sums(512, 1152, 1);   // off alignment: the scalar kernels
  test_bias_sums(33, 1030, 0);    // a width that is not whole vectors
  test_bias_folds(512, 4304, 0);  // SigLIP's fc1 rows: the vector kernels
  test_bias_folds(256, 1152, 0);
  test_bias_folds(64, 1152, 1);   // off alignment: the scalar kernels
  test_bias_folds(30, 1030, 0);
  test_ordered_list(37, 1, 3072, false, true);   // the adaptive norms' dense layers of one evaluation at width 1
  test_ordered_list(37, 10, 3072, false, true);  // a rollout's ten evaluations
  test_ordered_list(3, 77, 3072, false, true);   // rows not a whole number of blocks
  test_ordered_list(2, 33, 1024, true, false);   // bf16 x, no bias
  test_ordered_chain(1600, 32, 1024, false);    // the action projection: the tiled chain
  test_ordered_chain(77, 64, 100, true);
  test_ordered_chain(40, 100, 64, false);       // a row too long for the tile: shared_arith's chain
  test_tree_forms(2048, 2);  // the language model's rows
  test_tree_forms(1152, 2);  // the vision tower's LayerNorm
  test_tree_forms(1030, 2);  // a dimension that is not whole passes of the lanes
  std::printf("%s\n", failures ? "FAILED" : "all passed");
  return failures ? 1 : 0;
}
