// The on-policy update's own arithmetic (kernels/policy_update.cu, rl/value_head): every kernel equals, bit for bit, a
// host evaluation of the arithmetic it states, operation by operation in fp32, signed zeros included; each comparison
// has a control that must differ. Then the critic head's properties: a row's value does not depend on the rows beside
// it, accumulated gradients are the sum of the backwards', a head restored from its state takes the same step.
// GPU, no checkpoint.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "core/cuda_buffer.h"
#include "core/optimizer.h"
#include "core/tensor.h"
#include "kernels/kernels.h"
#include "rl/value_head.h"

using namespace flashrt_train;

namespace {

int failures = 0;
std::mt19937 rng(7);

// One fp32 operation each, never fused with a neighbour.
__attribute__((noinline)) float mul(float a, float b) { return a * b; }
__attribute__((noinline)) float add(float a, float b) { return a + b; }
__attribute__((noinline)) float sub(float a, float b) { return a - b; }
__attribute__((noinline)) float quo(float a, float b) { return a / b; }

struct Dev {
  DeviceBuffer buf;
  explicit Dev(size_t bytes) : buf(std::max<size_t>(bytes, 1)) {}
  template <typename T>
  T* as() { return static_cast<T*>(buf.data()); }
};

template <typename T>
Dev upload(const std::vector<T>& host) {
  Dev d(host.size() * sizeof(T));
  if (!host.empty()) copy_host_to_device(d.buf.data(), host.data(), host.size() * sizeof(T));
  return d;
}

template <typename T>
std::vector<T> download(Dev& d, size_t count) {
  std::vector<T> host(count);
  if (count) copy_device_to_host(host.data(), d.buf.data(), count * sizeof(T));
  return host;
}

template <typename T>
size_t differing(const std::vector<T>& got, const std::vector<T>& ref) {
  size_t n = 0;
  for (size_t i = 0; i < got.size(); ++i) n += std::memcmp(&got[i], &ref[i], sizeof(T)) != 0;
  return n;
}

// `got` must equal `ref` bit for bit, and `control` (the same computation with one input moved) must not.
template <typename T>
void expect(const std::string& what, const std::vector<T>& got, const std::vector<T>& ref, const std::vector<T>* control = nullptr) {
  const size_t bad = differing(got, ref), moved = control ? differing(*control, ref) : 1;
  const bool ok = bad == 0 && moved > 0;
  std::printf("[%s] %-66s %zu of %zu differ", ok ? "PASS" : "FAIL", what.c_str(), bad, got.size());
  if (control) std::printf("; control differs in %zu", moved);
  std::printf("\n");
  if (!ok) ++failures;
}

std::vector<float> normals(size_t n, float scale = 1.0f, float mean = 0.0f) {
  std::normal_distribution<float> normal(mean, scale);
  std::vector<float> out(n);
  for (auto& v : out) v = normal(rng);
  return out;
}

// exp on the device: libm's expf and the device's can differ in the last bit, and the contract is about the operations
// around it.
std::vector<float> device_exp(const std::vector<float>& x) {
  Dev in = upload(x), out(x.size() * sizeof(float));
  kernels::exp_f32(in.as<float>(), out.as<float>(), static_cast<int64_t>(x.size()));
  return download<float>(out, x.size());
}

void test_images() {
  const int64_t batch = 2, h = 16, w = 24;
  std::vector<uint8_t> pixels(static_cast<size_t>(batch * h * w * 3));
  for (size_t i = 0; i < pixels.size(); ++i) pixels[i] = static_cast<uint8_t>(i < 256 ? i : rng() & 255);  // every value once at least
  std::vector<uint16_t> ref(pixels.size());
  const float inverse = 1.0f / 255.0f;
  for (int64_t b = 0; b < batch; ++b)
    for (int64_t c = 0; c < 3; ++c)
      for (int64_t p = 0; p < h * w; ++p)
        ref[(b * 3 + c) * h * w + p] = f32_to_bf16(sub(mul(mul(static_cast<float>(pixels[(b * h * w + p) * 3 + c]), inverse), 2.0f), 1.0f));
  auto run = [&](const std::vector<uint8_t>& px) {
    Dev in = upload(px), out(ref.size() * 2);
    kernels::images_u8_to_bf16(in.as<uint8_t>(), out.as<uint16_t>(), batch, h, w);
    return download<uint16_t>(out, ref.size());
  };
  std::vector<uint8_t> other = pixels;
  for (auto& v : other) v ^= 1;
  const auto control = run(other);
  expect("pixels to the model's images", run(pixels), ref, &control);
}

void test_rows(int64_t width) {
  const int64_t store = 37, n = 11;
  std::vector<uint8_t> src(static_cast<size_t>(store * width)), ref(static_cast<size_t>(n * width));
  for (auto& v : src) v = static_cast<uint8_t>(rng() & 255);
  std::vector<int64_t> rows(static_cast<size_t>(n));
  for (int64_t r = 0; r < n; ++r) rows[r] = (r * 7 + 3) % store;  // distinct
  for (int64_t r = 0; r < n; ++r) std::memcpy(&ref[r * width], &src[rows[r] * width], static_cast<size_t>(width));
  Dev d_src = upload(src), d_rows = upload(rows), d_out(ref.size()), d_back(src.size());
  kernels::gather_rows(d_out.as<void>(), d_src.as<void>(), d_rows.as<int64_t>(), n, width);
  auto got = download<uint8_t>(d_out, ref.size());
  std::vector<int64_t> shifted = rows;
  shifted[0] = (rows[0] + 1) % store == rows[1] ? (rows[0] + 2) % store : (rows[0] + 1) % store;
  Dev d_shifted = upload(shifted), d_other(ref.size());
  kernels::gather_rows(d_other.as<void>(), d_src.as<void>(), d_shifted.as<int64_t>(), n, width);
  const auto control = download<uint8_t>(d_other, ref.size());
  expect("rows gathered by index, " + std::to_string(width) + " bytes a row", got, ref, &control);
  // scattered back into a copy of the store whose picked rows were cleared: the store again
  std::vector<uint8_t> cleared = src;
  for (int64_t r = 0; r < n; ++r) std::memset(&cleared[rows[r] * width], 0, static_cast<size_t>(width));
  copy_host_to_device(d_back.buf.data(), cleared.data(), cleared.size());
  kernels::scatter_rows(d_back.as<void>(), d_out.as<void>(), d_rows.as<int64_t>(), n, width);
  expect("rows scattered back, " + std::to_string(width) + " bytes a row", download<uint8_t>(d_back, src.size()), src, &cleared);
}

// A part of each picked record into rows of another pitch (what a record import does per tensor).
void test_row_spans(int64_t width, int64_t dst_pitch, int64_t src_pitch, int64_t offset) {
  const int64_t store = 23, n = 9;
  std::vector<uint8_t> src(static_cast<size_t>(store * src_pitch)), before(static_cast<size_t>(n * dst_pitch), 0xa5);
  for (auto& v : src) v = static_cast<uint8_t>(rng() & 255);
  std::vector<int64_t> rows(static_cast<size_t>(n));
  for (int64_t r = 0; r < n; ++r) rows[r] = (r * 5 + 2) % store;  // distinct
  std::vector<uint8_t> ref = before;
  for (int64_t r = 0; r < n; ++r) std::memcpy(&ref[r * dst_pitch], &src[rows[r] * src_pitch + offset], static_cast<size_t>(width));
  Dev d_src = upload(src), d_rows = upload(rows), d_out = upload(before);
  kernels::gather_row_spans(d_out.as<void>(), dst_pitch, d_src.as<uint8_t>() + offset, src_pitch, d_rows.as<int64_t>(), n, width);
  std::vector<int64_t> shifted = rows;
  shifted[n - 1] = (rows[n - 1] + 1) % store;
  Dev d_shifted = upload(shifted), d_other = upload(before);
  kernels::gather_row_spans(d_other.as<void>(), dst_pitch, d_src.as<uint8_t>() + offset, src_pitch, d_shifted.as<int64_t>(), n, width);
  const auto control = download<uint8_t>(d_other, ref.size());
  expect("spans of picked rows, " + std::to_string(width) + " of " + std::to_string(src_pitch) + " bytes at " + std::to_string(offset) + " into rows of " +
             std::to_string(dst_pitch),
         download<uint8_t>(d_out, ref.size()), ref, &control);
}

// Token rows into another layout where a mask says so, zeros where it does not; the tokens behind `count` untouched.
void test_tokens_where(int64_t width) {
  const int64_t batch = 3, src_len = 13, dst_len = 17, count = 11;
  std::vector<uint8_t> src(static_cast<size_t>(batch * src_len * width)), before(static_cast<size_t>(batch * dst_len * width), 0xa5);
  for (auto& v : src) v = static_cast<uint8_t>(1 + (rng() % 255));  // never zero: a cleared row shows
  std::vector<uint8_t> valid(static_cast<size_t>(batch * count));
  for (auto& v : valid) v = rng() % 3 != 0;
  valid[0] = 1, valid[1] = 0;
  std::vector<uint8_t> ref = before;
  for (int64_t b = 0; b < batch; ++b) {
    for (int64_t t = 0; t < count; ++t) {
      uint8_t* row = &ref[(b * dst_len + t) * width];
      if (valid[b * count + t]) {
        std::memcpy(row, &src[(b * src_len + t) * width], static_cast<size_t>(width));
      } else {
        std::memset(row, 0, static_cast<size_t>(width));
      }
    }
  }
  Dev d_src = upload(src), d_valid = upload(valid), d_out = upload(before);
  kernels::copy_tokens_where(d_out.as<void>(), dst_len, d_src.as<void>(), src_len, d_valid.as<uint8_t>(), count, width, batch);
  std::vector<uint8_t> flipped = valid;
  flipped[1] = 1;
  Dev d_flipped = upload(flipped), d_other = upload(before);
  kernels::copy_tokens_where(d_other.as<void>(), dst_len, d_src.as<void>(), src_len, d_flipped.as<uint8_t>(), count, width, batch);
  const auto control = download<uint8_t>(d_other, ref.size());
  expect("token rows copied where valid, zeros elsewhere, " + std::to_string(width) + " bytes a row", download<uint8_t>(d_out, ref.size()), ref, &control);
}

struct Store {
  int64_t rows, horizon, dims;
  std::vector<float> x, v, x_next, coef;
};

Store make_store(int64_t rows, int64_t horizon, int64_t dims) {
  Store s{rows, horizon, dims, normals(rows * horizon * dims), normals(rows * horizon * dims), {}, {}};
  const float a[5] = {0.97f, 0.98f, 0.99f, 0.995f, 0.999f}, b[5] = {-0.21f, -0.2f, -0.19f, -0.205f, -0.2f}, sg[5] = {0.31f, 0.22f, 0.17f, 0.11f, 0.05f};
  const std::vector<float> eps = normals(s.x.size());
  s.x_next.resize(s.x.size());
  s.coef.resize(static_cast<size_t>(rows) * 4);
  for (int64_t r = 0; r < rows; ++r) {
    const int k = static_cast<int>(rng() % 5);
    const float base = sub(static_cast<float>(-std::log(static_cast<double>(sg[k]))), static_cast<float>(0.5 * std::log(2.0 * M_PI)));
    const float c[4] = {a[k], b[k], sg[k], base};
    std::copy(c, c + 4, &s.coef[r * 4]);
    for (int64_t e = 0; e < horizon * dims; ++e) {
      const size_t i = static_cast<size_t>(r * horizon * dims + e);
      s.x_next[i] = add(add(mul(a[k], s.x[i]), mul(b[k], s.v[i])), mul(sg[k], eps[i]));
    }
  }
  return s;
}

float host_z(float v, float x, float x_next, const float* c) { return quo(sub(x_next, add(mul(c[0], x), mul(c[1], v))), c[2]); }

// a row's log-probability from the call's v and x (row r of them) and the store's row `stored`
std::vector<float> host_elements(const Store& s, const std::vector<float>& v, const std::vector<float>& x, const std::vector<int64_t>& rows, int64_t horizon,
                                 int64_t dims) {
  std::vector<float> out(rows.size() * static_cast<size_t>(horizon * dims));
  for (size_t r = 0; r < rows.size(); ++r)
    for (int64_t h = 0; h < horizon; ++h)
      for (int64_t d = 0; d < dims; ++d) {
        const size_t at = static_cast<size_t>(h * s.dims + d), stride = static_cast<size_t>(s.horizon * s.dims);
        const float* c = &s.coef[static_cast<size_t>(rows[r]) * 4];
        const float z = host_z(v[r * stride + at], x[r * stride + at], s.x_next[static_cast<size_t>(rows[r]) * stride + at], c);
        out[(r * horizon + h) * dims + d] = sub(c[3], mul(mul(0.5f, z), z));
      }
  return out;
}

std::vector<float> host_pairwise(std::vector<float> e, size_t rows, size_t width) {
  std::vector<float> out(rows);
  for (size_t r = 0; r < rows; ++r) {
    float* row = &e[r * width];
    size_t n = width;
    while (n > 1) {
      const size_t pairs = n / 2;
      for (size_t k = 0; k < pairs; ++k) row[k] = add(row[2 * k], row[2 * k + 1]);
      if (n & 1) row[pairs] = row[n - 1];
      n = pairs + (n & 1);
    }
    out[r] = row[0];
  }
  return out;
}

void test_log_prob(int64_t horizon, int64_t dims) {
  const Store s = make_store(64, 10, 32);
  const int64_t n = 23, width = horizon * dims;
  std::vector<int64_t> rows(static_cast<size_t>(n));
  for (int64_t r = 0; r < n; ++r) rows[r] = (r * 11 + 5) % s.rows;
  const size_t stride = static_cast<size_t>(s.horizon * s.dims);
  std::vector<float> v(static_cast<size_t>(n) * stride), x(v.size());
  for (int64_t r = 0; r < n; ++r) {
    std::copy_n(&s.v[static_cast<size_t>(rows[r]) * stride], stride, &v[r * stride]);
    std::copy_n(&s.x[static_cast<size_t>(rows[r]) * stride], stride, &x[r * stride]);
  }
  const std::vector<float> ref = host_elements(s, v, x, rows, horizon, dims);
  Dev d_v = upload(v), d_x = upload(x), d_next = upload(s.x_next), d_coef = upload(s.coef), d_rows = upload(rows);
  Dev d_out(ref.size() * sizeof(float)), d_joint(static_cast<size_t>(n) * sizeof(float));
  kernels::flow_log_prob_elements_f32(d_v.as<float>(), d_x.as<float>(), d_next.as<float>(), d_coef.as<float>(), d_rows.as<int64_t>(), d_out.as<float>(), n,
                                      s.horizon, s.dims, horizon, dims);
  const auto got = download<float>(d_out, ref.size());
  std::vector<float> moved = v;
  for (auto& e : moved) e = std::nextafter(e, 10.0f);
  Dev d_moved = upload(moved), d_control(ref.size() * sizeof(float));
  kernels::flow_log_prob_elements_f32(d_moved.as<float>(), d_x.as<float>(), d_next.as<float>(), d_coef.as<float>(), d_rows.as<int64_t>(),
                                      d_control.as<float>(), n, s.horizon, s.dims, horizon, dims);
  const auto control = download<float>(d_control, ref.size());
  const std::string part = std::to_string(horizon) + " x " + std::to_string(dims);
  expect("log-probability elements through an index, scored part " + part, got, ref, &control);
  kernels::pairwise_row_sums_f32(d_out.as<float>(), d_joint.as<float>(), n, width);
  std::vector<float> in_order(static_cast<size_t>(n), 0.0f);  // the control: the same elements added one after the other
  for (int64_t r = 0; r < n; ++r)
    for (int64_t e = 0; e < width; ++e) in_order[r] = add(in_order[r], ref[static_cast<size_t>(r * width + e)]);
  const std::vector<float> pairwise = host_pairwise(ref, static_cast<size_t>(n), static_cast<size_t>(width));
  expect("a row's elements added pair by pair, " + part, download<float>(d_joint, static_cast<size_t>(n)), pairwise, width > 3 ? &in_order : nullptr);
}

void test_surrogate(float clip, float scale) {
  const Store s = make_store(96, 10, 32);
  const int64_t n = 64, horizon = 10, dims = 7, width = horizon * dims;
  const size_t stride = static_cast<size_t>(s.horizon * s.dims);
  std::vector<int64_t> rows(static_cast<size_t>(n)), all(static_cast<size_t>(s.rows));
  for (int64_t r = 0; r < n; ++r) rows[r] = (r * 13 + 2) % s.rows;
  for (int64_t r = 0; r < s.rows; ++r) all[r] = r;
  // the rollout's log-probabilities of the whole store; the update's velocity is the rollout's on a third of the
  // call's rows (a ratio of exactly 1), moved a little or a lot on the others
  const std::vector<float> old = host_pairwise(host_elements(s, s.v, s.x, all, horizon, dims), static_cast<size_t>(s.rows), static_cast<size_t>(width));
  std::vector<float> v(static_cast<size_t>(n) * stride), x(v.size());
  const std::vector<float> noise = normals(v.size());
  for (int64_t r = 0; r < n; ++r) {
    const float shift = r % 3 == 0 ? 0.0f : (r % 3 == 1 ? 3e-2f : 1.5e-1f);
    for (size_t e = 0; e < stride; ++e) {
      v[r * stride + e] = add(s.v[static_cast<size_t>(rows[r]) * stride + e], mul(shift, noise[r * stride + e]));
      x[r * stride + e] = s.x[static_cast<size_t>(rows[r]) * stride + e];
    }
  }
  std::vector<float> advantage = normals(static_cast<size_t>(s.rows)), weight(static_cast<size_t>(s.rows));
  for (int64_t r = 0; r < s.rows; ++r) {
    weight[r] = 0.5f + static_cast<float>(rng() % 1000) / 133.0f;
    if (r % 9 == 4) advantage[r] = 0.0f;
    if (r % 17 == 6) advantage[r] = -0.0f;
    if (r % 19 == 7) weight[r] = 0.0f;
  }
  // host: the stated arithmetic
  const std::vector<float> logp = host_pairwise(host_elements(s, v, x, rows, horizon, dims), static_cast<size_t>(n), static_cast<size_t>(width));
  std::vector<float> difference(static_cast<size_t>(n));
  for (int64_t r = 0; r < n; ++r) difference[r] = sub(logp[r], old[static_cast<size_t>(rows[r])]);
  const std::vector<float> ratio = device_exp(difference);
  const float lo = static_cast<float>(1.0 - static_cast<double>(clip)), hi = static_cast<float>(1.0 + static_cast<double>(clip));
  auto host = [&](float sc, std::vector<float>& cot, std::vector<float>& stats, int& ties, int& sides) {
    cot.assign(v.size(), 0.0f);
    stats.assign(static_cast<size_t>(n) * 3, 0.0f);
    ties = sides = 0;
    for (int64_t r = 0; r < n; ++r) {
      const size_t st = static_cast<size_t>(rows[r]);
      const float minus_adv = -advantage[st], w = weight[st];
      const float held = std::min(std::max(ratio[r], lo), hi);
      const float unclipped = mul(minus_adv, ratio[r]), clipped = mul(minus_adv, held);
      stats[r * 3] = mul(std::max(unclipped, clipped), w);
      stats[r * 3 + 1] = unclipped < clipped ? 1.0f : 0.0f;
      stats[r * 3 + 2] = sub(old[st], logp[r]);
      ties += unclipped == clipped;
      sides += unclipped < clipped;
      const float g = mul(sc, w), half = mul(g, 0.5f);
      const float g_unclipped = unclipped == clipped ? half : (unclipped < clipped ? 0.0f : g);
      const float g_clipped = unclipped == clipped ? half : (unclipped > clipped ? 0.0f : g);
      const float through = (ratio[r] >= lo && ratio[r] <= hi) ? mul(g_clipped, minus_adv) : 0.0f;
      const float g_logp = mul(add(mul(g_unclipped, minus_adv), through), ratio[r]);
      const float* c = &s.coef[st * 4];
      for (int64_t h = 0; h < s.horizon; ++h)
        for (int64_t d = 0; d < s.dims; ++d) {
          const size_t at = static_cast<size_t>(h * s.dims + d);
          const float z = host_z(v[r * stride + at], x[r * stride + at], s.x_next[st * stride + at], c);
          const float g_element = (h < horizon && d < dims) ? add(g_logp, 0.0f) : 0.0f;
          const float g_square = -g_element;
          const float g_z = add(mul(g_square, mul(0.5f, z)), mul(mul(g_square, z), 0.5f));
          cot[r * stride + at] = mul(-quo(g_z, c[2]), c[1]);
        }
    }
  };
  std::vector<float> ref, ref_stats, moved, moved_stats;
  int ties = 0, sides = 0, unused = 0;
  host(scale, ref, ref_stats, ties, sides);
  host(std::nextafter(scale, 1.0f), moved, moved_stats, unused, unused);
  Dev d_v = upload(v), d_x = upload(x), d_next = upload(s.x_next), d_coef = upload(s.coef), d_rows = upload(rows), d_old = upload(old);
  Dev d_adv = upload(advantage), d_w = upload(weight), d_el(static_cast<size_t>(n * width) * sizeof(float)), d_logp(static_cast<size_t>(n) * sizeof(float));
  Dev d_g(static_cast<size_t>(n) * sizeof(float)), d_stats(static_cast<size_t>(n) * 3 * sizeof(float)), d_cot(v.size() * sizeof(float));
  kernels::flow_log_prob_elements_f32(d_v.as<float>(), d_x.as<float>(), d_next.as<float>(), d_coef.as<float>(), d_rows.as<int64_t>(), d_el.as<float>(), n,
                                      s.horizon, s.dims, horizon, dims);
  kernels::pairwise_row_sums_f32(d_el.as<float>(), d_logp.as<float>(), n, width);
  kernels::ppo_surrogate_f32(d_logp.as<float>(), d_old.as<float>(), d_adv.as<float>(), d_w.as<float>(), d_rows.as<int64_t>(), lo, hi, scale, d_g.as<float>(),
                             d_stats.as<float>(), n);
  kernels::flow_log_prob_backward_f32(d_v.as<float>(), d_x.as<float>(), d_next.as<float>(), d_coef.as<float>(), d_rows.as<int64_t>(), d_g.as<float>(),
                                      d_cot.as<float>(), n, s.horizon, s.dims, horizon, dims);
  char what[160];
  std::snprintf(what, sizeof(what), "surrogate gradient at v, clip %.2f (%d ties, %d clipped of %d)", clip, ties, sides, static_cast<int>(n));
  expect(what, download<float>(d_cot, v.size()), ref, &moved);
  expect("  its per-decision readings (loss, clipped, old - new)", download<float>(d_stats, ref_stats.size()), ref_stats);
}

float host_huber(float e, float delta, float half_delta) { return std::fabs(e) < delta ? mul(mul(0.5f, e), e) : mul(delta, sub(std::fabs(e), half_delta)); }
float host_huber_backward(float g, float e, float delta) {
  const bool inside = std::fabs(e) < delta;
  const float g_square = inside ? g : 0.0f, g_linear = inside ? 0.0f : g;
  const float sign = e > 0.0f ? 1.0f : (e < 0.0f ? -1.0f : 0.0f);
  return add(add(mul(g_square, mul(0.5f, e)), mul(mul(g_square, e), 0.5f)), mul(mul(g_linear, delta), sign));
}

void test_value_loss(float clip, float delta, float scale) {
  const int64_t n = 96;
  std::vector<float> value = normals(n, 2.0f), old = value, returns = normals(n, 6.0f), weight(n);
  const std::vector<float> drift = normals(n, 0.3f);
  for (int64_t r = 0; r < n; ++r) {
    if (r % 6 != 0) old[r] = add(value[r], drift[r]);  // a sixth did not move: the two branches tie
    if (r % 8 == 3) returns[r] = value[r];              // no error
    weight[r] = 0.5f + static_cast<float>(rng() % 1000) / 133.0f;
  }
  auto host = [&](float sc, std::vector<float>& g_value, std::vector<float>& stats) {
    g_value.resize(n);
    stats.resize(n);
    for (int64_t r = 0; r < n; ++r) {
      const float moved = sub(value[r], old[r]);
      const float held = add(old[r], std::min(std::max(moved, -clip), clip));
      const float e_free = sub(returns[r], value[r]), e_held = sub(returns[r], held);
      const float free_loss = host_huber(e_free, delta, 0.5f * delta), held_loss = host_huber(e_held, delta, 0.5f * delta);
      stats[r] = mul(std::max(free_loss, held_loss), weight[r]);
      const float g = mul(sc, weight[r]), half = mul(g, 0.5f);
      const float g_free = free_loss == held_loss ? half : (free_loss < held_loss ? 0.0f : g);
      const float g_held = free_loss == held_loss ? half : (free_loss > held_loss ? 0.0f : g);
      const float to_held = -host_huber_backward(g_held, e_held, delta);
      g_value[r] = add(-host_huber_backward(g_free, e_free, delta), (moved >= -clip && moved <= clip) ? to_held : 0.0f);
    }
  };
  std::vector<float> ref, ref_stats, moved, moved_stats;
  host(scale, ref, ref_stats);
  host(std::nextafter(scale, 1.0f), moved, moved_stats);
  Dev d_value = upload(value), d_old = upload(old), d_ret = upload(returns), d_w = upload(weight), d_g(n * sizeof(float)), d_stats(n * sizeof(float));
  kernels::clipped_huber_f32(d_value.as<float>(), d_old.as<float>(), d_ret.as<float>(), d_w.as<float>(), nullptr, clip, delta, 0.5f * delta, scale,
                             d_g.as<float>(), d_stats.as<float>(), n);
  char what[160];
  std::snprintf(what, sizeof(what), "value loss gradient at the value, clip %.2f, delta %.1f", clip, delta);
  expect(what, download<float>(d_g, n), ref, &moved);
  expect("  its per-decision loss", download<float>(d_stats, n), ref_stats);
}

std::vector<float> head_init(const std::vector<int64_t>& widths) {
  std::vector<float> init;
  for (size_t l = 0; l + 1 < widths.size(); ++l) {
    const std::vector<float> w = normals(static_cast<size_t>(widths[l] * widths[l + 1]), 1.0f / std::sqrt(static_cast<float>(widths[l])));
    const std::vector<float> b = normals(static_cast<size_t>(widths[l + 1]), 0.1f);
    init.insert(init.end(), w.begin(), w.end());
    init.insert(init.end(), b.begin(), b.end());
  }
  return init;
}

std::vector<float> head_state(rl::ValueHead& head, int which) {
  std::vector<float> out;
  for (int64_t t = 0; t < head.tensors(); ++t) {
    std::vector<float> tensor(static_cast<size_t>(head.tensor_floats(t)));
    head.read(which, t, tensor.data());
    out.insert(out.end(), tensor.begin(), tensor.end());
  }
  return out;
}

void test_value_head() {
  const int64_t dim = 384, rows = 300;
  const std::vector<int64_t> hidden = {256, 128}, widths = {dim, 256, 128, 1};
  const std::vector<float> init = head_init(widths);
  AdamWConfig config;
  config.beta1 = 0.9;
  config.beta2 = 0.95;
  config.eps = 1e-8;
  config.weight_decay = 0.01;
  config.max_grad_norm = 1.0;
  const std::vector<float> features = normals(static_cast<size_t>(rows * dim), 0.5f);
  Dev d_feat = upload(features), d_values(rows * sizeof(float));
  rl::ValueHead head(dim, hidden, init.data(), config);
  head.values(d_feat.as<float>(), nullptr, rows, d_values.as<float>());
  const std::vector<float> whole = download<float>(d_values, rows);

  // a row's value does not depend on its company: alone, in a short batch, through an index in another order
  std::vector<float> alone(40), shorter(40);
  Dev d_one(sizeof(float)), d_short(40 * sizeof(float));
  for (int64_t r = 0; r < 40; ++r) {
    head.values(d_feat.as<float>() + r * dim, nullptr, 1, d_one.as<float>());
    alone[r] = download<float>(d_one, 1)[0];
  }
  head.values(d_feat.as<float>(), nullptr, 40, d_short.as<float>());
  shorter = download<float>(d_short, 40);
  std::vector<int64_t> order(static_cast<size_t>(rows));
  for (int64_t r = 0; r < rows; ++r) order[r] = (r * 131 + 17) % rows;
  Dev d_order = upload(order), d_picked(rows * sizeof(float));
  head.values(d_feat.as<float>(), d_order.as<int64_t>(), rows, d_picked.as<float>());
  const std::vector<float> picked = download<float>(d_picked, rows);
  std::vector<float> want_picked(static_cast<size_t>(rows));
  for (int64_t r = 0; r < rows; ++r) want_picked[r] = whole[static_cast<size_t>(order[r])];
  const std::vector<float> first(whole.begin(), whole.begin() + 40);
  expect("critic: a row's value alone against the row among 300", alone, first);
  expect("critic: 40 rows against the same rows among 300", shorter, first);
  expect("critic: rows through an index against the rows in place", picked, want_picked, &whole);

  // gradients accumulate as sums: two micro-batches accumulated against each one's gradient formed on its own
  const std::vector<float> returns = normals(rows, 1.0f), weight(static_cast<size_t>(rows), 1.5f);
  Dev d_old = upload(whole), d_ret = upload(returns), d_w = upload(weight), d_stats(rows * sizeof(float));
  auto backward = [&](rl::ValueHead& h, int64_t lo, int64_t n) {
    h.backward(d_feat.as<float>() + lo * dim, d_old.as<float>() + lo, d_ret.as<float>() + lo, d_w.as<float>() + lo, nullptr, n, 0.2f, 10.0f, 1.0f / 128.0f,
               d_stats.as<float>());
  };
  head.zero_gradients();
  backward(head, 0, 64);
  const std::vector<float> g_a = head_state(head, 3);
  head.zero_gradients();
  backward(head, 64, 64);
  const std::vector<float> g_b = head_state(head, 3);
  head.zero_gradients();
  backward(head, 0, 64);
  backward(head, 64, 64);
  const std::vector<float> g_ab = head_state(head, 3);
  std::vector<float> sum(g_a.size());
  for (size_t i = 0; i < sum.size(); ++i) sum[i] = add(g_a[i], g_b[i]);
  expect("critic: accumulated gradients are the two backwards' sum", g_ab, sum, &g_a);

  // a head restored from another's state takes the same step
  const float norm = head.step(1e-3);
  rl::ValueHead resumed(dim, hidden, head_init(widths).data(), config);  // other initial values: everything comes from the state
  for (int which = 0; which < 3; ++which)
    for (int64_t t = 0; t < head.tensors(); ++t) {
      std::vector<float> tensor(static_cast<size_t>(head.tensor_floats(t)));
      head.read(which, t, tensor.data());
      resumed.write(which, t, tensor.data());
    }
  resumed.set_steps(head.steps());
  const std::vector<float> before = head_state(head, 0);
  for (rl::ValueHead* h : {&head, &resumed}) {
    h->zero_gradients();
    backward(*h, 128, 64);
    backward(*h, 192, 64);
    h->step(1e-3);
  }
  expect("critic: a head restored from its state takes the same step", head_state(resumed, 0), head_state(head, 0), &before);
  expect("critic: and holds the same moments", head_state(resumed, 2), head_state(head, 2));
  std::printf("       critic: gradient norm of the first step %.6f, %lld steps taken\n", norm, static_cast<long long>(head.steps()));
}

}  // namespace

int main() {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  test_images();
  for (int64_t width : {1, 4, 6, 16, 6400, 6404}) test_rows(width);
  test_row_spans(6400, 6400, 16000, 3200);  // 16-byte words
  test_row_spans(6400, 6416, 16000, 3200);
  test_row_spans(644, 644, 1604, 320);      // 4-byte words
  test_row_spans(6400, 6400, 16000, 3202);  // a source that is not aligned: bytes
  test_row_spans(7, 9, 31, 5);
  for (int64_t width : {512, 6}) test_tokens_where(width);
  test_log_prob(10, 7);
  test_log_prob(10, 32);
  test_log_prob(1, 1);
  test_log_prob(3, 5);
  test_surrogate(0.2f, 1.0f / 256.0f);
  test_surrogate(0.1f, 2.0f * (1.0f / 96.0f));
  test_value_loss(0.2f, 10.0f, 1.0f / 256.0f);
  test_value_loss(0.05f, 1.0f, 1.0f / 96.0f);
  test_value_head();
  cuda_synchronize();
  std::printf("policy update %s (%d failures)\n", failures == 0 ? "OK" : "FAILED", failures);
  return failures == 0 ? 0 : 1;
}
