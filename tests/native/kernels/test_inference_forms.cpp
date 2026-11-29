// The arithmetic forms of a native inference pipeline (docs/EQUIVALENCE.md, "The arithmetic of a native inference
// pipeline"), each against a host evaluation of its stated arithmetic and with a control that must fail.
// Usage: test_inference_forms
#include <algorithm>
#include <cmath>
#include <cstdint>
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
void expect(bool ok, const std::string& what) {
  std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
  if (!ok) ++failures;
}

// The bf16 code nearest to a finite double in the normal range, ties to even, by exact scaling: the eight significant
// bits are the integer nearest to the mantissa scaled by 2^8 (nearbyint rounds ties to even in the default mode).
uint16_t nearest_bf16(double value) {
  if (value == 0.0) return f32_to_bf16(static_cast<float>(value));
  int exponent;
  const double mantissa = std::frexp(value, &exponent);
  return f32_to_bf16(static_cast<float>(std::ldexp(std::nearbyint(std::ldexp(mantissa, 8)), exponent - 8)));
}

// f64_to_bf16 rounds once. Its control is the conversion through fp32, which rounds twice: where the fp32 rounding
// lands on a bf16 tie that the double is not on, it gives the other code.
void test_f64_to_bf16() {
  std::mt19937_64 rng(20261129);
  std::uniform_real_distribution<double> mantissa(1.0, 2.0);
  std::uniform_int_distribution<int> exponent(-30, 30);
  size_t wrong = 0, through_fp32_differs = 0, n = 0;
  const auto check = [&](double v) {
    const uint16_t want = nearest_bf16(v);
    wrong += f64_to_bf16(v) != want;
    through_fp32_differs += f32_to_bf16(static_cast<float>(v)) != want;
    ++n;
  };
  for (int i = 0; i < 2000000; ++i) check(std::ldexp((i & 1) ? -mantissa(rng) : mantissa(rng), exponent(rng)));
  // around the ties: a midpoint of two adjacent codes, and the doubles next to it on either side, at several distances
  for (int i = 0; i < 200000; ++i) {
    const double low = static_cast<double>(bf16_to_f32(f32_to_bf16(static_cast<float>(std::ldexp(mantissa(rng), exponent(rng))))));
    const double high = static_cast<double>(bf16_to_f32(static_cast<uint16_t>(f32_to_bf16(static_cast<float>(low)) + 1)));
    const double mid = 0.5 * (low + high);
    check(mid);
    check(-mid);
    double above = mid, below = mid;
    for (int k = 0; k < 40; ++k) {
      above = std::nextafter(above, high);
      below = std::nextafter(below, low);
      if (k % 7 == 0 || k < 3) {
        check(above);
        check(below);
        check(-above);
      }
    }
  }
  expect(wrong == 0, "f64_to_bf16: the nearest code, ties to even, " + std::to_string(wrong) + " of " + std::to_string(n) + " differ");
  expect(through_fp32_differs > 0, "control: the conversion through fp32 gives another code for " + std::to_string(through_fp32_differs) + " of them");
  // An entry of a rotary table where the two differ: position 799, pair 62 of a 256-wide head.
  const double phase = 799.0 * (1.0 / std::pow(10000.0, 124.0 / 256.0));
  const uint16_t once = f64_to_bf16(std::sin(phase)), twice = f32_to_bf16(static_cast<float>(std::sin(phase)));
  expect(once == nearest_bf16(std::sin(phase)) && once != twice, "a table entry the fp32 path rounds the other way: one rounding " + std::to_string(once) +
                                                                     ", two " + std::to_string(twice));
}

template <typename T>
struct Dev {
  DeviceBuffer buffer;
  size_t count;
  explicit Dev(size_t n) : buffer(std::max<size_t>(n, 1) * sizeof(T)), count(n) {}
  explicit Dev(const std::vector<T>& host) : Dev(host.size()) { copy_host_to_device(buffer.data(), host.data(), host.size() * sizeof(T)); }
  T* ptr() const { return static_cast<T*>(buffer.data()); }
  std::vector<T> download() const {
    std::vector<T> host(count);
    cuda_synchronize();
    copy_device_to_host(host.data(), buffer.data(), count * sizeof(T));
    return host;
  }
};

// Activations of the shape a trained MLP has: most of a normal's mass, a wide tail on both sides, a few exact zeros.
std::vector<uint16_t> activations(size_t n, float scale, uint64_t seed) {
  std::mt19937_64 rng(seed);
  std::normal_distribution<float> normal(0.0f, scale);
  std::uniform_real_distribution<float> uniform(0.0f, 1.0f);
  std::vector<uint16_t> out(n);
  for (auto& v : out) {
    const float pick = uniform(rng);
    const float x = pick < 0.01f ? 0.0f : pick < 0.06f ? 6.0f * normal(rng) : normal(rng);
    v = f32_to_bf16(x);
  }
  return out;
}

int code_distance(uint16_t a, uint16_t b) {
  if (a == b) return 0;
  if ((a >> 15) != (b >> 15)) return (a & 0x7fff) == 0 && (b & 0x7fff) == 0 ? 0 : 1 << 15;
  return std::abs(static_cast<int>(a & 0x7fff) - static_cast<int>(b & 0x7fff));
}

struct Agreement {
  size_t equal = 0, n = 0;
  int worst = 0;
  double share() const { return static_cast<double>(equal) / static_cast<double>(n); }
};
// `slack` (per element, optional): an absolute difference up to it counts as no distance. A gradient that cancels to
// nearly nothing, or a value below the smallest normal, has no meaningful distance in codes.
Agreement agreement(const std::vector<uint16_t>& got, const std::vector<uint16_t>& want, const std::vector<float>* slack = nullptr) {
  Agreement a;
  a.n = got.size();
  for (size_t i = 0; i < got.size(); ++i) {
    int d = code_distance(got[i], want[i]);
    if (d > 1 && slack && std::fabs(bf16_to_f32(got[i]) - bf16_to_f32(want[i])) <= (*slack)[i]) d = 1;
    a.equal += d == 0;
    a.worst = std::max(a.worst, d);
  }
  return a;
}
std::string describe(const Agreement& a) {
  char line[96];
  std::snprintf(line, sizeof(line), "%zu of %zu codes equal (%.4f%%), the farthest %d apart", a.equal, a.n, 100.0 * a.share(), a.worst);
  return line;
}

// fp32 in flush-to-zero mode on the host: a subnormal operand or result is a zero of its sign.
float ftz(float v) { return std::fpclassify(v) == FP_SUBNORMAL ? std::copysign(0.0f, v) : v; }
float mul_ftz(float a, float b) { return ftz(ftz(a) * ftz(b)); }
float add_ftz(float a, float b) { return ftz(ftz(a) + ftz(b)); }
float fma_ftz(float a, float b, float c) { return ftz(std::fma(ftz(a), ftz(b), ftz(c))); }

constexpr float kKappa = 0.044715f, kTwoBeta = 1.5957691216057308f;

// The logistic GeGLU's stated arithmetic with the two operations a host has only its own version of: the exponential
// (the host's libm) and the quotient (rounded to nearest here; the device's is its approximate division, within two
// units in the last place). So the device agrees with this to a code, and bit for bit almost everywhere.
float host_logistic_denominator(float x) { return add_ftz(1.0f, std::exp(mul_ftz(mul_ftz(-kTwoBeta, x), fma_ftz(mul_ftz(kKappa, x), x, 1.0f)))); }
uint16_t host_geglu_logistic(uint16_t gate, uint16_t up) {
  const float x = bf16_to_f32(gate);
  return f32_to_bf16(mul_ftz(ftz(x / host_logistic_denominator(x)), bf16_to_f32(up)));
}

void test_geglu_logistic() {
  const size_t rows = 37, width = 4096, n = rows * width;
  const auto gate = activations(n, 2.0f, 11), up = activations(n, 1.5f, 12);
  std::vector<uint16_t> want(n);
  for (size_t i = 0; i < n; ++i) want[i] = host_geglu_logistic(gate[i], up[i]);
  const Dev<uint16_t> dg(gate), du(up);
  Dev<uint16_t> out(n), tanh_form(n);
  kernels::geglu_logistic_bf16(dg.ptr(), du.ptr(), out.ptr(), static_cast<int64_t>(n));
  const auto got = out.download();
  const Agreement a = agreement(got, want);
  expect(a.worst <= 1 && a.share() > 0.999, "geglu_logistic_bf16 against the host's evaluation: " + describe(a));
  // control: the tanh form rounds the activation before the product; it is the same function and another arithmetic
  kernels::geglu_bf16(dg.ptr(), du.ptr(), tanh_form.ptr(), static_cast<int64_t>(n));
  const Agreement c = agreement(tanh_form.download(), want);
  expect(!(c.worst <= 1 && c.share() > 0.999), "control: the tanh form with two roundings is not it: " + describe(c));

  // the strided rows of one [rows, 2 * width] product (gate | up), and the unaligned element path: the same codes
  std::vector<uint16_t> merged(rows * 2 * width);
  for (size_t r = 0; r < rows; ++r)
    for (size_t k = 0; k < width; ++k) {
      merged[r * 2 * width + k] = gate[r * width + k];
      merged[r * 2 * width + width + k] = up[r * width + k];
    }
  const Dev<uint16_t> dm(merged);
  Dev<uint16_t> rows_out(n), odd_out(n);
  kernels::geglu_logistic_rows_bf16(dm.ptr(), dm.ptr() + width, static_cast<int64_t>(2 * width), rows_out.ptr(), static_cast<int64_t>(width),
                                    static_cast<int64_t>(rows), static_cast<int64_t>(width));
  kernels::geglu_logistic_bf16(dg.ptr() + 1, du.ptr() + 1, odd_out.ptr() + 1, static_cast<int64_t>(n - 1));
  const auto odd = odd_out.download();
  expect(rows_out.download() == got && std::equal(odd.begin() + 1, odd.end(), got.begin() + 1), "the strided rows and the element path give the packed form's codes");

  // Where the arithmetic is the host's bit for bit. A gate of 6 and more: the exponential is below half a unit of 1, the
  // denominator is 1, the quotient the gate itself. And flush-to-zero: a product below the smallest normal is a zero.
  std::vector<uint16_t> big(4096), ups(4096), exact(4096);
  std::mt19937_64 rng(13);
  std::uniform_real_distribution<float> gates(6.0f, 40.0f);
  std::normal_distribution<float> normal(0.0f, 1.5f);
  for (size_t i = 0; i < big.size(); ++i) {
    big[i] = f32_to_bf16(gates(rng));
    ups[i] = f32_to_bf16(normal(rng));
    exact[i] = f32_to_bf16(bf16_to_f32(big[i]) * bf16_to_f32(ups[i]));
  }
  const Dev<uint16_t> dbig(big), dups(ups);
  Dev<uint16_t> big_out(big.size());
  kernels::geglu_logistic_bf16(dbig.ptr(), dups.ptr(), big_out.ptr(), static_cast<int64_t>(big.size()));
  expect(big_out.download() == exact, "gates of 6 and more: bf16(gate * up), bit for bit");
  // gate -10: gelu is about -1.2e-37, a normal; times 0.07 the product is subnormal
  const std::vector<uint16_t> tiny_gate(64, f32_to_bf16(-10.0f)), tiny_up(64, f32_to_bf16(-0.0703125f));
  const float gelu_tiny = -10.0f / host_logistic_denominator(-10.0f);
  const float product = gelu_tiny * bf16_to_f32(tiny_up[0]);
  const Dev<uint16_t> dtg(tiny_gate), dtu(tiny_up);
  Dev<uint16_t> tiny_out(64);
  kernels::geglu_logistic_bf16(dtg.ptr(), dtu.ptr(), tiny_out.ptr(), 64);
  const auto tiny = tiny_out.download();
  expect(std::fpclassify(gelu_tiny) == FP_NORMAL && std::fpclassify(product) == FP_SUBNORMAL && std::all_of(tiny.begin(), tiny.end(), [](uint16_t v) { return (v & 0x7fff) == 0; }),
         "a subnormal product is flushed to zero");
  expect(f32_to_bf16(product) != 0, "control: rounded without the flush it is the code " + std::to_string(f32_to_bf16(product)));
}

// The backward against the derivative in double: grad_up = d gelu(x), grad_gate = (d u) gelu'(x).
void test_geglu_logistic_backward() {
  const size_t n = 1 << 17;
  const auto gate = activations(n, 2.0f, 21), up = activations(n, 1.5f, 22), grad = activations(n, 0.02f, 23);
  std::vector<uint16_t> want_up(n), want_gate(n), wrong_gate(n);
  // fp32's own error where the derivative's two terms cancel (a few units of the larger term); and the forward's gelu
  // where fp32 has none: below the smallest normal it is flushed to zero, and past the exponential's overflow
  // (|x| / FLT_MAX at most) it is zero
  std::vector<float> slack_up(n), slack_gate(n);
  const double beta2 = 2.0 * std::sqrt(2.0 / M_PI), kappa = 0.044715;
  for (size_t i = 0; i < n; ++i) {
    const double x = bf16_to_f32(gate[i]), u = bf16_to_f32(up[i]), d = bf16_to_f32(grad[i]);
    const double s = 1.0 / (1.0 + std::exp(-beta2 * x * (1.0 + kappa * x * x)));
    want_up[i] = f64_to_bf16(d * x * s);
    want_gate[i] = f64_to_bf16(d * u * (s + x * s * (1.0 - s) * beta2 * (1.0 + 3.0 * kappa * x * x)));
    wrong_gate[i] = f64_to_bf16(d * u * (s + x * s * (1.0 - s) * beta2 * (1.0 + kappa * x * x)));  // the slope of another exponent
    slack_up[i] = static_cast<float>(std::fabs(d) * (1.2e-38 + std::fabs(x) * 3e-39) + 2e-45);
    slack_gate[i] = static_cast<float>(std::fabs(d * u) * 1e-6 + 2e-45);
  }
  const Dev<uint16_t> dg(gate), du(up), dd(grad);
  Dev<uint16_t> g_up(n), g_gate(n);
  kernels::geglu_logistic_backward_bf16(dg.ptr(), du.ptr(), dd.ptr(), g_up.ptr(), g_gate.ptr(), static_cast<int64_t>(n));
  const auto got_up = g_up.download(), got_gate = g_gate.download();
  const Agreement a_up = agreement(got_up, want_up, &slack_up), a_gate = agreement(got_gate, want_gate, &slack_gate),
                  c = agreement(got_gate, wrong_gate, &slack_gate);
  expect(a_up.worst <= 1 && a_up.share() > 0.99, "geglu_logistic_backward_bf16, the up's gradient against the derivative in double: " + describe(a_up));
  expect(a_gate.worst <= 1 && a_gate.share() > 0.99, "the gate's gradient: " + describe(a_gate));
  expect(!(c.worst <= 1 && c.share() > 0.99), "control: a derivative with the slope 1 + kappa x^2 is not it: " + describe(c));
  // in place over its inputs, as the step calls it (grad_up over up, grad_gate over gate), and the strided rows
  Dev<uint16_t> ig(gate), iu(up);
  kernels::geglu_logistic_backward_bf16(ig.ptr(), iu.ptr(), dd.ptr(), iu.ptr(), ig.ptr(), static_cast<int64_t>(n));
  const size_t width = 1 << 10, rows = n / width;
  Dev<uint16_t> r_up(n), r_gate(n);
  kernels::geglu_logistic_backward_rows_bf16(dg.ptr(), du.ptr(), static_cast<int64_t>(width), dd.ptr(), static_cast<int64_t>(width), r_up.ptr(), r_gate.ptr(),
                                             static_cast<int64_t>(width), static_cast<int64_t>(rows), static_cast<int64_t>(width));
  expect(iu.download() == got_up && ig.download() == got_gate && r_up.download() == got_up && r_gate.download() == got_gate,
         "in place over its inputs and over strided rows: the same codes");
}

// The gated residual with one rounding against fma(y, gate, x) on the host, bit for bit; the control is the form with
// two roundings, which this is not.
void test_gated_residual_fma() {
  const size_t batch = 3, len = 50, dim = 1024, n = batch * len * dim;
  // a residual stream with massive channels (values in the hundreds), where the two forms part most often
  auto x = activations(n, 3.0f, 31);
  for (size_t i = 0; i < n; i += 97) x[i] = f32_to_bf16(bf16_to_f32(x[i]) * 150.0f);
  const auto y = activations(n, 1.0f, 32), gate = activations(batch * dim, 0.5f, 33);
  std::vector<uint16_t> one(n), two(n);
  for (size_t i = 0; i < n; ++i) {
    const float xv = bf16_to_f32(x[i]), yv = bf16_to_f32(y[i]), g = bf16_to_f32(gate[(i / (len * dim)) * dim + i % dim]);
    one[i] = f32_to_bf16(std::fma(yv, g, xv));
    two[i] = f32_to_bf16(xv + bf16_to_f32(f32_to_bf16(yv * g)));
  }
  const Dev<uint16_t> dx(x), dy(y), dg(gate);
  Dev<uint16_t> out(n), host_form(n);
  kernels::gated_residual_fma_bf16(dx.ptr(), dy.ptr(), dg.ptr(), out.ptr(), static_cast<int64_t>(batch), static_cast<int64_t>(len), static_cast<int64_t>(dim));
  kernels::gated_residual_bf16(dx.ptr(), dy.ptr(), dg.ptr(), host_form.ptr(), static_cast<int64_t>(batch), static_cast<int64_t>(len), static_cast<int64_t>(dim));
  const auto got = out.download(), got_two = host_form.download();
  size_t differ = 0, apart = 0;
  for (size_t i = 0; i < n; ++i) {
    differ += got[i] != one[i];
    apart += got[i] != two[i];
  }
  expect(differ == 0, "gated_residual_fma_bf16 against fma(y, gate, x): " + std::to_string(differ) + " of " + std::to_string(n) + " differ");
  expect(apart > 0 && got_two == two, "control: the form with two roundings is another arithmetic, " + std::to_string(apart) + " codes apart");
}

// (a + b) + bias with one rounding against the host, bit for bit; the control is the sum with the bias rounded into the
// product first (a + bf16(b + bias)), another arithmetic.
void test_add_rows_bias() {
  const size_t rows = 768, dim = 1152, n = rows * dim;
  auto a = activations(n, 3.0f, 41);
  for (size_t i = 0; i < n; i += 53) a[i] = f32_to_bf16(bf16_to_f32(a[i]) * 120.0f);
  const auto b = activations(n, 0.7f, 42), bias = activations(dim, 0.3f, 43);
  std::vector<uint16_t> want(n);
  size_t bias_first = 0;
  for (size_t i = 0; i < n; ++i) {
    const float av = bf16_to_f32(a[i]), bv = bf16_to_f32(b[i]), c = bf16_to_f32(bias[i % dim]);
    want[i] = f32_to_bf16((av + bv) + c);
    bias_first += f32_to_bf16(av + bf16_to_f32(f32_to_bf16(bv + c))) != want[i];
  }
  const Dev<uint16_t> da(a), db(b), dbias(bias);
  Dev<uint16_t> out(n);
  kernels::add_rows_bias_bf16(da.ptr(), db.ptr(), dbias.ptr(), out.ptr(), static_cast<int64_t>(rows), static_cast<int64_t>(dim));
  const auto got = out.download();
  size_t differ = 0;
  for (size_t i = 0; i < n; ++i) differ += got[i] != want[i];
  expect(differ == 0, "add_rows_bias_bf16 against (a + b) + bias: " + std::to_string(differ) + " of " + std::to_string(n) + " differ");
  expect(bias_first > 0, "control: a + bf16(b + bias) is " + std::to_string(bias_first) + " codes apart");
  Dev<uint16_t> in_place(a);
  kernels::add_rows_bias_bf16(in_place.ptr(), db.ptr(), dbias.ptr(), in_place.ptr(), static_cast<int64_t>(rows), static_cast<int64_t>(dim));
  expect(in_place.download() == got, "in place over the stream: the same codes");
}

// ---- the norms' row statistics as a 256-lane tree ---------------------------------------------------------------
float sub_ftz(float a, float b) { return ftz(ftz(a) - ftz(b)); }

// The sum of 256 lanes' partials: within a warp lane i takes lane i + 16, then i + 8, i + 4, i + 2, i + 1 (a lane
// without that neighbour takes itself, and is not read again); the eight warp sums the same way.
float host_tree(const std::vector<float>& lanes) {
  const auto fold = [](std::vector<float> v) {
    for (int step = 16; step > 0; step >>= 1) {
      std::vector<float> next(32);
      for (int i = 0; i < 32; ++i) next[i] = add_ftz(v[i], i + step < 32 ? v[i + step] : v[i]);
      v = next;
    }
    return v[0];
  };
  std::vector<float> warps(32, 0.0f);
  for (int w = 0; w < 8; ++w) warps[w] = fold(std::vector<float>(lanes.begin() + 32 * w, lanes.begin() + 32 * (w + 1)));
  return fold(warps);
}

// A row's sum of squares in that order (runs of `run`), and in the order of fixed 32-element chunks (the control).
float host_squares_tree(const uint16_t* row, size_t dim, size_t run) {
  std::vector<float> lanes(256, 0.0f);
  for (size_t t = 0; t < 256; ++t)
    for (size_t i = t; i < dim / run; i += 256) {
      const float first = bf16_to_f32(row[i * run]);
      float term = mul_ftz(first, first);
      for (size_t k = 1; k < run; ++k) term = fma_ftz(bf16_to_f32(row[i * run + k]), bf16_to_f32(row[i * run + k]), term);
      lanes[t] = add_ftz(lanes[t], term);
    }
  return host_tree(lanes);
}
float host_squares_chunks(const uint16_t* row, size_t dim) {
  float total = 0.0f;
  for (size_t c = 0; c < dim; c += 32) {
    float acc = 0.0f;
    for (size_t i = c; i < std::min(dim, c + 32); ++i) acc = std::fma(bf16_to_f32(row[i]), bf16_to_f32(row[i]), acc);
    total += acc;
  }
  return total;
}

size_t units_apart(float a, float b) {  // units in the last place between two floats of one sign
  int32_t x, y;
  std::memcpy(&x, &a, 4);
  std::memcpy(&y, &b, 4);
  return static_cast<size_t>(std::abs(static_cast<int64_t>(x) - static_cast<int64_t>(y)));
}

void test_row_inv_rms_tree() {
  struct Shape {
    size_t rows, dim, run;
  };
  for (const Shape& sh : {Shape{211, 2048, 2}, Shape{50, 1024, 2}, Shape{50, 1024, 4}}) {
    auto x = activations(sh.rows * sh.dim, 3.0f, 51 + sh.dim + sh.run);
    for (size_t i = 0; i < x.size(); i += 61) x[i] = f32_to_bf16(bf16_to_f32(x[i]) * 90.0f);  // massive channels
    const Dev<uint16_t> dx(x);
    Dev<float> inv(sh.rows), sums(sh.rows);
    const float eps = 1e-6f;
    kernels::row_inv_rms_tree(dx.ptr(), inv.ptr(), eps, static_cast<int64_t>(sh.rows), static_cast<int64_t>(sh.dim), static_cast<int>(sh.run), sums.ptr());
    const auto got_sum = sums.download(), got_inv = inv.download();
    size_t order = 0, chunk_order = 0, far = 0;
    for (size_t r = 0; r < sh.rows; ++r) {
      order += got_sum[r] != host_squares_tree(x.data() + r * sh.dim, sh.dim, sh.run);
      chunk_order += got_sum[r] != host_squares_chunks(x.data() + r * sh.dim, sh.dim);
      const double want = 1.0 / std::sqrt(static_cast<double>(got_sum[r]) / static_cast<double>(sh.dim) + static_cast<double>(eps));
      far += units_apart(got_inv[r], static_cast<float>(want)) > 4;
    }
    const std::string tag = " (dim " + std::to_string(sh.dim) + ", runs of " + std::to_string(sh.run) + ")";
    expect(order == 0, "row_inv_rms_tree: the row sums in the tree's order, bit for bit, " + std::to_string(order) + " of " + std::to_string(sh.rows) + " rows differ" + tag);
    expect(chunk_order > 0, "control: the order of fixed chunks gives another sum for " + std::to_string(chunk_order) + " rows" + tag);
    expect(far == 0, "the approximate reciprocal square root within 4 units of 1 / sqrt(sum / dim + eps): " + std::to_string(far) + " rows beyond" + tag);
    // a row alone is its row in the batch
    Dev<float> alone(1);
    const size_t r = sh.rows / 2;
    kernels::row_inv_rms_tree(dx.ptr() + r * sh.dim, alone.ptr(), eps, 1, static_cast<int64_t>(sh.dim), static_cast<int>(sh.run));
    expect(alone.download()[0] == got_inv[r], "a row alone is the same bits as in the batch" + tag);
  }
}

void test_layer_norm_tree() {
  const size_t rows = 300, dim = 1152;
  auto x = activations(rows * dim, 2.0f, 61);
  for (size_t i = 0; i < x.size(); i += 71) x[i] = f32_to_bf16(bf16_to_f32(x[i]) * 60.0f);
  const auto w = activations(dim, 1.0f, 62), b = activations(dim, 0.5f, 63);
  const Dev<uint16_t> dx(x), dw(w), db(b);
  Dev<float> mean(rows), inv(rows), sums(2 * rows);
  Dev<uint16_t> out(rows * dim);
  const float eps = 1e-6f;
  kernels::row_mean_inv_std_tree(dx.ptr(), mean.ptr(), inv.ptr(), eps, static_cast<int64_t>(rows), static_cast<int64_t>(dim), sums.ptr());
  kernels::layer_norm_fma_from_stats_bf16(dx.ptr(), mean.ptr(), inv.ptr(), dw.ptr(), db.ptr(), out.ptr(), static_cast<int64_t>(rows), static_cast<int64_t>(dim));
  const auto m = mean.download(), iv = inv.download(), sm = sums.download();
  const auto got = out.download();
  size_t sum_order = 0, centered_order = 0, mean_far = 0, inv_far = 0, apply = 0, apply_unfused = 0;
  for (size_t r = 0; r < rows; ++r) {
    const uint16_t* row = x.data() + r * dim;
    std::vector<float> lanes(256, 0.0f), centered(256, 0.0f);
    for (size_t t = 0; t < 256; ++t)
      for (size_t i = t; i < dim / 2; i += 256) {
        lanes[t] = add_ftz(lanes[t], add_ftz(bf16_to_f32(row[2 * i]), bf16_to_f32(row[2 * i + 1])));
        const float d0 = sub_ftz(bf16_to_f32(row[2 * i]), m[r]), d1 = sub_ftz(bf16_to_f32(row[2 * i + 1]), m[r]);   // with the device's mean
        centered[t] = add_ftz(centered[t], fma_ftz(d0, d0, mul_ftz(d1, d1)));
      }
    sum_order += sm[2 * r] != host_tree(lanes);
    centered_order += sm[2 * r + 1] != host_tree(centered);
    mean_far += units_apart(m[r], static_cast<float>(static_cast<double>(sm[2 * r]) / static_cast<double>(dim))) > 4 &&
                std::fabs(static_cast<double>(m[r]) - static_cast<double>(sm[2 * r]) / static_cast<double>(dim)) > 4e-7 * std::fabs(static_cast<double>(sm[2 * r])) / static_cast<double>(dim);
    inv_far += units_apart(iv[r], static_cast<float>(1.0 / std::sqrt(static_cast<double>(sm[2 * r + 1]) / static_cast<double>(dim) + static_cast<double>(eps)))) > 4;
    for (size_t d = 0; d < dim; ++d) {
      const float n = mul_ftz(iv[r], sub_ftz(bf16_to_f32(row[d]), m[r]));
      apply += got[r * dim + d] != f32_to_bf16(fma_ftz(n, bf16_to_f32(w[d]), bf16_to_f32(b[d])));
      apply_unfused += got[r * dim + d] != f32_to_bf16(add_ftz(mul_ftz(n, bf16_to_f32(w[d])), bf16_to_f32(b[d])));
    }
  }
  expect(sum_order == 0 && centered_order == 0, "row_mean_inv_std_tree: the sum and the centered sum of squares in the tree's order, bit for bit (" +
                                                    std::to_string(sum_order) + " and " + std::to_string(centered_order) + " of " + std::to_string(rows) + " rows differ)");
  expect(mean_far == 0 && inv_far == 0, "the approximate reciprocal and reciprocal square root within 4 units of the quotient and the root (" +
                                            std::to_string(mean_far) + " and " + std::to_string(inv_far) + " rows beyond)");
  expect(apply == 0, "layer_norm_fma_from_stats_bf16 against fma(inv * (x - mean), w, b) with those statistics: " + std::to_string(apply) + " of " +
                         std::to_string(rows * dim) + " differ");
  expect(apply_unfused > 0, "control: the product and the sum rounded apart is another arithmetic, " + std::to_string(apply_unfused) + " codes apart");
}

void test_ada_rms_norm_fma() {
  const size_t batch = 3, len = 50, dim = 1024, n = batch * len * dim;
  const auto x = activations(n, 3.0f, 71);
  std::vector<float> mod(batch * 3 * dim);
  std::mt19937_64 rng(72);
  std::normal_distribution<float> normal(0.0f, 0.4f);
  for (auto& v : mod) v = normal(rng);
  const Dev<uint16_t> dx(x);
  const Dev<float> dmod(mod);
  Dev<float> inv(batch * len);
  Dev<uint16_t> out(n), gate(batch * dim);
  kernels::row_inv_rms_tree(dx.ptr(), inv.ptr(), 1e-6f, static_cast<int64_t>(batch * len), static_cast<int64_t>(dim));
  const DTensor modulation{dmod.ptr(), {static_cast<int64_t>(batch), static_cast<int64_t>(3 * dim)}, DType::F32};
  kernels::ada_rms_norm_fma_from_inv_bf16(dx.ptr(), inv.ptr(), modulation, out.ptr(), gate.ptr(), static_cast<int64_t>(batch), static_cast<int64_t>(len),
                                          static_cast<int64_t>(dim));
  const auto iv = inv.download();
  const auto got = out.download(), got_gate = gate.download();
  size_t differ = 0, unfused = 0, gates = 0;
  for (size_t i = 0; i < n; ++i) {
    const size_t r = i / dim, d = i % dim, bb = r / len;
    const float nrm = mul_ftz(bf16_to_f32(x[i]), iv[r]), scale = add_ftz(1.0f, mod[bb * 3 * dim + d]), shift = mod[bb * 3 * dim + dim + d];
    differ += got[i] != f32_to_bf16(fma_ftz(nrm, scale, shift));
    unfused += got[i] != f32_to_bf16(add_ftz(mul_ftz(nrm, scale), shift));
  }
  for (size_t i = 0; i < batch * dim; ++i) gates += got_gate[i] != f32_to_bf16(mod[(i / dim) * 3 * dim + 2 * dim + i % dim]);
  expect(differ == 0 && gates == 0, "ada_rms_norm_fma_from_inv_bf16 against fma(x * inv, 1 + scale, shift) and the gate: " + std::to_string(differ) + " and " +
                                        std::to_string(gates) + " differ");
  expect(unfused > 0, "control: the product and the sum rounded apart is another arithmetic, " + std::to_string(unfused) + " codes apart");
}

// The bf16 patch product's operands with the channel last, and the table and bias added with one rounding.
void test_patch_operands() {
  const size_t batch = 2, channels = 3, size = 28, patch = 14, grid = size / patch, filters = 5, k = channels * patch * patch;
  const auto images = activations(batch * channels * size * size, 0.6f, 81);
  std::vector<float> weight(filters * k);
  std::mt19937_64 rng(82);
  std::normal_distribution<float> normal(0.0f, 0.05f);
  for (auto& v : weight) v = normal(rng);
  const Dev<uint16_t> dimg(images);
  const Dev<float> dw(weight);
  Dev<uint16_t> patches(batch * grid * grid * k), rows(filters * k), first(batch * grid * grid * k);
  kernels::im2col_patches_channels_last_bf16(dimg.ptr(), patches.ptr(), batch, channels, size, patch);
  kernels::conv_weight_channels_last_bf16(dw.ptr(), rows.ptr(), filters, channels, patch);
  kernels::im2col_patches_bf16(dimg.ptr(), first.ptr(), batch, channels, size, patch);
  const auto got_p = patches.download(), got_w = rows.download(), channel_first = first.download();
  size_t wrong_p = 0, wrong_w = 0;
  for (size_t b = 0; b < batch; ++b)
    for (size_t py = 0; py < grid; ++py)
      for (size_t px = 0; px < grid; ++px)
        for (size_t ky = 0; ky < patch; ++ky)
          for (size_t kx = 0; kx < patch; ++kx)
            for (size_t c = 0; c < channels; ++c)
              wrong_p += got_p[((b * grid + py) * grid + px) * k + (ky * patch + kx) * channels + c] !=
                         images[((b * channels + c) * size + py * patch + ky) * size + px * patch + kx];
  for (size_t o = 0; o < filters; ++o)
    for (size_t ky = 0; ky < patch; ++ky)
      for (size_t kx = 0; kx < patch; ++kx)
        for (size_t c = 0; c < channels; ++c)
          wrong_w += got_w[o * k + (ky * patch + kx) * channels + c] != f32_to_bf16(weight[((o * channels + c) * patch + ky) * patch + kx]);
  expect(wrong_p == 0 && wrong_w == 0, "channel-last patches and weight rows: " + std::to_string(wrong_p) + " and " + std::to_string(wrong_w) + " elements differ");
  expect(got_p != channel_first, "control: the channel-first patches are another order");

  const size_t blocks = 4, row_len = 16, dim = 96, n = blocks * row_len * dim;
  auto x = activations(n, 2.0f, 83);
  for (size_t i = 0; i < n; i += 13) x[i] = f32_to_bf16(bf16_to_f32(x[i]) * 200.0f);
  const auto table = activations(row_len * dim, 0.7f, 84), bias = activations(dim, 0.3f, 85);
  const Dev<uint16_t> dx(x), dt(table), db(bias);
  Dev<uint16_t> out(n);
  kernels::add_table_bias_bf16(dx.ptr(), dt.ptr(), db.ptr(), out.ptr(), blocks, row_len, dim);
  const auto got = out.download();
  size_t differ = 0, rounded_first = 0;
  for (size_t i = 0; i < n; ++i) {
    const float xv = bf16_to_f32(x[i]), tv = bf16_to_f32(table[i % (row_len * dim)]), bv = bf16_to_f32(bias[i % dim]);
    differ += got[i] != f32_to_bf16((xv + tv) + bv);
    rounded_first += got[i] != f32_to_bf16(bf16_to_f32(f32_to_bf16(xv + tv)) + bv);
  }
  expect(differ == 0, "add_table_bias_bf16 against (x + table) + bias: " + std::to_string(differ) + " of " + std::to_string(n) + " differ");
  expect(rounded_first > 0, "control: with x + table rounded first it is " + std::to_string(rounded_first) + " codes apart");
}

// linear_ordered_f32 against the host's evaluation, bit for bit: a lane is the chain p = fmaf(x[k], w[k], p) from +0
// over its columns (every column, or k = c, c + 32, ... for lane c of 32); 32 lanes are added pairwise in index order,
// five levels; then the bias. The controls are the other lane count, the single descending chain and the lanes' sum
// with the product and the sum rounded apart, which are other arithmetics. A row alone is the row in a batch (9 rows
// cross the kernel's row groups).
float host_ordered(const float* x, const float* w, size_t in, int lanes, const float* bias, bool fused) {
  volatile float p[32];
  for (int c = 0; c < 32; ++c) p[c] = 0.0f;
  for (size_t k = 0; k < in; ++k) {
    const size_t c = k % static_cast<size_t>(lanes);
    if (fused) {
      p[c] = std::fmaf(x[k], w[k], p[c]);
    } else {
      volatile float product = x[k] * w[k];
      p[c] = p[c] + product;
    }
  }
  for (int width = lanes; width > 1; width /= 2)
    for (int c = 0; c < width / 2; ++c) p[c] = p[2 * c] + p[2 * c + 1];
  volatile float sum = p[0];
  if (bias) sum = sum + *bias;
  return sum;
}

void test_linear_ordered() {
  std::mt19937_64 rng(91);
  std::normal_distribution<float> normal(0.0f, 1.0f);
  struct Shape {
    size_t rows, in, out;
    bool bias, bf16;
    int lanes;
  };
  for (const Shape sh : {Shape{9, 1024, 1024, true, false, 32}, Shape{37, 1024, 3072, true, false, 32}, Shape{50, 1024, 32, true, true, 32},
                         Shape{50, 32, 1024, false, true, 1}, Shape{1, 1024, 3072, true, false, 32}, Shape{5, 1001, 7, true, false, 32},
                         Shape{3, 1024, 16, true, false, 1}}) {
    std::vector<float> x(sh.rows * sh.in), w(sh.out * sh.in), bias(sh.out);
    for (auto& v : x) v = normal(rng);
    for (auto& v : w) v = normal(rng) * 0.03f;
    for (auto& v : bias) v = normal(rng) * 0.1f;
    std::vector<uint16_t> xb(x.size());
    for (size_t i = 0; i < x.size(); ++i) {
      xb[i] = f32_to_bf16(x[i]);
      if (sh.bf16) x[i] = bf16_to_f32(xb[i]);
    }
    const Dev<float> dx(x), dw(w), db(bias);
    const Dev<uint16_t> dxb(xb);
    Dev<float> out(sh.rows * sh.out), alone(sh.out);
    const DTensor xt{sh.bf16 ? static_cast<void*>(dxb.ptr()) : static_cast<void*>(dx.ptr()), {static_cast<int64_t>(sh.rows), static_cast<int64_t>(sh.in)},
                     sh.bf16 ? DType::BF16 : DType::F32};
    kernels::linear_ordered_f32(xt, dw.ptr(), sh.bias ? db.ptr() : nullptr, out.ptr(), sh.rows, sh.in, sh.out, sh.lanes);
    const auto got = out.download();
    size_t differ = 0, other_lanes = 0, descending = 0, unfused = 0;
    std::vector<float> xr(sh.in), wr(sh.in);
    for (size_t r = 0; r < sh.rows; ++r)
      for (size_t o = 0; o < sh.out; ++o) {
        const float* b = sh.bias ? &bias[o] : nullptr;
        const float want = host_ordered(&x[r * sh.in], &w[o * sh.in], sh.in, sh.lanes, b, true);
        const float lanes_other = host_ordered(&x[r * sh.in], &w[o * sh.in], sh.in, sh.lanes == 32 ? 1 : 32, b, true);
        const float apart = host_ordered(&x[r * sh.in], &w[o * sh.in], sh.in, sh.lanes, b, false);
        for (size_t k = 0; k < sh.in; ++k) xr[k] = x[r * sh.in + sh.in - 1 - k], wr[k] = w[o * sh.in + sh.in - 1 - k];
        const float back = host_ordered(xr.data(), wr.data(), sh.in, 1, b, true);
        differ += std::memcmp(&got[r * sh.out + o], &want, 4) != 0;
        other_lanes += std::memcmp(&got[r * sh.out + o], &lanes_other, 4) != 0;
        descending += std::memcmp(&got[r * sh.out + o], &back, 4) != 0;
        unfused += std::memcmp(&got[r * sh.out + o], &apart, 4) != 0;
      }
    const std::string shape = std::to_string(sh.rows) + " x " + std::to_string(sh.in) + " -> " + std::to_string(sh.out) + ", " +
                              std::to_string(sh.lanes) + (sh.lanes == 1 ? " lane" : " lanes") + (sh.bf16 ? ", bf16 x" : ", fp32 x") +
                              (sh.bias ? "" : ", no bias");
    expect(differ == 0, "linear_ordered_f32 against the host's lanes of fma chains (" + shape + "): " + std::to_string(differ) + " of " +
                            std::to_string(sh.rows * sh.out) + " differ");
    expect(other_lanes > 0 && descending > 0, "control: another lane count and the descending chain are other sums (" + std::to_string(other_lanes) +
                                                  " and " + std::to_string(descending) + " elements)");
    if (!sh.bf16) expect(unfused > 0, "control: the product and the sum rounded apart differ for " + std::to_string(unfused) + " elements");
    const size_t r = sh.rows - 1;
    const DTensor one{sh.bf16 ? static_cast<void*>(dxb.ptr() + r * sh.in) : static_cast<void*>(dx.ptr() + r * sh.in), {1, static_cast<int64_t>(sh.in)},
                      sh.bf16 ? DType::BF16 : DType::F32};
    kernels::linear_ordered_f32(one, dw.ptr(), sh.bias ? db.ptr() : nullptr, alone.ptr(), 1, sh.in, sh.out, sh.lanes);
    const auto row = alone.download();
    expect(std::memcmp(row.data(), got.data() + r * sh.out, sh.out * sizeof(float)) == 0, "a row alone is the same bits as in the batch");
  }
}

}  // namespace

int main() {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  test_f64_to_bf16();
  test_geglu_logistic();
  test_geglu_logistic_backward();
  test_gated_residual_fma();
  test_add_rows_bias();
  test_row_inv_rms_tree();
  test_layer_norm_tree();
  test_ada_rms_norm_fma();
  test_patch_operands();
  test_linear_ordered();
  std::printf("%s\n", failures == 0 ? "INFERENCE_FORMS PASS" : "INFERENCE_FORMS FAIL");
  return failures == 0 ? 0 : 1;
}
