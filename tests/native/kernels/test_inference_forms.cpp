// The arithmetic forms of a native inference pipeline (docs/EQUIVALENCE.md, "The arithmetic of a native inference
// pipeline"), each against a host evaluation of its stated arithmetic and with a control that must fail.
// Usage: test_inference_forms
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

#include "core/tensor.h"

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

}  // namespace

int main() {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  test_f64_to_bf16();
  std::printf("%s\n", failures == 0 ? "INFERENCE_FORMS PASS" : "INFERENCE_FORMS FAIL");
  return failures == 0 ? 0 : 1;
}
