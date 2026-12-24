// weights_after_step_f32 against the host's loop over each piece (models/qwen3_5/optimizer.cpp write_back): the codes,
// the values, the counts of changed weights and the fp64 sums in element order, as bits, from no element changed to
// every one, changes scattered and in runs, pieces of every length, and with infs, nans, signed zeros and subnormals.
// The products span many magnitudes, so that another order gives other sums (the control: the pieces summed backward give
// others in nine cases of ten with 1000 changes or more and no huge value; the rest round to the same bits by chance).
// Usage: test_weights_after_step          the checks
//        test_weights_after_step bench    a slice's time by the share of its elements that change
// FRT_TRAIN_LM_AFTER_DENSE is read once a process: run the checks with it at 0 and 1 too.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <vector>

#include "core/cuda_buffer.h"
#include "core/tensor.h"
#include "kernels/kernels.h"

using namespace flashrt_train;

namespace {

int failures = 0;

void check(bool ok, const std::string& what) {
  if (!ok) {
    ++failures;
    std::printf("FAIL %s\n", what.c_str());
  }
}

struct Data {
  std::vector<float> before, after, grad;
};

// `share` of the weights changed by the step (the codes too), alone or in runs of 100 elements; `huge`: values that a sum
// says nothing of its order with (infs, a nan, the largest fp32)
Data data_of(int64_t n, double share, bool runs, bool huge, unsigned seed) {
  std::mt19937 rng(seed);
  std::normal_distribution<float> normal(0.0f, 0.02f);
  std::uniform_real_distribution<float> exponent(-30.0f, 20.0f);
  std::bernoulli_distribution change(share), sign(0.5);
  Data d;
  d.before.resize(static_cast<size_t>(n));
  d.after = d.grad = d.before;
  bool changed = false;
  for (size_t i = 0; i < d.before.size(); ++i) {
    if (!runs || i % 100 == 0) changed = change(rng);
    d.before[i] = normal(rng);
    d.after[i] = changed ? d.before[i] * 1.03f : d.before[i];
    d.grad[i] = std::exp2(exponent(rng)) * (sign(rng) ? 1.0f : -1.0f);
  }
  if (n >= 64) {
    const float inf = std::numeric_limits<float>::infinity(), nan = std::numeric_limits<float>::quiet_NaN(), tiny = std::numeric_limits<float>::denorm_min();
    std::uniform_int_distribution<size_t> at(0, d.before.size() - 1);
    for (const float x : {0.0f, -0.0f, tiny, -tiny, 1e-39f}) {
      d.before[at(rng)] = x;
      d.after[at(rng)] = x;
      d.grad[at(rng)] = x;
    }
    if (huge) {
      d.grad[at(rng)] = 3.4e38f;
      d.after[at(rng)] = inf;
      d.after[at(rng)] = nan;
      d.grad[at(rng)] = -inf;
    }
  }
  return d;
}

bool same_sum(double a, double b) { return (std::isnan(a) && std::isnan(b)) || std::memcmp(&a, &b, 8) == 0; }

struct Out {
  std::vector<uint16_t> halves;
  std::vector<float> values;
  std::vector<double> sums;
  std::vector<int64_t> counts;
};

Out host(const Data& d, bool rounded, int64_t grain, bool backward) {
  const int64_t n = static_cast<int64_t>(d.before.size()), pieces = (n + grain - 1) / grain;
  Out o{std::vector<uint16_t>(static_cast<size_t>(n)), std::vector<float>(static_cast<size_t>(n)), std::vector<double>(static_cast<size_t>(pieces), 0.0),
        std::vector<int64_t>(static_cast<size_t>(pieces), 0)};
  for (int64_t k = 0; k < n; ++k) {
    const size_t i = static_cast<size_t>(backward ? n - 1 - k : k), piece = i / static_cast<size_t>(grain);
    const uint16_t h = f32_to_bf16(d.after[i]);
    const float now = rounded ? bf16_to_f32(h) : d.after[i], was = rounded ? bf16_to_f32(f32_to_bf16(d.before[i])) : d.before[i];
    o.halves[i] = h;
    o.values[i] = now;
    if (now != was) {
      ++o.counts[piece];
      const double product = static_cast<double>(d.grad[i]) * (static_cast<double>(now) - static_cast<double>(was));
      o.sums[piece] += product;
    }
  }
  return o;
}

Out device(const Data& d, bool rounded, int64_t grain, bool with_weights) {
  const size_t n = d.before.size(), pieces = (n + static_cast<size_t>(grain) - 1) / static_cast<size_t>(grain);
  DeviceBuffer before(n * 4), after(n * 4), grad(n * 4), halves(n * 2), values(n * 4), sums(pieces * 8), counts(pieces * 8);
  copy_host_to_device(before.data(), d.before.data(), n * 4);
  copy_host_to_device(after.data(), d.after.data(), n * 4);
  copy_host_to_device(grad.data(), d.grad.data(), n * 4);
  kernels::weights_after_step_f32(static_cast<float*>(before.data()), static_cast<float*>(after.data()), static_cast<float*>(grad.data()),
                                  with_weights ? static_cast<uint16_t*>(halves.data()) : nullptr, with_weights ? static_cast<float*>(values.data()) : nullptr,
                                  static_cast<int64_t>(n), rounded, grain, static_cast<double*>(sums.data()), static_cast<int64_t*>(counts.data()));
  cuda_synchronize();
  Out o{std::vector<uint16_t>(n), std::vector<float>(n), std::vector<double>(pieces), std::vector<int64_t>(pieces)};
  if (with_weights) {
    copy_device_to_host(o.halves.data(), halves.data(), n * 2);
    copy_device_to_host(o.values.data(), values.data(), n * 4);
  }
  copy_device_to_host(o.sums.data(), sums.data(), pieces * 8);
  copy_device_to_host(o.counts.data(), counts.data(), pieces * 8);
  return o;
}

void checks() {
  int cases = 0, telling = 0, order_shows = 0;
  unsigned seed = 1;
  for (const double share : {0.0, 0.001, 0.02, 0.2, 0.5, 0.983, 1.0})
    for (const bool runs : {false, true})
      for (const bool rounded : {false, true})
        for (const auto& [n, grain] : {std::pair<int64_t, int64_t>{1, 4096}, {31, 4096}, {33, 4096}, {1023, 4096}, {1025, 4096}, {4096, 4096}, {4097, 4096},
                                       {100003, 4096}, {100003, 1000}, {300000, int64_t{1} << 17}}) {
          const bool huge = ++seed % 4 == 0;
          const Data d = data_of(n, share, runs, huge, seed);
          const Out want = host(d, rounded, grain, false), back = host(d, rounded, grain, true), got = device(d, rounded, grain, rounded);
          const std::string what = "share " + std::to_string(share) + (runs ? " in runs" : "") + (rounded ? " rounded" : "") + ", " + std::to_string(n) +
                                   " elements, pieces of " + std::to_string(grain);
          bool sums = true, differs = false;
          int64_t changes = 0;
          for (size_t p = 0; p < want.sums.size(); ++p) {
            sums = sums && same_sum(want.sums[p], got.sums[p]);
            differs = differs || !same_sum(want.sums[p], back.sums[p]);
            changes += want.counts[p];
          }
          check(sums, what + ": the sums");
          check(want.counts == got.counts, what + ": the counts");
          if (rounded) {
            check(want.halves == got.halves, what + ": the codes");
            check(std::memcmp(want.values.data(), got.values.data(), want.values.size() * 4) == 0, what + ": the values");
          }
          ++cases;
          if (!huge && changes >= 1000) {
            ++telling;
            order_shows += differs;
          }
        }
  check(telling >= 50 && order_shows * 10 >= telling * 9, "the control: the sums backward are other sums");
  std::printf("%d cases against the host's loop; the control: summed backward %d of %d differ\n", cases, order_shows, telling);
}

void bench() {
  const int64_t grain = int64_t{1} << 22;
  for (const auto& [n, share] : {std::pair<int64_t, double>{int64_t{1} << 25, 0.02}, {4958208, 0.983}, {23592960, 0.983}, {23592960, 1.0}}) {
    const Data d = data_of(n, share, false, false, 5);
    const size_t bytes = static_cast<size_t>(n) * 4;
    DeviceBuffer before(bytes), after(bytes), grad(bytes), halves(bytes / 2), values(bytes), sums(64 * 8), counts(64 * 8);
    copy_host_to_device(before.data(), d.before.data(), bytes);
    copy_host_to_device(after.data(), d.after.data(), bytes);
    copy_host_to_device(grad.data(), d.grad.data(), bytes);
    std::vector<double> ms;
    for (int r = 0; r < 12; ++r) {
      cuda_synchronize();
      const auto t0 = std::chrono::steady_clock::now();
      kernels::weights_after_step_f32(static_cast<float*>(before.data()), static_cast<float*>(after.data()), static_cast<float*>(grad.data()),
                                      static_cast<uint16_t*>(halves.data()), static_cast<float*>(values.data()), n, share < 0.5, grain,
                                      static_cast<double*>(sums.data()), static_cast<int64_t*>(counts.data()));
      cuda_synchronize();
      if (r >= 2) ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    }
    std::sort(ms.begin(), ms.end());
    std::printf("%9lld elements, %5.1f%% changed: median %8.3f ms\n", static_cast<long long>(n), share * 100, ms[ms.size() / 2]);
  }
}

}  // namespace

int main(int argc, char** argv) {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  if (argc > 1 && std::string(argv[1]) == "bench") {
    bench();
    return 0;
  }
  checks();
  std::printf(failures ? "FAILED (%d)\n" : "all ok\n", failures);
  return failures ? 1 : 0;
}
