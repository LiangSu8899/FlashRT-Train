// The linear that only reads its weights (kernels/stream_linear.cu): accuracy against an fp64 reference, the
// bit-level property it claims, and timing against the GEMM a decoder pins.
//   test_stream_linear                                              the checks
//   test_stream_linear bench <in> <out> [segments=1] [reps=15]      ms and weight bytes per second by row count,
//                                                                    next to cuBLASLt's algorithm of 64 reference rows
// Bit-level checks (outputs compared as codes):
//   rows     a row alone == the row in a call of 2, 17, 33 and 70 rows, wherever it sits (the 16-, 32- and 64-row
//            passes and a call of two passes);
//   output   the bf16 output == the fp32 output rounded;
// for one and several segments, an `out` that is not a multiple of the slab, and an `in` of a few steps.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <string>
#include <vector>

#include "core/blas.h"
#include "core/cuda_buffer.h"
#include "kernels/kernels.h"

using namespace flashrt_train;

namespace {

int failures = 0;
uint64_t codes = 1469598103934665603ull;  // of every output the checks read back: the same under any shape of the work
void expect(bool ok, const std::string& what) {
  std::printf("%s  %s\n", ok ? "ok  " : "FAIL", what.c_str());
  if (!ok) ++failures;
}

uint16_t to_bf16(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  u += 0x7fffu + ((u >> 16) & 1u);
  return static_cast<uint16_t>(u >> 16);
}
float from_bf16(uint16_t b) {
  const uint32_t u = static_cast<uint32_t>(b) << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}

std::vector<uint16_t> random_bf16(size_t n, std::mt19937& rng, float scale) {
  std::normal_distribution<float> normal(0.0f, scale);
  std::vector<uint16_t> v(n);
  for (auto& x : v) x = to_bf16(normal(rng));
  return v;
}

DeviceBuffer upload(const std::vector<uint16_t>& v) {
  DeviceBuffer d(v.size() * 2);
  copy_host_to_device(d.data(), v.data(), v.size() * 2);
  return d;
}

template <typename T>
std::vector<T> run(const DeviceBuffer& x, const DeviceBuffer& w, int64_t rows, int64_t in, int64_t out, int64_t segments) {
  const bool f32 = sizeof(T) == 4;
  DeviceBuffer y(static_cast<size_t>(rows * out) * sizeof(T));
  kernels::stream_linear_bf16(static_cast<const uint16_t*>(x.data()), static_cast<const uint16_t*>(w.data()), y.data(), rows, in, out, segments, f32);
  cuda_synchronize();
  std::vector<T> host(static_cast<size_t>(rows * out));
  copy_device_to_host(host.data(), y.data(), host.size() * sizeof(T));
  const uint8_t* bytes = reinterpret_cast<const uint8_t*>(host.data());
  for (size_t i = 0; i < host.size() * sizeof(T); ++i) codes = (codes ^ bytes[i]) * 1099511628211ull;
  return host;
}

void checks() {
  std::mt19937 rng(3);
  struct Case {
    int64_t in, out, segments;
  };
  for (const Case c : {Case{320, 77, 1}, Case{320, 77, 5}, Case{2048, 300, 1}, Case{2048, 300, 4}, Case{64, 9, 2}}) {
    const int64_t rows = 70;
    const std::string tag = " [in " + std::to_string(c.in) + ", out " + std::to_string(c.out) + ", segments " + std::to_string(c.segments) + "]";
    const std::vector<uint16_t> xh = random_bf16(static_cast<size_t>(rows * c.in), rng, 1.0f), wh = random_bf16(static_cast<size_t>(c.out * c.in), rng, 0.05f);
    const DeviceBuffer x = upload(xh), w = upload(wh);
    const std::vector<uint16_t> all = run<uint16_t>(x, w, rows, c.in, c.out, c.segments);
    const std::vector<float> all32 = run<float>(x, w, rows, c.in, c.out, c.segments);

    double num = 0.0, den = 0.0;
    for (int64_t r = 0; r < rows; ++r)
      for (int64_t n = 0; n < c.out; ++n) {
        double want = 0.0;
        for (int64_t k = 0; k < c.in; ++k) want += static_cast<double>(from_bf16(xh[static_cast<size_t>(r * c.in + k)])) * from_bf16(wh[static_cast<size_t>(n * c.in + k)]);
        const double got = all32[static_cast<size_t>(r * c.out + n)];
        num += (got - want) * (got - want);
        den += want * want;
      }
    char buf[160];
    std::snprintf(buf, sizeof buf, "accuracy: the fp32 sums against fp64, rel-L2 %.2e (bound 1e-5)", std::sqrt(num / den));
    expect(std::sqrt(num / den) < 1e-5, buf + tag);

    size_t diff = 0;
    for (size_t i = 0; i < all.size(); ++i) diff += all[i] != to_bf16(all32[i]);
    expect(diff == 0, "output: bf16 == the fp32 sums rounded (" + std::to_string(diff) + " differ)" + tag);

    // a row alone, and in calls of other sizes that start elsewhere (the sizes take the kernel's three layouts:
    // up to 16 rows, 17 to 32, more)
    diff = 0;
    size_t compared = 0;
    for (const int64_t count : {int64_t{1}, int64_t{2}, int64_t{17}, int64_t{33}}) {
      for (int64_t first = 0; first + count <= rows; first += (count == 1 ? 1 : 13)) {
        DeviceBuffer part(static_cast<size_t>(count * c.in) * 2);
        copy_host_to_device(part.data(), xh.data() + first * c.in, part.nbytes());
        const std::vector<uint16_t> got = run<uint16_t>(part, w, count, c.in, c.out, c.segments);
        for (size_t i = 0; i < got.size(); ++i) diff += got[i] != all[static_cast<size_t>(first * c.out) + i];
        compared += got.size();
      }
    }
    expect(diff == 0, "rows: alone and in calls of 2, 17, 33 rows == in the call of 70 (" + std::to_string(diff) + " of " + std::to_string(compared) + " codes differ)" + tag);
  }
}

double median_ms(const std::function<void()>& f, int reps) {
  std::vector<double> ms;
  f();
  cuda_synchronize();
  for (int i = 0; i < reps; ++i) {
    const auto t0 = std::chrono::steady_clock::now();
    f();
    cuda_synchronize();
    ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
  }
  std::sort(ms.begin(), ms.end());
  return ms[ms.size() / 2];
}

void bench(int64_t in, int64_t out, int64_t segments, int reps) {
  std::mt19937 rng(9);
  const int64_t max_rows = 1024;
  const DeviceBuffer x = upload(random_bf16(static_cast<size_t>(max_rows * in), rng, 1.0f));
  // the weights: random values, the same megabyte repeated (timing only)
  std::vector<uint16_t> wh(static_cast<size_t>(out * in));
  const std::vector<uint16_t> piece = random_bf16(1u << 19, rng, 0.05f);
  for (size_t i = 0; i < wh.size(); ++i) wh[i] = piece[i & ((1u << 19) - 1)];
  const DeviceBuffer w = upload(wh);
  DeviceBuffer y(static_cast<size_t>(max_rows * out) * 4), y2(static_cast<size_t>(max_rows * out) * 4);
  Blas blas;
  blas.set_invariant(true, 64, Blas::kReferenceBatch);
  blas.set_reference_width(0);
  const double gigabytes = static_cast<double>(in * out) * 2 / 1e9;
  std::printf("in %lld, out %lld (%.1f MB of weights), segments %lld\n%6s %12s %10s %14s %10s %8s\n", static_cast<long long>(in), static_cast<long long>(out), gigabytes * 1e3,
              static_cast<long long>(segments), "rows", "stream ms", "GB/s", "cuBLASLt ms", "GB/s", "ratio");
  for (const int64_t rows : {1, 4, 8, 12, 16, 20, 24, 32, 48, 64, 128, 256, 512, 1024}) {
    const double a = median_ms([&] { kernels::stream_linear_bf16(static_cast<const uint16_t*>(x.data()), static_cast<const uint16_t*>(w.data()), y.data(), rows, in, out, segments, false); }, reps);
    const double b = median_ms([&] { blas.linear_bf16(x.data(), w.data(), nullptr, y2.data(), rows, in, out); }, reps);
    std::printf("%6lld %12.3f %10.0f %14.3f %10.0f %8.2f\n", static_cast<long long>(rows), a, gigabytes / (a * 1e-3), b, gigabytes / (b * 1e-3), b / a);
  }
}

}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc > 1 && std::string(argv[1]) == "bench") {
      if (argc < 4) {
        std::fprintf(stderr, "usage: %s bench <in> <out> [segments=1] [reps=15]\n", argv[0]);
        return 2;
      }
      bench(std::atoll(argv[2]), std::atoll(argv[3]), argc > 4 ? std::atoll(argv[4]) : 1, argc > 5 ? std::atoi(argv[5]) : 15);
      return 0;
    }
    checks();
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 2;
  }
  std::printf("codes of the outputs: %016llx\n", static_cast<unsigned long long>(codes));
  std::printf(failures ? "%d FAILED\n" : "all ok\n", failures);
  return failures ? 1 : 0;
}
