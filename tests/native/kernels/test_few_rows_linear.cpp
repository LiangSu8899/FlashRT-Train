// kernels::few_rows_linear_bf16 and Blas::set_few_rows: a product of few rows summed as a pinned cuBLASLt algorithm
// sums, the same bits. For linears and fp32-output products of a language model's shapes (a 27B model's projections in
// one share, two and four), pinned at 64 rows (batch 8) as the rollout pins them, calls of 1 .. 64 rows, the operands
// of a wide range of magnitudes (sums in other orders then round otherwise):
//   kernel   the kernel's output in each of its orders against the pinned algorithm's, byte for byte: the order that
//            gives it at every row count, where that algorithm is split-K 1
//   blas     a Blas with few rows on against one with it off: the same bytes, call by call (its first call's check keeps
//            the library's where they differ, and says so)
// Control: the kernel against the same product with the operands' inner dimension reversed (the same sums in another
// order) differs, so this test sees a change of summation order. `bench` times the kernel and the pinned algorithm.
// Usage: test_few_rows_linear [bench]
#include <cuda_runtime_api.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <exception>
#include <string>
#include <vector>

#include "core/blas.h"
#include "core/cuda_buffer.h"
#include "core/tensor.h"
#include "kernels/kernels.h"

using namespace flashrt_train;

namespace {

int failures = 0;
void expect(bool ok, const std::string& what) {
  std::printf("%s  %s\n", ok ? "ok  " : "FAIL", what.c_str());
  if (!ok) ++failures;
}

DeviceBuffer random_bf16(size_t n, float scale, uint64_t seed) {
  std::vector<uint16_t> host(n);
  uint64_t state = 0x9e3779b97f4a7c15ull ^ (n * 31 + seed);
  for (auto& v : host) {
    state ^= state << 13;
    state ^= state >> 7;
    state ^= state << 17;
    const float u = static_cast<float>(state >> 40) / 16777216.0f - 0.5f;
    v = f32_to_bf16(u * scale);
  }
  DeviceBuffer buffer(n * 2);
  copy_host_to_device(buffer.data(), host.data(), n * 2);
  return buffer;
}

// signs and magnitudes 2^-8 .. 2^8 times scale: sums in another order round otherwise
DeviceBuffer wide_bf16(size_t n, float scale, uint64_t seed) {
  std::vector<uint16_t> host(n);
  uint64_t state = 0x2545f4914f6cdd1dull ^ (n * 131 + seed);
  for (auto& v : host) {
    state ^= state << 13;
    state ^= state >> 7;
    state ^= state << 17;
    const float e = static_cast<float>((state >> 20) & 0xffff) / 65536.0f * 16.0f - 8.0f;
    const float sign = (state >> 63) ? -1.0f : 1.0f;
    v = f32_to_bf16(sign * std::exp2(e) * scale);
  }
  DeviceBuffer buffer(n * 2);
  copy_host_to_device(buffer.data(), host.data(), n * 2);
  return buffer;
}

DeviceBuffer reversed_rows(const DeviceBuffer& src, int64_t rows, int64_t width) {
  std::vector<uint16_t> host(static_cast<size_t>(rows * width)), out(host.size());
  copy_device_to_host(host.data(), src.data(), host.size() * 2);
  for (int64_t r = 0; r < rows; ++r)
    for (int64_t k = 0; k < width; ++k) out[static_cast<size_t>(r * width + k)] = host[static_cast<size_t>(r * width + width - 1 - k)];
  DeviceBuffer buffer(out.size() * 2);
  copy_host_to_device(buffer.data(), out.data(), out.size() * 2);
  return buffer;
}

struct Shape {
  int64_t in, out;
  bool f32_out;
};

void pinned(Blas& blas) {
  blas.set_invariant(true, 64, Blas::kReferenceBatch);
  blas.set_reference_width(0);
}

// The call through Blas (a linear, or the rollout's fp32-sums product), its output's bytes.
std::vector<uint8_t> through(Blas& blas, const Shape& s, const DeviceBuffer& x, const DeviceBuffer& w, DeviceBuffer& y, int64_t n) {
  if (s.f32_out) {
    blas.matmul(DType::BF16, DType::F32, false, x.data(), n, s.in, s.in, n * s.in, true, w.data(), s.out, s.in, s.in, s.out * s.in, y.data(), s.out,
                n * s.out, 1);
  } else {
    blas.linear_bf16(x.data(), w.data(), nullptr, y.data(), n, s.in, s.out);
  }
  cuda_synchronize();
  std::vector<uint8_t> got(static_cast<size_t>(n * s.out) * (s.f32_out ? 4 : 2));
  copy_device_to_host(got.data(), y.data(), got.size());
  return got;
}

std::vector<uint8_t> kernel(const Shape& s, const DeviceBuffer& x, const DeviceBuffer& w, DeviceBuffer& y, int64_t n, int order = 0, int shape = 0) {
  kernels::few_rows_linear_bf16(static_cast<const uint16_t*>(x.data()), static_cast<const uint16_t*>(w.data()), y.data(), n, s.in, s.out, s.f32_out, order, shape);
  cuda_synchronize();
  std::vector<uint8_t> got(static_cast<size_t>(n * s.out) * (s.f32_out ? 4 : 2));
  copy_device_to_host(got.data(), y.data(), got.size());
  return got;
}

}  // namespace

int main(int argc, char** argv) {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  const bool bench = argc > 1 && std::string(argv[1]) == "bench";
  try {
    // a 27B Qwen3.5 decoder's products in two shares (and the head's and the MLP's in one), in four, and a small model's
    const std::vector<Shape> shapes = {{5120, 6400, false}, {3072, 5120, true},  {5120, 3072, false}, {3072, 5120, false}, {5120, 17408, false},
                                       {8704, 5120, true},  {5120, 8704, false}, {17408, 5120, true}, {5120, 124160, true}, {5120, 3584, false},
                                       {1536, 5120, true},  {5120, 4352, false}, {4352, 5120, true},  {5120, 62080, true},  {1024, 3072, false}};
    const std::vector<int64_t> counts = {1, 2, 3, 4, 5, 8, 12, 16, 17, 24, 32, 33, 48, 49, 64};
    const int64_t most = counts.back();
    {  // control: the kernel against the same product with the inner dimension reversed
      const Shape s{5120, 3072, false};
      const int64_t n = 16;
      DeviceBuffer x = random_bf16(static_cast<size_t>(n * s.in), 2.0f, 1), w = random_bf16(static_cast<size_t>(s.in * s.out), 0.02f, 2);
      DeviceBuffer xr = reversed_rows(x, n, s.in), wr = reversed_rows(w, s.out, s.in);
      DeviceBuffer y(static_cast<size_t>(n * s.out) * 2);
      const std::vector<uint8_t> a = kernel(s, x, w, y, n), b = kernel(s, xr, wr, y, n);
      size_t differ = 0;
      for (size_t i = 0; i < a.size(); i += 2) differ += std::memcmp(&a[i], &b[i], 2) != 0;
      expect(differ > 0, "control: the same sums in reverse order are other bits in " + std::to_string(differ) + " of " + std::to_string(a.size() / 2) +
                             " outputs (a change of summation order is seen)");
    }
    for (const Shape& s : shapes) {
      const size_t elem = s.f32_out ? 4 : 2;
      DeviceBuffer x = wide_bf16(static_cast<size_t>(most * s.in), 1.0f, 1), w = wide_bf16(static_cast<size_t>(s.in * s.out), 0.01f, 2);
      DeviceBuffer y(static_cast<size_t>(most * s.out) * elem);
      const std::string shape = std::to_string(s.in) + ":" + std::to_string(s.out) + (s.f32_out ? " fp32 out" : "");
      Blas off, on;
      pinned(off);
      pinned(on);
      off.set_few_rows(0);
      on.set_few_rows(64);
      size_t kernel_differ[kernels::kFewRowsOrders] = {}, blas_differ = 0, compared = 0;
      for (const int64_t n : counts) {
        const std::vector<uint8_t> want = through(off, s, x, w, y, n);
        for (int order = 0; order < kernels::kFewRowsOrders; ++order) kernel_differ[order] += kernel(s, x, w, y, n, order) != want;
        const std::vector<uint8_t> blas_got = through(on, s, x, w, y, n);
        ++compared;
        blas_differ += blas_got != want;
      }
      int order = -1;
      for (int o = kernels::kFewRowsOrders - 1; o >= 0; --o)
        if (kernel_differ[o] == 0) order = o;
      if (order >= 0) {  // every launch shape of the order: the same bytes
        size_t shapes_differ = 0, shapes_run = 0;
        for (int shape = 1; shape < kernels::kFewRowsShapes; ++shape) {
          if (order == 0 && shape >= 4) continue;
          for (const int64_t n : counts) {
            try {
              const std::vector<uint8_t> got = kernel(s, x, w, y, n, order, shape);
              ++shapes_run;
              shapes_differ += got != through(off, s, x, w, y, n);
            } catch (const kernels::FewRowsShapeDoesNotFit&) {
            }
          }
        }
        expect(shapes_differ == 0, shape + ": the kernel's other launch shapes in order " + std::to_string(order) + ", " + std::to_string(shapes_run) +
                                       " calls, the pinned algorithm's bits");
      }
      const std::string refs = off.describe_references();
      const bool split1 = refs.find("split-k 1 ") != std::string::npos;
      std::printf("      %s: pinned %s", shape.c_str(), refs.c_str());
      if (!refs.empty() && refs.back() != '\n') std::printf("\n");
      std::printf("      %s: row counts whose bits differ by order: %zu %zu %zu of %zu\n", shape.c_str(), kernel_differ[0], kernel_differ[1], kernel_differ[2], compared);
      if (order < 0 && !split1) {
        std::printf("note  %s: the pinned algorithm is not split-K 1 and no order of the kernel gives its bits (Blas keeps the library's)\n", shape.c_str());
      } else {
        expect(order >= 0, shape + ": the kernel in order " + std::to_string(order) + ", " + std::to_string(compared) + " row counts 1..64, the pinned algorithm's bits");
      }
      expect(blas_differ == 0, shape + ": Blas with few rows on, " + std::to_string(compared) + " row counts, the bits with it off");
      if (bench) {
        for (const int64_t n : {int64_t{1}, int64_t{4}, int64_t{8}, int64_t{16}, int64_t{32}, int64_t{64}}) {
          auto time = [&](auto&& call) {
            for (int i = 0; i < 20; ++i) call();
            cuda_synchronize();
            const auto t0 = std::chrono::steady_clock::now();
            constexpr int kReps = 200;
            for (int i = 0; i < kReps; ++i) call();
            cuda_synchronize();
            return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / kReps;
          };
          const double lib = time([&] {
            if (s.f32_out) {
              off.matmul(DType::BF16, DType::F32, false, x.data(), n, s.in, s.in, n * s.in, true, w.data(), s.out, s.in, s.in, s.out * s.in, y.data(), s.out,
                         n * s.out, 1);
            } else {
              off.linear_bf16(x.data(), w.data(), nullptr, y.data(), n, s.in, s.out);
            }
          });
          const double gb = static_cast<double>(s.in * s.out) * 2 / 1e9;
          std::printf("bench %s rows %3lld: pinned %8.1f us (%5.0f GB/s); kernel by launch shape:", shape.c_str(), static_cast<long long>(n), lib, gb / lib * 1e6);
          double best = 1e30;
          int best_shape = 0;
          for (int ls = 0; ls < kernels::kFewRowsShapes; ++ls) {
            if ((order <= 0) && ls >= 4) continue;
            const int o = order < 0 ? 0 : order;
            double own = 0.0;
            try {
              own = time([&] {
                kernels::few_rows_linear_bf16(static_cast<const uint16_t*>(x.data()), static_cast<const uint16_t*>(w.data()), y.data(), n, s.in, s.out, s.f32_out, o, ls);
              });
            } catch (const kernels::FewRowsShapeDoesNotFit&) {
              std::printf(" %d:-", ls);
              continue;
            }
            std::printf(" %d:%.1f", ls, own);
            if (own < best) best = own, best_shape = ls;
          }
          std::printf("; best %d %.1f us (%.0f GB/s) %.2fx\n", best_shape, best, gb / best * 1e6, lib / best);
        }
      }
    }
  } catch (const std::exception& e) {
    std::printf("FAIL  %s\n", e.what());
    return 1;
  }
  std::printf("%s\n", failures ? "FAILED" : "all ok");
  return failures ? 1 : 0;
}
