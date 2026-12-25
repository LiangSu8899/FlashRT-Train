// Blas::set_same_sums: a pinned product's long calls by an algorithm that sums as the reference's does, the same bits.
// For linears and fp32-output products of a language model's shapes, pinned at 64 rows (batch 8) as the rollout pins
// them, calls of 1 .. 1024 rows: the outputs with same sums from 65 rows are the bits of the reference's algorithm,
// call by call. Controls: taking the first ranked algorithm whatever its sums (Blas::SameSums::kAnySums) gives the same
// bits too (its first call's check keeps the reference's where they differ); the same product with the operands' inner
// dimension reversed (the same sums in another order) gives other bits, so this test sees a change of summation order
// on any library; and without the check (Blas::SameSums::kUnchecked) the bits differ for some shape where the library
// ranks an algorithm that sums otherwise: what the check is there for. A library whose ranked algorithms all sum as the
// reference's (none to keep out) is reported, not failed. Also prints, for each shape, the calls whose algorithm is
// not the reference's.
// Usage: test_same_sums
#include <cstdio>
#include <cstring>
#include <exception>
#include <string>
#include <vector>

#include "core/blas.h"
#include "core/cuda_buffer.h"
#include "core/tensor.h"

using namespace flashrt_train;

namespace {

constexpr int64_t kFrom = 65;  // the rows a call has to have: the smallest a target's bundle states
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

struct Shape {
  int64_t in, out;
  bool f32_out;
};

// The rows of a [rows, width] bf16 array with their elements in reverse order.
DeviceBuffer reversed_rows(const DeviceBuffer& src, int64_t rows, int64_t width) {
  std::vector<uint16_t> host(static_cast<size_t>(rows * width)), out(host.size());
  copy_device_to_host(host.data(), src.data(), host.size() * 2);
  for (int64_t r = 0; r < rows; ++r) {
    for (int64_t k = 0; k < width; ++k) out[static_cast<size_t>(r * width + k)] = host[static_cast<size_t>(r * width + width - 1 - k)];
  }
  DeviceBuffer buffer(out.size() * 2);
  copy_host_to_device(buffer.data(), out.data(), out.size() * 2);
  return buffer;
}

}  // namespace

int main() {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  try {
    const std::vector<Shape> shapes = {{1024, 3072, false}, {3072, 1024, true}, {5120, 7168, false}, {5120, 8704, false}, {8704, 5120, true}, {3072, 5120, true}};
    const std::vector<int64_t> counts = {1, 7, 64, 65, 68, 100, 128, 300, 1024};
    const int64_t most = counts.back();
    size_t unchecked_differ = 0;
    {  // control on any library: the first shape's product at 64 rows with the inner dimension of both operands reversed
      const Shape& s = shapes.front();
      const int64_t n = 64;
      DeviceBuffer x = random_bf16(static_cast<size_t>(n * s.in), 2.0f, 1), w = random_bf16(static_cast<size_t>(s.in * s.out), 0.02f, 2);
      DeviceBuffer xr = reversed_rows(x, n, s.in), wr = reversed_rows(w, s.out, s.in);
      DeviceBuffer y(static_cast<size_t>(n * s.out) * 2), yr(static_cast<size_t>(n * s.out) * 2);
      Blas blas;
      blas.set_invariant(true, 64, Blas::kReferenceBatch);
      blas.set_reference_width(0);
      blas.linear_bf16(x.data(), w.data(), nullptr, y.data(), n, s.in, s.out);
      blas.linear_bf16(xr.data(), wr.data(), nullptr, yr.data(), n, s.in, s.out);
      cuda_synchronize();
      std::vector<uint16_t> a(static_cast<size_t>(n * s.out)), b(a.size());
      copy_device_to_host(a.data(), y.data(), a.size() * 2);
      copy_device_to_host(b.data(), yr.data(), b.size() * 2);
      size_t differ = 0;
      for (size_t i = 0; i < a.size(); ++i) differ += a[i] != b[i];
      expect(differ > 0, "control: the same sums in reverse order are other bits in " + std::to_string(differ) + " of " + std::to_string(a.size()) +
                             " outputs (a change of summation order is seen)");
    }
    for (const Shape& s : shapes) {
      const size_t elem = s.f32_out ? 4 : 2;
      DeviceBuffer x = random_bf16(static_cast<size_t>(most * s.in), 2.0f, 1), w = random_bf16(static_cast<size_t>(s.in * s.out), 0.02f, 2);
      DeviceBuffer y(static_cast<size_t>(most * s.out) * elem);
      auto run = [&](Blas& blas, int64_t n) {
        std::vector<uint8_t> got;
        try {
          if (s.f32_out) {
            blas.matmul(DType::BF16, DType::F32, false, x.data(), n, s.in, s.in, n * s.in, true, w.data(), s.out, s.in, s.in, s.out * s.in, y.data(), s.out,
                        n * s.out, 1);
          } else {
            blas.linear_bf16(x.data(), w.data(), nullptr, y.data(), n, s.in, s.out);
          }
          cuda_synchronize();
          got.resize(static_cast<size_t>(n * s.out) * elem);
          copy_device_to_host(got.data(), y.data(), got.size());
        } catch (const std::exception&) {
          cuda_synchronize();
        }
        return got;
      };
      auto pinned = [](Blas& blas) {
        blas.set_invariant(true, 64, Blas::kReferenceBatch);
        blas.set_reference_width(0);
      };
      Blas reference, same, any, unchecked;
      for (Blas* b : {&reference, &same, &any, &unchecked}) pinned(*b);
      same.set_same_sums(kFrom);
      any.set_same_sums(kFrom, Blas::SameSums::kAnySums);
      unchecked.set_same_sums(kFrom, Blas::SameSums::kUnchecked);
      const std::string shape = std::to_string(s.in) + ":" + std::to_string(s.out) + (s.f32_out ? " fp32 out" : "");
      size_t same_differ = 0, any_differ = 0, compared = 0, missing = 0;
      for (const int64_t n : counts) {
        const std::vector<uint8_t> want = run(reference, n), a = run(same, n), b = run(any, n), c = run(unchecked, n);
        if (want.empty()) {  // the reference's algorithm does not run it: the others must refuse it too
          missing += !a.empty() || !b.empty() || !c.empty();
          continue;
        }
        ++compared;
        same_differ += a != want;
        any_differ += b != want;
        unchecked_differ += !c.empty() && c != want;
      }
      expect(same_differ == 0 && missing == 0, shape + ": same sums from " + std::to_string(kFrom) + " rows, " + std::to_string(compared) + " row counts the reference's bits");
      expect(any_differ == 0, shape + ": the first ranked algorithm whatever its sums, checked at its first call: the reference's bits");
      std::string description = same.describe_plans(), changed;
      const std::string want_algo = reference.describe_references();
      const std::string ref_algo = want_algo.substr(want_algo.rfind("): ") + 3);
      size_t at = 0;
      while ((at = description.find('\n')) != std::string::npos) {
        const std::string line = description.substr(0, at);
        description.erase(0, at + 1);
        if (line.substr(line.rfind("): ") + 3) + "\n" != ref_algo) changed += "      " + line + "\n";
      }
      std::printf("      reference: %s%s", ref_algo.c_str(), changed.empty() ? "      (every call by the reference's algorithm)\n" : changed.c_str());
    }
    if (unchecked_differ > 0) {
      expect(true, "control: without the check, the first ranked algorithms give other bits in " + std::to_string(unchecked_differ) +
                       " calls (the check is what keeps them out)");
    } else {  // this library ranks no algorithm that sums otherwise for these shapes: nothing for the check to keep out
      std::printf("note  without the check the first ranked algorithms give the reference's bits in every call on this library\n");
    }
  } catch (const std::exception& e) {
    std::printf("FAIL  %s\n", e.what());
    ++failures;
  }
  if (failures == 0) {
    std::printf("all ok\n");
  } else {
    std::printf("%d failed\n", failures);
  }
  return failures == 0 ? 0 : 1;
}
