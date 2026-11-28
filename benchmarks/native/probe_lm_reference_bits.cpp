// Whether the language model's pinned products give the same bits under other algorithms, and what those cost.
// The rollout pins every forward product to the algorithm cuBLASLt ranks first at 64 rows (Rollout::kReferenceRows,
// batch Blas::kReferenceBatch for the fp32-output ones); the update computes the same products a call of 256 to a few
// thousand rows at a time, where that algorithm is slow (bench_lm_reference). A row's bits depend on the algorithm's
// order of summing along the inner dimension (split-K and its reduction, the inner shape), not on the tile of output
// rows and columns a block computes. So another algorithm may give the same bits: this probe says which. For one share
// of the 27B model by default, each product:
//   references   pinned at 64 rows (the reference) and at 128 .. 2048: each algorithm's configuration, whether its
//                outputs for calls of 1, 8, 64, 256, 1024 and 2048 rows of the same inputs are the reference's bits
//                ("=", else the share of elements that differ; "-": it does not run that call, or the reference
//                does not), its ms a call at 1024 rows
//   candidates   for calls of 256, 1024 and 2048 rows, cuBLASLt's 16 first-ranked algorithms for that call (unpinned,
//                as an engine would pick among them): each one's configuration, whether its outputs are the
//                reference's bits, and its ms against the reference's at that row count
// Weights in rotation over copies that do not fit the cache.
// Usage: probe_lm_reference_bits [hidden=5120 intermediate=17408 heads=24 kv_heads=4 key_heads=16 value_heads=48 vocab=248320]
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <memory>
#include <set>
#include <string>
#include <vector>

#include "core/blas.h"
#include "core/cuda_buffer.h"
#include "core/tensor.h"

using namespace flashrt_train;

namespace {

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
  std::string name;
  int64_t in, out;
  bool f32_out;  // an output projection or the head of a model in two shares: the fp32 sums kept
};

std::string strip(std::string s) {  // a one-line description: the algorithm's part of it
  if (!s.empty() && s.back() == '\n') s.pop_back();
  const size_t colon = s.rfind("): ");
  return colon == std::string::npos ? s : s.substr(colon + 3);
}

}  // namespace

int main(int argc, char** argv) {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  auto arg = [&](int i, int64_t fallback) { return argc > i ? std::atoll(argv[i]) : fallback; };
  const int64_t H = arg(1, 5120), I = arg(2, 17408) / 2, heads = arg(3, 24) / 2, kv_heads = arg(4, 4) / 2, key_heads = arg(5, 16) / 2,
                value_heads = arg(6, 48) / 2, vocab = arg(7, 248320) / 2;
  const int64_t kd = key_heads * 128, vd = value_heads * 128;
  const std::vector<Shape> shapes = {
      {"attention in_proj", H, heads * 256 * 2 + 2 * kv_heads * 256, false},
      {"attention o_proj", heads * 256, H, true},
      {"delta in_proj", H, 2 * kd + vd + vd + 2 * value_heads, false},
      {"delta out_proj", vd, H, true},
      {"mlp gate, up", H, I, false},
      {"mlp down", I, H, true},
      {"head", H, vocab, true},
  };
  const std::vector<int64_t> counts = {1, 8, 64, 256, 1024, 2048};
  const std::vector<int64_t> references = {64, 128, 256, 512, 1024, 2048};  // the first is the reference
  const std::vector<int64_t> candidate_counts = {256, 1024, 2048};
  const int ranks = 16;
  const int64_t most = counts.back(), timed = 1024;
  int64_t widest = 0;
  for (const Shape& s : shapes) widest = std::max({widest, s.in, s.out});
  DeviceBuffer x = random_bf16(static_cast<size_t>(most) * widest, 2.0f, 1);
  DeviceBuffer y(static_cast<size_t>(most) * widest * 4);
  void* e0 = event_timed_create();
  void* e1 = event_timed_create();
  std::printf("one share: hidden %lld, intermediate %lld, %lld heads on %lld, Gated DeltaNet %lld key and %lld value heads, vocabulary %lld\n",
              static_cast<long long>(H), static_cast<long long>(I), static_cast<long long>(heads), static_cast<long long>(kv_heads),
              static_cast<long long>(key_heads), static_cast<long long>(value_heads), static_cast<long long>(vocab));
  for (const Shape& s : shapes) {
    const size_t weight_bytes = static_cast<size_t>(s.in) * s.out * 2, elem = s.f32_out ? 4 : 2;
    const int copies = static_cast<int>(std::max<size_t>(2, (size_t(160) << 20) / weight_bytes + 1));
    std::vector<DeviceBuffer> w;
    for (int c = 0; c < copies; ++c) w.push_back(random_bf16(static_cast<size_t>(s.in) * s.out, 0.02f, 10 + c));
    std::printf("\n== %s %lld:%lld%s\n", s.name.c_str(), static_cast<long long>(s.in), static_cast<long long>(s.out), s.f32_out ? " (fp32 out)" : "");
    int turn = 0;
    auto call = [&](Blas& blas, int64_t n, const void* wt) {
      if (s.f32_out) {
        blas.matmul(DType::BF16, DType::F32, false, x.data(), n, s.in, s.in, n * s.in, true, wt, s.out, s.in, s.in, s.out * s.in, y.data(), s.out, n * s.out, 1);
      } else {
        blas.linear_bf16(x.data(), wt, nullptr, y.data(), n, s.in, s.out);
      }
    };
    auto outputs = [&](Blas& blas, int64_t n) {  // the call's outputs on the first weights (empty: the algorithm does not run it)
      std::vector<uint8_t> got;
      try {
        call(blas, n, w[0].data());
        cuda_synchronize();
        got.resize(static_cast<size_t>(n * s.out) * elem);
        copy_device_to_host(got.data(), y.data(), got.size());
      } catch (const std::exception&) {
        cuda_synchronize();
        got.clear();
      }
      return got;
    };
    auto time_at = [&](Blas& blas, int64_t n) {  // ms a call, the median of 5 rounds of 4 (negative: it does not run)
      try {
        for (int i = 0; i < copies; ++i) call(blas, n, w[static_cast<size_t>(turn++ % copies)].data());
        cuda_synchronize();
        std::vector<double> runs;
        for (int r = 0; r < 5; ++r) {
          event_record(e0);
          for (int i = 0; i < 4; ++i) call(blas, n, w[static_cast<size_t>(turn++ % copies)].data());
          event_record(e1);
          event_synchronize(e1);
          runs.push_back(event_elapsed_ms(e0, e1) / 4);
        }
        std::sort(runs.begin(), runs.end());
        return runs[runs.size() / 2];
      } catch (const std::exception&) {
        cuda_synchronize();
        return -1.0;
      }
    };
    auto verdict = [&](const std::vector<uint8_t>& got, const std::vector<uint8_t>& ref) {
      if (got.empty() || ref.empty()) return std::string("-");
      size_t differ = 0;
      for (size_t e = 0; e < got.size(); e += elem) differ += std::memcmp(&got[e], &ref[e], elem) != 0;
      if (differ == 0) return std::string("=");
      char v[24];
      std::snprintf(v, sizeof(v), "%.4f", static_cast<double>(differ) / static_cast<double>(got.size() / elem));
      return std::string(v);
    };
    std::vector<std::vector<uint8_t>> reference(counts.size());  // the reference's outputs, by row count
    std::vector<double> reference_ms(candidate_counts.size(), -1.0);
    for (size_t ri = 0; ri < references.size(); ++ri) {
      Blas blas;
      blas.set_invariant(true, references[ri], Blas::kReferenceBatch);
      blas.set_reference_width(0);
      std::string verdicts;
      for (size_t ci = 0; ci < counts.size(); ++ci) {
        std::vector<uint8_t> got = outputs(blas, counts[ci]);
        if (ri == 0) reference[ci] = got;
        verdicts += " " + std::to_string(counts[ci]) + ":" + (ri == 0 ? (got.empty() ? std::string("-") : std::string("ref")) : verdict(got, reference[ci]));
      }
      const double ms = time_at(blas, timed);
      if (ri == 0)
        for (size_t k = 0; k < candidate_counts.size(); ++k) reference_ms[k] = time_at(blas, candidate_counts[k]);
      std::printf("pinned at %4lld: %s\n  rows%s; %s ms at %lld rows\n", static_cast<long long>(references[ri]), strip(blas.describe_references()).c_str(),
                  verdicts.c_str(), ms < 0 ? "-" : std::to_string(ms).substr(0, 6).c_str(), static_cast<long long>(timed));
    }
    for (size_t k = 0; k < candidate_counts.size(); ++k) {
      const int64_t n = candidate_counts[k];
      const size_t ci = static_cast<size_t>(std::find(counts.begin(), counts.end(), n) - counts.begin());
      std::printf("candidates for calls of %lld rows (the reference %s ms):\n", static_cast<long long>(n),
                  reference_ms[k] < 0 ? "-" : std::to_string(reference_ms[k]).substr(0, 6).c_str());
      std::set<std::string> seen;
      for (int rank = 0; rank < ranks; ++rank) {
        Blas blas;
        blas.set_algo_rank(rank);
        std::vector<uint8_t> got = outputs(blas, n);
        const std::string algo = strip(blas.describe_plans());
        if (got.empty() || !seen.insert(algo).second) continue;  // (fewer ranked than asked: the last one again)
        const double ms = time_at(blas, n);
        std::printf("  rank %2d: %s; bits %s; %s ms\n", rank, algo.c_str(), verdict(got, reference[ci]).c_str(), ms < 0 ? "-" : std::to_string(ms).substr(0, 6).c_str());
      }
    }
  }
  event_destroy(e0);
  event_destroy(e1);
  return 0;
}
