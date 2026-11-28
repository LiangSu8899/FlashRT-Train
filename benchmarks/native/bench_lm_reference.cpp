// What the reference row count of the language model's pinned GEMMs costs at the update's row counts.
// The rollout pins every linear (and every fp32-output product) to the algorithm cuBLASLt ranks first at 64 rows
// (Rollout::kReferenceRows): a rollout's calls are a few rows. The update computes the same linears a call of 256 to
// a few thousand rows at a time, under the same algorithms (its scores carry the sampler's bits), and the backward's
// input gradients too (pinned the same way, so a row's gradient does not depend on its call's rows). Another
// reference would be another algorithm, so other bits; this bench only times them: one share of a model cut in two
// (shapes of the 27B model by default), each product pinned at 64, 256 and 2048 rows and unpinned (each call's own
// first choice), at 256, 1024, 2048 and 4096 rows ("-": the reference's algorithm does not run that call, as the
// engine would refuse it). Weights in rotation over copies that do not fit the cache.
// Usage: bench_lm_reference [hidden=5120 intermediate=17408 heads=24 kv_heads=4 key_heads=16 value_heads=48 vocab=248320
//                            layers=64 attention_every=4]
#include <algorithm>
#include <cstdio>
#include <exception>
#include <cstdlib>
#include <memory>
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
  int per_model;  // how many of it the model has (64 layers, every 4th full attention: 16 attention, 48 Gated DeltaNet)
};

}  // namespace

int main(int argc, char** argv) {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  auto arg = [&](int i, int64_t fallback) { return argc > i ? std::atoll(argv[i]) : fallback; };
  const int64_t H = arg(1, 5120), I = arg(2, 17408) / 2, heads = arg(3, 24) / 2, kv_heads = arg(4, 4) / 2, key_heads = arg(5, 16) / 2,
                value_heads = arg(6, 48) / 2, vocab = arg(7, 248320) / 2;
  const int64_t kd = key_heads * 128, vd = value_heads * 128, layers = arg(8, 64), every = arg(9, 4);
  const int attention = static_cast<int>(layers / every), delta = static_cast<int>(layers - layers / every);
  const std::vector<Shape> shapes = {
      {"attention in_proj", H, heads * 256 * 2 + 2 * kv_heads * 256, false, attention},
      {"attention o_proj", heads * 256, H, true, attention},
      {"delta in_proj", H, 2 * kd + vd + vd + 2 * value_heads, false, delta},
      {"delta out_proj", vd, H, true, delta},
      {"mlp gate, up", H, I, false, 2 * static_cast<int>(layers)},
      {"mlp down", I, H, true, static_cast<int>(layers)},
      {"head", H, vocab, true, 1},
  };
  const std::vector<int64_t> counts = {256, 1024, 2048, 4096};
  const std::vector<int64_t> references = {64, 256, 2048, 0};  // 0: unpinned
  const int64_t most = counts.back();
  const int reps = 5, calls = 4;
  int64_t widest = 0;
  for (const Shape& s : shapes) widest = std::max({widest, s.in, s.out});
  DeviceBuffer x = random_bf16(static_cast<size_t>(most) * widest, 2.0f, 1), dy = random_bf16(static_cast<size_t>(most) * widest, 1e-3f, 2);
  DeviceBuffer y(static_cast<size_t>(most) * widest * 4);
  void* e0 = event_timed_create();
  void* e1 = event_timed_create();
  std::printf("one share: hidden %lld, intermediate %lld, %lld heads on %lld, Gated DeltaNet %lld key and %lld value heads, vocabulary %lld\n",
              static_cast<long long>(H), static_cast<long long>(I), static_cast<long long>(heads), static_cast<long long>(kv_heads),
              static_cast<long long>(key_heads), static_cast<long long>(value_heads), static_cast<long long>(vocab));
  std::printf("ms a call (median of %d, %d calls each, weights in rotation), the forward's product and the input gradient, pinned at 64 / 256 / 2048 rows / unpinned\n",
              reps, calls);
  // the model's products per 1024 rows of a trajectory, by row count and reference: the forwards, the input gradients
  std::vector<std::vector<std::vector<double>>> model_ms(2, std::vector<std::vector<double>>(counts.size(), std::vector<double>(references.size(), 0.0)));
  for (const Shape& s : shapes) {
    const size_t weight_bytes = static_cast<size_t>(s.in) * s.out * 2;
    const int copies = static_cast<int>(std::max<size_t>(2, (size_t(160) << 20) / weight_bytes + 1));
    std::vector<DeviceBuffer> w;
    for (int c = 0; c < copies; ++c) w.push_back(random_bf16(static_cast<size_t>(s.in) * s.out, 0.02f, 10 + c));
    for (size_t ci = 0; ci < counts.size(); ++ci) {
      const int64_t n = counts[ci];
      std::printf("%-18s %5lld:%-6lld %4lld rows:", s.name.c_str(), static_cast<long long>(s.in), static_cast<long long>(s.out), static_cast<long long>(n));
      double first = 0.0, last = 0.0;
      for (size_t ri = 0; ri < references.size(); ++ri) {
        Blas blas;
        if (references[ri] > 0) {
          blas.set_invariant(true, references[ri], Blas::kReferenceBatch);
          blas.set_reference_width(0);
        }
        double both[2] = {-1.0, -1.0};  // -1: the reference's algorithm does not run the call (no fallback)
        for (int kind = 0; kind < 2; ++kind) try {
          int turn = 0;
          auto call = [&]() {
            const void* wt = w[static_cast<size_t>(turn++ % copies)].data();
            if (kind == 0) {
              if (s.f32_out) {
                blas.matmul(DType::BF16, DType::F32, false, x.data(), n, s.in, s.in, n * s.in, true, wt, s.out, s.in, s.in, s.out * s.in, y.data(), s.out,
                            n * s.out, 1);
              } else {
                blas.linear_bf16(x.data(), wt, nullptr, y.data(), n, s.in, s.out);
              }
            } else {
              blas.linear_input_grad(DType::BF16, dy.data(), wt, y.data(), n, s.in, s.out);
            }
          };
          for (int i = 0; i < copies; ++i) call();  // the plans, and a warm round
          cuda_synchronize();
          std::vector<double> ms;
          for (int r = 0; r < reps; ++r) {
            event_record(e0);
            for (int i = 0; i < calls; ++i) call();
            event_record(e1);
            event_synchronize(e1);
            ms.push_back(event_elapsed_ms(e0, e1) / calls);
          }
          std::sort(ms.begin(), ms.end());
          both[kind] = ms[ms.size() / 2];
        } catch (const std::exception&) {
          cuda_synchronize();
        }
        for (int kind = 0; kind < 2; ++kind)
          model_ms[kind][ci][ri] = both[kind] < 0.0 || model_ms[kind][ci][ri] < 0.0 ? -1.0 : model_ms[kind][ci][ri] + both[kind] * s.per_model * 1024.0 / static_cast<double>(n);
        if (ri == 0) first = both[0];
        if (ri + 1 == references.size()) last = both[0];
        for (int kind = 0; kind < 2; ++kind) {
          if (both[kind] < 0.0) std::printf(kind == 0 ? "        -" : "       -");
          else std::printf(kind == 0 ? "  %7.3f" : " %7.3f", both[kind]);
        }
      }
      const double flop = 2.0 * static_cast<double>(n) * s.in * s.out;
      std::printf("   forward %.0f / %.0f TFLOP/s pinned at 64 / unpinned\n", first > 0 ? flop / first / 1e9 : 0.0, last > 0 ? flop / last / 1e9 : 0.0);
    }
  }
  std::printf("the model's products per 1024 rows of a trajectory, ms (one share; pinned at 64 / 256 / 2048 rows / unpinned):\n");
  for (int kind = 0; kind < 2; ++kind)
    for (size_t ci = 0; ci < counts.size(); ++ci) {
      std::printf("  %-16s calls of %4lld rows:", kind == 0 ? "the forwards" : "input gradients", static_cast<long long>(counts[ci]));
      for (size_t ri = 0; ri < references.size(); ++ri) {
        if (model_ms[kind][ci][ri] < 0.0) std::printf("        -");
        else std::printf(" %8.1f", model_ms[kind][ci][ri]);
      }
      std::printf("\n");
    }
  event_destroy(e0);
  event_destroy(e1);
  return 0;
}
