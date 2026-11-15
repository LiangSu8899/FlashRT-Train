// The action tokens' attention at a rollout's shapes: the product, softmax and product a rollout evaluation runs
// (cuBLASLt's own choice, and the algorithms width invariance pins), against the fused forward kernel (attention.cu).
// A layer's keys and values are read once per evaluation, eighteen layers in turn.
// Usage: bench_policy_attention [reps=20] [reference rows, reference batch]...
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <vector>

#include "core/blas.h"
#include "core/cuda_buffer.h"
#include "core/tensor.h"
#include "kernels/kernels.h"

using namespace flashrt_train;

namespace {

DeviceBuffer random_bf16(size_t n, float scale, uint64_t seed) {
  std::vector<uint16_t> host(n);
  uint64_t state = 0x9e3779b97f4a7c15ull ^ (n + seed * 1315423911ull);
  for (auto& v : host) {
    state ^= state << 13;
    state ^= state >> 7;
    state ^= state << 17;
    v = f32_to_bf16((static_cast<float>(state >> 40) / 16777216.0f - 0.5f) * scale);
  }
  DeviceBuffer buffer(n * 2);
  copy_host_to_device(buffer.data(), host.data(), n * 2);
  return buffer;
}

constexpr int kLayers = 18;

template <typename F>
double time_us(int reps, F&& call) {
  for (int l = 0; l < kLayers; ++l) call(l);
  cuda_synchronize();
  const auto t0 = std::chrono::steady_clock::now();
  for (int r = 0; r < reps; ++r)
    for (int l = 0; l < kLayers; ++l) call(l);
  cuda_synchronize();
  return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / (reps * kLayers);
}

}  // namespace

int main(int argc, char** argv) {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  const int reps = argc > 1 ? std::atoi(argv[1]) : 20;
  struct Case {
    int64_t batch, tokens, keys;
  };
  const int64_t H = 8, HD = 256;
  const float scale = 1.0f / 16.0f;
  Blas heuristic, pinned;
  pinned.set_invariant(true);
  std::printf("%-34s %10s %10s %10s %10s %10s\n", "microseconds per layer", "logits", "softmax", "P V", "the three", "fused");
  for (const Case c : {Case{1, 50, 1018}, Case{2, 50, 1018}, Case{8, 50, 1018}, Case{1, 10, 570}, Case{8, 10, 570}, Case{16, 10, 570}, Case{32, 10, 570}}) {
    const int64_t rows = c.tokens * H, pitch = (c.keys + 7) / 8 * 8;
    std::vector<DeviceBuffer> k, v;
    for (int l = 0; l < kLayers; ++l) {
      k.push_back(random_bf16(static_cast<size_t>(c.batch * c.keys * HD), 1.0f, static_cast<uint64_t>(l)));
      v.push_back(random_bf16(static_cast<size_t>(c.batch * c.keys * HD), 1.0f, static_cast<uint64_t>(50 + l)));
    }
    DeviceBuffer q = random_bf16(static_cast<size_t>(c.batch * rows * HD), 1.0f, 7);
    DeviceBuffer logits(static_cast<size_t>(c.batch * rows * pitch) * 2), probs(static_cast<size_t>(c.batch * rows * pitch) * 2);
    DeviceBuffer out(static_cast<size_t>(c.batch * rows * HD) * 2);
    kernels::zero_bytes(probs.data(), c.batch * rows * pitch * 2);
    for (Blas* blas : {&heuristic, &pinned}) {
      blas->set_samples(c.batch);
      const auto product = [&](int l) {
        blas->matmul(DType::BF16, DType::BF16, false, q.data(), rows, HD, HD, rows * HD, true, k[l].data(), c.keys, HD, HD, c.keys * HD, logits.data(), pitch,
                     rows * pitch, c.batch);
      };
      const auto softmax = [&](int) {
        kernels::masked_softmax_bf16(static_cast<const uint16_t*>(logits.data()), nullptr, static_cast<uint16_t*>(probs.data()), scale, c.batch, c.tokens, H,
                                     c.keys, pitch);
      };
      const auto mix = [&](int l) {
        blas->matmul(DType::BF16, false, probs.data(), rows, c.keys, pitch, rows * pitch, false, v[l].data(), c.keys, HD, HD, c.keys * HD, out.data(), HD,
                     rows * HD, c.batch);
      };
      char name[64];
      std::snprintf(name, sizeof name, "%lld x %lld tokens, %lld keys, %s", static_cast<long long>(c.batch), static_cast<long long>(c.tokens),
                    static_cast<long long>(c.keys), blas == &heuristic ? "own" : "pinned");
      std::printf("%-34s %10.1f %10.1f %10.1f %10.1f", name, time_us(reps, product), time_us(reps, softmax), time_us(reps, mix), time_us(reps, [&](int l) {
        product(l);
        softmax(l);
        mix(l);
      }));
      if (blas == &heuristic) {
        std::printf(" %10.1f", time_us(reps, [&](int l) {
          kernels::fused_attention_forward_bf16(static_cast<const uint16_t*>(q.data()), static_cast<const uint16_t*>(k[l].data()),
                                                static_cast<const uint16_t*>(v[l].data()), nullptr, static_cast<uint16_t*>(out.data()), nullptr, nullptr,
                                                nullptr, scale, c.batch, c.tokens, H, c.keys, HD);
        }));
      }
      std::printf("\n");
    }
  }
  // The two products under width invariance are one algorithm each for every shape they run at: the action tokens'
  // rows of a rollout, the prefix's rows, a training batch's joint rows. Which algorithm is the heuristic's choice at
  // a reference shape (rows, batch): its time at each of those shapes, by reference.
  struct Shape {
    const char* name;
    int64_t batch, rows, keys;
  };
  const std::vector<Shape> shapes = {{"rollout 1x50", 1, 400, 1018}, {"rollout 1x10", 1, 80, 570}, {"rollout 16x10", 16, 80, 570},
                                     {"rollout 32x10", 32, 80, 570}, {"update 8x10", 8, 80, 570}, {"prefix 1", 1, 7744, 1018},
                                     {"prefix 16 (LIBERO)", 16, 4480, 570}, {"training 8 joint", 8, 8144, 1018}};
  struct Reference {
    int64_t rows, batch;
  };
  std::printf("\n%-22s", "logits / P V, us");
  for (const Shape& sh : shapes) std::printf(" %19s", sh.name);
  std::printf("\n");
  std::vector<Reference> references = {{0, 0}, {2048, 8}, {512, 8}};
  for (int i = 2; i + 1 < argc; i += 2) references.push_back({std::atoll(argv[i]), std::atoll(argv[i + 1])});
  for (const Reference ref : references) {
    Blas blas;
    if (ref.rows > 0) blas.set_invariant(true, ref.rows, ref.batch);
    char name[48];
    if (ref.rows > 0) {
      std::snprintf(name, sizeof name, "reference %lld x %lld", static_cast<long long>(ref.rows), static_cast<long long>(ref.batch));
    } else {
      std::snprintf(name, sizeof name, "the call's own choice");
    }
    std::printf("%-22s", name);
    for (const Shape& sh : shapes) {
      const int64_t pitch = (sh.keys + 7) / 8 * 8;
      std::vector<DeviceBuffer> k, v;
      const int copies = sh.rows > 4000 ? 2 : kLayers;
      for (int l = 0; l < copies; ++l) {
        k.push_back(random_bf16(static_cast<size_t>(sh.batch * sh.keys * HD), 1.0f, static_cast<uint64_t>(l)));
        v.push_back(random_bf16(static_cast<size_t>(sh.batch * sh.keys * HD), 1.0f, static_cast<uint64_t>(50 + l)));
      }
      DeviceBuffer q = random_bf16(static_cast<size_t>(sh.batch * sh.rows * HD), 1.0f, 7);
      DeviceBuffer logits(static_cast<size_t>(sh.batch * sh.rows * pitch) * 2), probs = random_bf16(static_cast<size_t>(sh.batch * sh.rows * pitch), 1e-3f, 9);
      DeviceBuffer out(static_cast<size_t>(sh.batch * sh.rows * HD) * 2);
      blas.set_samples(sh.batch);
      double t_logits = -1.0, t_mix = -1.0;
      try {
        t_logits = time_us(sh.rows > 4000 ? 3 : reps, [&](int l) {
          blas.matmul(DType::BF16, DType::BF16, false, q.data(), sh.rows, HD, HD, sh.rows * HD, true, k[l % copies].data(), sh.keys, HD, HD, sh.keys * HD,
                      logits.data(), pitch, sh.rows * pitch, sh.batch);
        });
        t_mix = time_us(sh.rows > 4000 ? 3 : reps, [&](int l) {
          blas.matmul(DType::BF16, false, probs.data(), sh.rows, sh.keys, pitch, sh.rows * pitch, false, v[l % copies].data(), sh.keys, HD, HD, sh.keys * HD,
                      out.data(), HD, sh.rows * HD, sh.batch);
        });
      } catch (const std::exception& e) {
        cuda_synchronize();
      }
      std::printf(" %8.1f /%8.1f ", t_logits, t_mix);
    }
    std::printf("\n");
  }
  return 0;
}
