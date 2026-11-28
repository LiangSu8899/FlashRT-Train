// A sample's forward must not depend on the batch it is computed in.
// A rollout computes a sample at the rollout's width; a trainer recomputes it inside a batch of another size and
// composition. With the GEMMs on their heuristic algorithms the two differ in every element (cuBLASLt picks by row
// count); with Blas::set_invariant every sample of every batch must be the bits of the sample computed alone. The test
// runs the training forward on single samples and on batches of other sizes and orders, and compares each sample's
// prefix embeddings, a mid-depth residual stream and the action head's output with its alone result.
// Usage: test_width_invariance model.safetensors [--heuristic] [--reference-rows N] [--reference-batch N] [--samples N]
// Exit code 0 when every batched sample is bit-identical to its alone result (--heuristic: reports only).
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <random>
#include <string>
#include <vector>

#include "core/arena.h"
#include "core/blas.h"
#include "core/cuda_buffer.h"
#include "core/weights.h"
#include "host_form.h"
#include "models/pi05/step.h"
#include "synthetic_samples.h"

using namespace flashrt_train;
using namespace flashrt_train::pi05;

namespace {

using Captured = std::map<std::string, std::vector<uint8_t>>;  // name -> the tensor's bytes, batch-major

}  // namespace

int main(int argc, char** argv) {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  if (argc < 2) {
    std::fprintf(stderr, "usage: %s model.safetensors [--heuristic] [--reference-rows N] [--reference-batch N] [--samples N]\n", argv[0]);
    return 2;
  }
  bool heuristic = false;
  int64_t reference_rows = 0, reference_batch = 0, count = 8;
  int64_t reference_width = -1;  // -1: the library's (FRT_TRAIN_GEMM_REFERENCE_WIDTH, else the fixed reference)
  for (int i = 2; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--heuristic") heuristic = true;
    if (arg == "--reference-rows" && i + 1 < argc) reference_rows = std::atoll(argv[++i]);
    if (arg == "--reference-batch" && i + 1 < argc) reference_batch = std::atoll(argv[++i]);
    if (arg == "--reference-width" && i + 1 < argc) reference_width = std::atoll(argv[++i]);
    if (arg == "--samples" && i + 1 < argc) count = std::atoll(argv[++i]);
  }
  const HostForm form = HostForm::from_env();
  const Config config = form.config;
  if (config.image_frames != 1 || config.soft_prompt_tokens != 0) {
    std::fprintf(stderr, "test_width_invariance covers the plain tower without a soft prompt\n");
    return 2;
  }
  const auto objective_ptr = form.make_objective();
  const Objective& objective = *objective_ptr;
  auto weights = form.load_weights(argv[1], objective);
  const int64_t S = config.suffix_len, A = weights.get("model.action_out_proj.weight").shape[0], T = config.text_tokens;
  std::vector<Sample> samples;
  for (int64_t id = 0; id < count; ++id) samples.push_back(make_sample(id, T, S, A));

  Blas blas;
  if (reference_rows > 0 || reference_batch > 0) {  // a fixed reference of the caller's for every pinned call
    blas.set_invariant(!heuristic, reference_rows > 0 ? reference_rows : Blas::kReferenceRows, reference_batch > 0 ? reference_batch : Blas::kReferenceBatch);
  } else {
    blas.set_invariant(!heuristic);
  }
  if (reference_width >= 0) blas.set_reference_width(reference_width);
  Arena arena(cuda_free_bytes() - (static_cast<size_t>(1024) << 20));
  Forward forward(weights, blas, arena, config, objective);
  const std::vector<std::string> names = {"prefix_embs", "joint.8.prefix_out", "joint.8.suffix_out", "action_out.0"};
  auto run = [&](const std::vector<int64_t>& ids, double* ms) {
    Batch batch = make_batch(samples, ids, T, S, A);
    Captured captured;
    const auto capture = [&](const std::string& name, const DTensor& t) {
      for (const auto& wanted : names) {
        if (name != wanted) continue;
        std::vector<uint8_t> host(t.nbytes());
        copy_device_to_host(host.data(), t.data, host.size());
        captured[name] = std::move(host);
      }
    };
    const size_t mark = arena.mark();
    forward.run(batch.in, capture);
    arena.release(mark);
    if (ms) {  // a second run without captures, timed
      cuda_synchronize();
      const auto t0 = std::chrono::steady_clock::now();
      forward.run(batch.in);
      cuda_synchronize();
      *ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
      arena.release(mark);
    }
    return captured;
  };

  std::printf("%s; GEMM algorithms: %s", form.describe().c_str(), heuristic ? "heuristic (per shape)" : "invariant");
  if (!heuristic && blas.reference_width() > 0) {
    std::printf(" (reference width %lld samples)", static_cast<long long>(blas.reference_width()));
  } else if (!heuristic) {
    std::printf(" (reference %lld rows, batch %lld)", static_cast<long long>(reference_rows), static_cast<long long>(reference_batch));
  }
  std::printf("\n");
  std::vector<Captured> alone;
  double alone_ms = 0.0;
  for (int64_t id = 0; id < count; ++id) {
    double ms = 0.0;
    alone.push_back(run({id}, &ms));
    alone_ms += ms;
  }
  std::printf("alone: %lld samples, forward %.1f ms per sample\n", static_cast<long long>(count), alone_ms / count);

  std::vector<std::vector<int64_t>> batches = {{0, 1}, {1, 0}, {0, 1, 2}, {0, 1, 2, 3}, {3, 1, 0, 2}};
  if (count >= 8) {
    batches.push_back({5, 0, 7, 2, 1});
    batches.push_back({0, 1, 2, 3, 4, 5, 6, 7});
    batches.push_back({7, 3, 5, 1, 6, 2, 4, 0});
  }
  int variant = 0;
  for (const auto& ids : batches) {
    double ms = 0.0;
    const Captured batched = run(ids, &ms);
    std::string label;
    for (int64_t id : ids) label += (label.empty() ? "" : ",") + std::to_string(id);
    std::printf("batch {%s}: forward %.1f ms (%.1f per sample);", label.c_str(), ms, ms / ids.size());
    for (const auto& name : names) {
      const auto& all = batched.at(name);
      const size_t per = all.size() / ids.size();
      size_t differing = 0, total = 0;
      for (size_t row = 0; row < ids.size(); ++row) {
        const auto& ref = alone[ids[row]].at(name);
        const size_t elem = name == "action_out.0" ? ref.size() / static_cast<size_t>(S * A) : 2;
        for (size_t i = 0; i < per; i += elem) differing += std::memcmp(all.data() + row * per + i, ref.data() + i, elem) != 0;
        total += per / elem;
      }
      variant += differing != 0;
      std::printf(" %s %zu/%zu", name.c_str(), differing, total);
    }
    std::printf("\n");
  }
  std::printf("%s: %d of %zu (batch, tensor) cells differ from the samples alone\n", variant ? (heuristic ? "VARIANT" : "FAIL") : "PASS", variant,
              batches.size() * names.size());
  return variant && !heuristic ? 1 : 0;
}
