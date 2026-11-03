// Activation policies must not change the math: one training step on synthetic inputs with the backward recomputing
// layer internals and with the forward keeping them gives bit-identical losses and gradients. Also reports each
// policy's arena peak (activation memory per sample) and step time.
// Usage: test_activation_policy model.safetensors [batch=2]
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "core/arena.h"
#include "core/blas.h"
#include "core/cuda_buffer.h"
#include "host_form.h"
#include "models/pi05/flow_matching.h"
#include "models/pi05/step.h"
#include "core/weights.h"

using namespace flashrt_train;
using namespace flashrt_train::pi05;

int main(int argc, char** argv) {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  if (argc < 2) {
    std::fprintf(stderr, "usage: %s model.safetensors [batch]\n", argv[0]);
    return 2;
  }
  const int64_t batch = argc > 2 ? std::atoll(argv[2]) : 2;
  const HostForm form0 = HostForm::from_env();
  const Config config = form0.config;
  const HostForm form = HostForm::from_env();
  const auto objective_ptr = form.make_objective();
  const Objective& objective = *objective_ptr;
  auto weights = ModelWeights::load(argv[1], HostForm::out_of_graph_fn(objective), param_dtype_fn(config.profile), 64, shadow_fn(config.profile));

  // synthetic inputs, same distribution as bench_step
  const int64_t S = config.suffix_len, A = weights.get("model.action_out_proj.weight").shape[0], T = config.text_tokens;
  std::mt19937 rng(1234);
  StepInputs in;
  in.batch = batch;
  if (config.soft_prompt_tokens > 0) {  // soft prompt: one dataset id per sample, cycling through the prompt table
    const int64_t rows = weights.get("model.soft_prompt_embeddings").shape[0];
    in.dataset_id.resize(batch);
    for (int64_t b = 0; b < batch; ++b) in.dataset_id[b] = b % rows;
  }
  std::vector<DeviceBuffer> keep;
  for (int cam = 0; cam < 3; ++cam) {
    std::uniform_int_distribution<int> pixel(0, 255);
    const int64_t frames = config.image_frames;  // image history: frames per camera
    std::vector<uint16_t> host(batch * frames * 3 * arch::kImage * arch::kImage);
    for (auto& v : host) v = f32_to_bf16(static_cast<float>(pixel(rng)) / 255.0f * 2.0f - 1.0f);
    keep.emplace_back(host.size() * 2);
    copy_host_to_device(keep.back().data(), host.data(), host.size() * 2);
    in.images[cam] = {keep.back().data(), {batch, frames, 3, arch::kImage, arch::kImage}, DType::BF16};
  }
  {
    std::uniform_int_distribution<int64_t> token(1, 257151);
    std::vector<int64_t> tokens(batch * T);
    in.lang_masks.assign(batch * T, 0);
    for (int64_t b = 0; b < batch; ++b) {
      const int64_t valid = std::max<int64_t>(16, 240 - 17 * b);
      for (int64_t t = 0; t < T; ++t) {
        in.lang_masks[b * T + t] = t < valid;
        tokens[b * T + t] = t < valid ? token(rng) : 0;
      }
    }
    keep.emplace_back(tokens.size() * sizeof(int64_t));
    copy_host_to_device(keep.back().data(), tokens.data(), tokens.size() * sizeof(int64_t));
    in.lang_tokens = {keep.back().data(), {batch, T}, DType::I64};
  }
  {
    std::normal_distribution<float> normal(0.0f, 1.0f);
    std::vector<uint16_t> actions(batch * S * A);
    std::vector<float> noise(batch * S * A);
    for (auto& v : actions) v = f32_to_bf16(normal(rng));
    for (auto& v : noise) v = normal(rng);
    keep.emplace_back(actions.size() * 2);
    copy_host_to_device(keep.back().data(), actions.data(), actions.size() * 2);
    in.actions = {keep.back().data(), {batch, S, A}, DType::BF16};
    keep.emplace_back(noise.size() * sizeof(float));
    copy_host_to_device(keep.back().data(), noise.data(), noise.size() * sizeof(float));
    in.noise = {keep.back().data(), {batch, S, A}, DType::F32};
    // flow-matching sample times, the host's Beta(1.5, 1) draw mapped to (0, 1]
    std::gamma_distribution<float> g_a(1.5f, 1.0f), g_b(1.0f, 1.0f);
    in.time.resize(batch);
    for (auto& t : in.time) {
      const float x = g_a(rng), y = g_b(rng);
      t = x / (x + y) * 0.999f + 0.001f;
    }
  }

  Blas blas;
  DeviceBuffer grads(weights.grad_total_bytes());
  const size_t arena_bytes = cuda_free_bytes() - (static_cast<size_t>(768) << 20);
  Arena arena(arena_bytes);
  Step trainer(weights, blas, arena, config, objective);

  struct Result {
    double loss, ms;
    size_t peak, planned;
    std::vector<uint16_t> grads;
  };
  auto run = [&](size_t budget) {
    trainer.set_activation_budget(budget);
    Result r{};
    r.planned = trainer.plan_activations(batch).bytes;
    for (int rep = 0; rep < 3; ++rep) {  // first rep warms plans; report the last
      zero_device(grads.data(), grads.nbytes());
      cuda_synchronize();
      const auto t0 = std::chrono::steady_clock::now();
      const size_t mark = arena.mark();
      StepState state;
      r.loss = trainer.forward(in, state).loss_mean;
      trainer.backward(in, state, grads);
      state = StepState{};
      arena.release(mark);
      cuda_synchronize();
      r.ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }
    r.peak = arena.peak();
    r.grads.resize(grads.nbytes() / 2);
    copy_device_to_host(r.grads.data(), grads.data(), grads.nbytes());
    return r;
  };

  // Increasing budgets: the arena peak only grows, so each reading is that budget's own peak.
  const double gib = 1073741824.0;
  trainer.set_activation_budget(Step::kSaveEverything);
  const size_t everything = trainer.plan_activations(batch).bytes;
  const Result recompute = run(0);
  int failures = 0;
  std::printf("batch %lld | recompute everything: loss %.8f, fwd+bwd %.1f ms, arena peak %.2f GiB\n", static_cast<long long>(batch),
              recompute.loss, recompute.ms, recompute.peak / gib);
  for (const auto& [label, budget] : {std::pair<const char*, size_t>{"half budget", everything / 2}, {"save everything", everything}}) {
    const Result r = run(budget);
    size_t differing = 0;
    for (size_t i = 0; i < recompute.grads.size(); ++i) differing += recompute.grads[i] != r.grads[i];
    const bool ok = differing == 0 && r.loss == recompute.loss;
    failures += !ok;
    std::printf("[%s] %-15s planned %.2f GiB, arena peak %.2f GiB (+%.2f over recompute), fwd+bwd %.1f ms (%.1f%% faster); "
                "%zu of %zu gradient codes differ, loss %s\n",
                ok ? "PASS" : "FAIL", label, r.planned / gib, r.peak / gib, (r.peak - recompute.peak) / gib, r.ms,
                100.0 * (recompute.ms - r.ms) / recompute.ms, differing, recompute.grads.size(), r.loss == recompute.loss ? "identical" : "differs");
  }
  return failures == 0 ? 0 : 1;
}
