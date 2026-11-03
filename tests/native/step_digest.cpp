// Bit-exact fingerprint of full training steps on synthetic inputs (same distribution as bench_step): per-step loss and
// gradient norm bits, then FNV-1a hashes of every in-graph parameter's last gradient and updated value, and of the
// AdamW states. Two builds that print the same digest compute the same steps bit for bit, so an optimization of the
// kernels or of the step schedule is checked against the gated implementation without the eager reference.
// --cuda-graph: step 0 runs eagerly (warming plans and scratch), step 1 captures forward + backward as a device graph and
// every later step replays it after prepare(); the digest must match the eager run's.
// Usage: step_digest model.safetensors [batch=1] [steps=2] [--activation-budget-gib X|everything] [--arena-margin-mib N]
//        [--cuda-graph] [--dynamic-text] [--text-valid N] [--text-bucket N]
#include <algorithm>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include "core/arena.h"
#include "core/blas.h"
#include "core/cuda_buffer.h"
#include "kernels/kernels.h"
#include "core/optimizer.h"
#include "core/step_graph.h"
#include "host_form.h"
#include "models/pi05/flow_matching.h"
#include "models/pi05/step.h"
#include "core/weights.h"

using namespace flashrt_train;
using namespace flashrt_train::pi05;

namespace {

uint64_t fnv1a(const uint8_t* data, size_t n, uint64_t h = 1469598103934665603ull) {
  for (size_t i = 0; i < n; ++i) h = (h ^ data[i]) * 1099511628211ull;
  return h;
}

uint64_t device_hash(const void* ptr, size_t nbytes, std::vector<uint8_t>& host) {
  host.resize(nbytes);
  copy_device_to_host(host.data(), ptr, nbytes);
  return fnv1a(host.data(), nbytes);
}

uint64_t bits(double v) {
  uint64_t u;
  std::memcpy(&u, &v, sizeof u);
  return u;
}

}  // namespace

int main(int argc, char** argv) {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  if (argc < 2) {
    std::fprintf(stderr, "usage: %s model.safetensors [batch] [steps] [--activation-budget-gib X|everything] [--arena-margin-mib N]\n", argv[0]);
    return 2;
  }
  const int64_t batch = argc > 2 && argv[2][0] != '-' ? std::atoll(argv[2]) : 1;
  const int steps = argc > 3 && argv[3][0] != '-' ? std::atoi(argv[3]) : 2;
  size_t activation_budget = 0, arena_margin = static_cast<size_t>(768) << 20;
  bool cuda_graph = false;
  bool dynamic_text = false;
  int64_t text_valid = 0, text_bucket = 1;  // synthetic prompts: valid tokens per sample (0: 240 - 17 * b, at least 16)
  for (int i = 1; i < argc; ++i) cuda_graph |= std::string(argv[i]) == "--cuda-graph";
  for (int i = 1; i < argc; ++i) dynamic_text |= std::string(argv[i]) == "--dynamic-text";
  for (int i = 1; i + 1 < argc; ++i) {
    if (std::string(argv[i]) == "--text-valid") text_valid = std::atoll(argv[i + 1]);
    if (std::string(argv[i]) == "--text-bucket") text_bucket = std::atoll(argv[i + 1]);
  }
  for (int i = 1; i + 1 < argc; ++i) {
    const std::string arg = argv[i], value = argv[i + 1];
    if (arg == "--activation-budget-gib") {
      activation_budget = value == "everything" ? Step::kSaveEverything : static_cast<size_t>(std::atof(value.c_str()) * 1073741824.0);
    }
    if (arg == "--arena-margin-mib") arena_margin = static_cast<size_t>(std::atoll(value.c_str())) << 20;
  }

  std::unique_ptr<StepGraph> graph;
  if (cuda_graph) graph = std::make_unique<StepGraph>();  // its stream becomes the compute stream for everything below
  const HostForm form0 = HostForm::from_env();
  const Config model_config = form0.config;
  const HostForm form = HostForm::from_env();
  const auto objective_ptr = form.make_objective();
  const Objective& objective = *objective_ptr;
  auto weights = ModelWeights::load(argv[1], HostForm::out_of_graph_fn(objective), param_dtype_fn(model_config.profile), 64, shadow_fn(model_config.profile));

  // synthetic inputs, same distribution and seed as bench_step
  const int64_t S = model_config.suffix_len, A = weights.get("model.action_out_proj.weight").shape[0], T = model_config.text_tokens;
  std::mt19937 rng(1234);
  StepInputs in;
  in.batch = batch;
  if (model_config.soft_prompt_tokens > 0) {  // soft prompt: one dataset id per sample, cycling through the prompt table
    const int64_t rows = weights.get("model.soft_prompt_embeddings").shape[0];
    in.dataset_id.resize(batch);
    for (int64_t b = 0; b < batch; ++b) in.dataset_id[b] = b % rows;
  }
  std::vector<DeviceBuffer> keep;
  for (int cam = 0; cam < 3; ++cam) {
    std::uniform_int_distribution<int> pixel(0, 255);
    const int64_t frames = model_config.image_frames;  // image history: frames per camera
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
      const int64_t valid = text_valid > 0 ? text_valid : std::max<int64_t>(16, 240 - 17 * b);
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
  kernels::zero_bytes(grads.data(), static_cast<int64_t>(grads.nbytes()));  // once: the backward writes every gradient, padding stays zero
  AdamWConfig config = form0.adamw_config();
  FlatAdamW optimizer(weights, config);
  Arena arena(cuda_free_bytes() - arena_margin);
  Step trainer(weights, blas, arena, model_config, objective);
  trainer.set_activation_budget(activation_budget);
  trainer.set_dynamic_text(dynamic_text, text_bucket);

  std::printf("digest batch %lld steps %d budget %s%s\n", static_cast<long long>(batch), steps,
              activation_budget == Step::kSaveEverything ? "everything" : std::to_string(activation_budget).c_str(),
              cuda_graph ? " cuda-graph" : "");
  StepState captured;  // the captured step's state: the addresses every replay reads and writes
  for (int step = 0; step < steps; ++step) {
    const size_t mark = arena.mark();
    double loss = 0.0;
    if (!graph || step == 0) {
      StepState state;
      loss = trainer.forward(in, state).loss_mean;
      trainer.backward(in, state, grads);
    } else {
      StepState state;
      trainer.prepare(in, state);
      if (!graph->captured()) {
        state.defer_loss_read = true;
        graph->capture([&] {
          trainer.forward(in, state);
          trainer.backward(in, state, grads);
        });
        captured = state;
      } else if (state.mask_a.data != captured.mask_a.data || state.embed_unique_count.data != captured.embed_unique_count.data) {
        std::fprintf(stderr, "prepare() tensors moved since the capture\n");
        return 1;
      }
      graph->launch();
      loss = trainer.loss_mean(captured);
    }
    arena.release(mark);
    const auto clip = optimizer.clip(grads);
    optimizer.step(grads, lr_at(config, step));
    cuda_synchronize();
    std::printf("step %d loss %016" PRIx64 " (%.9f) grad_norm %016" PRIx64 " (%.6f) coefficient %08x\n", step, bits(loss), loss,
                bits(clip.total_norm_fp64), clip.total_norm_fp64, [&] {
                  uint32_t u;
                  std::memcpy(&u, &clip.coefficient, sizeof u);
                  return u;
                }());
  }

  std::vector<uint8_t> host;
  uint64_t all_grads = 1469598103934665603ull, all_params = all_grads;
  int64_t in_graph = 0;
  for (const ParamView& p : weights.params()) {
    if (!p.in_graph) continue;
    ++in_graph;
    const uint64_t g = device_hash(static_cast<char*>(grads.data()) + p.grad_offset, p.nbytes, host);
    const uint64_t v = device_hash(weights.device_ptr(p), p.nbytes, host);
    all_grads = fnv1a(reinterpret_cast<const uint8_t*>(&g), sizeof g, all_grads);
    all_params = fnv1a(reinterpret_cast<const uint8_t*>(&v), sizeof v, all_params);
    std::printf("param %s grad %016" PRIx64 " value %016" PRIx64 "\n", p.name.c_str(), g, v);
  }
  const uint64_t m = device_hash(optimizer.exp_avg().data(), optimizer.exp_avg().nbytes(), host);
  const uint64_t v2 = device_hash(optimizer.exp_avg_sq().data(), optimizer.exp_avg_sq().nbytes(), host);
  std::printf("summary in_graph %lld grads %016" PRIx64 " params %016" PRIx64 " exp_avg %016" PRIx64 " exp_avg_sq %016" PRIx64 "\n",
              static_cast<long long>(in_graph), all_grads, all_params, m, v2);
  return 0;
}
