// Step timing for the C++ trainer on synthetic inputs (same distribution as the reference dump: random uint8 images,
// random tokens with padding, random actions and noise). Reports per-phase medians after warmup.
// --cuda-graph: the warmup steps run eagerly, the next step captures forward + backward as a device graph (not timed) and
// later steps replay it after prepare(); "fwd" then times forward + backward together.
// Usage: bench_step model.safetensors [batch=1] [steps=6] [warmup=2] [--no-optimizer] [--save-activations]
//        [--activation-budget-gib X|auto] [--arena-margin-mib N] [--cuda-graph] [--dynamic-text] [--text-valid N] [--text-bucket N]
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include "core/arena.h"
#include "core/blas.h"
#include "core/build_info.h"
#include "core/cuda_buffer.h"
#include "kernels/kernels.h"
#include "core/optimizer.h"
#include "core/profile.h"
#include "core/step_graph.h"
#include "host_form.h"
#include "models/pi05/flow_matching.h"
#include "models/pi05/step.h"
#include "core/weights.h"

using namespace flashrt_train;
using namespace flashrt_train::pi05;
using Clock = std::chrono::steady_clock;

namespace {

double ms_since(Clock::time_point start) {
  cuda_synchronize();
  return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

double median(std::vector<double> v) {
  if (v.empty()) return 0.0;
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}

}  // namespace

int main(int argc, char** argv) {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  if (argc < 2) {
    std::fprintf(stderr, "usage: %s model.safetensors [batch] [steps] [warmup] [--no-optimizer]\n", argv[0]);
    return 2;
  }
  const int64_t batch = argc > 2 ? std::atoll(argv[2]) : 1;
  const int steps = argc > 3 ? std::atoi(argv[3]) : 6;
  const int warmup = argc > 4 ? std::atoi(argv[4]) : 2;
  bool use_optimizer = true, auto_budget = false, cuda_graph = false;
  bool dynamic_text = false;
  // synthetic prompts: valid tokens per sample; 0: text_valid_base - 17 * b, at least 16 (the reference dump tool's and
  // the host benchmark's pattern is --text-valid-base 160)
  int64_t text_valid = 0, text_bucket = 1, text_valid_base = 240;
  size_t activation_budget = 0, arena_margin = static_cast<size_t>(768) << 20;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--no-optimizer") use_optimizer = false;
    if (arg == "--cuda-graph") cuda_graph = true;
    if (arg == "--dynamic-text") dynamic_text = true;
    if (arg == "--text-valid" && i + 1 < argc) text_valid = std::atoll(argv[i + 1]);
    if (arg == "--text-valid-base" && i + 1 < argc) text_valid_base = std::atoll(argv[i + 1]);
    if (arg == "--text-bucket" && i + 1 < argc) text_bucket = std::atoll(argv[i + 1]);
    if (arg == "--arena-margin-mib" && i + 1 < argc) arena_margin = static_cast<size_t>(std::atoll(argv[++i])) << 20;
    if (arg == "--save-activations") activation_budget = Step::kSaveEverything;
    if (arg == "--activation-budget-gib" && i + 1 < argc) {
      const std::string value = argv[++i];
      if (value == "auto") {
        auto_budget = true;
      } else {
        activation_budget = static_cast<size_t>(std::atof(value.c_str()) * 1073741824.0);
      }
    }
  }

  const BuildInfo build = build_info();
  std::printf("%s\n", build.header().c_str());
  if (!build.native()) {
    std::fprintf(stderr, "the engine's kernels are not native code for this device (built for %s): build for it\n", build.cuda_archs.c_str());
    return 3;
  }

  std::unique_ptr<StepGraph> graph;
  if (cuda_graph) graph = std::make_unique<StepGraph>();  // its stream becomes the compute stream for everything below
  const HostForm form0 = HostForm::from_env();
  const Config model_config = form0.config;
  const HostForm form = HostForm::from_env();
  const auto objective_ptr = form.make_objective();
  const Objective& objective = *objective_ptr;
  auto weights = form.load_weights(argv[1], objective);
  std::mt19937 rng(1234);

  // synthetic inputs
  const int64_t S = model_config.suffix_len, A = weights.get("model.action_out_proj.weight").shape[0], T = model_config.text_tokens;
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
      const int64_t valid = text_valid > 0 ? text_valid : std::max<int64_t>(16, text_valid_base - 17 * b);
      for (int64_t t = 0; t < T; ++t) {
        const bool on = t < valid;
        in.lang_masks[b * T + t] = on;
        tokens[b * T + t] = on ? token(rng) : 0;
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
  std::unique_ptr<FlatAdamW> optimizer;
  if (use_optimizer) optimizer = std::make_unique<FlatAdamW>(weights, config);
  const size_t free_bytes = cuda_free_bytes();
  const size_t arena_bytes = free_bytes - arena_margin;
  Arena arena(arena_bytes);
  Step trainer(weights, blas, arena, model_config, objective);
  trainer.set_activation_budget(activation_budget);
  trainer.set_dynamic_text(dynamic_text, text_bucket);
  std::printf("batch %lld, optimizer %s, arena %.2f GiB, activation budget %s\n", static_cast<long long>(batch), use_optimizer ? "on" : "off",
              arena_bytes / 1073741824.0, auto_budget ? "auto" : activation_budget == Step::kSaveEverything ? "everything"
                                                                                                                   : std::to_string(activation_budget).c_str());

  std::vector<double> fwd, bwd, clip, opt, total;
  StepState captured;  // graph mode: the captured step's state (the addresses every replay uses)
  for (int step = 0; step < steps; ++step) {
    const bool replay = graph && step >= warmup;
    cuda_synchronize();
    const auto t0 = Clock::now();
    const size_t mark = arena.mark();
    double loss = 0.0, t_fwd = 0.0, t_bwd = 0.0;
    if (!replay) {
      StepState state;
      loss = trainer.forward(in, state).loss_mean;
      t_fwd = ms_since(t0);
      const auto t1 = Clock::now();
      trainer.backward(in, state, grads);
      if (step == 0 && !trainer.unproduced_gradients().empty()) {
        std::printf("gradients without a producer (zeroed):");
        for (const auto& name : trainer.unproduced_gradients()) std::printf(" %s", name.c_str());
        std::printf("\n");
      }
      t_bwd = ms_since(t1);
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
      } else if (state.mask_a.data != captured.mask_a.data) {
        std::fprintf(stderr, "prepare() tensors moved since the capture\n");
        return 1;
      }
      graph->launch();
      loss = trainer.loss_mean(captured);
      t_fwd = ms_since(t0);  // forward + backward: one graph launch
    }
    arena.release(mark);
    double t_clip = 0, t_opt = 0;
    if (optimizer) {
      const auto t2 = Clock::now();
      const auto c = optimizer->clip(grads);
      t_clip = ms_since(t2);
      const auto t3 = Clock::now();
      optimizer->step(grads, lr_at(config, step));
      t_opt = ms_since(t3);
      (void)c;
    }
    const double t_total = ms_since(t0);
    std::printf("step %d: loss %.6f total %.1f ms (fwd %.1f, bwd %.1f, clip %.1f, adamw %.1f), arena peak %.2f GiB, kept %.2f GiB\n", step,
                loss, t_total, t_fwd, t_bwd, t_clip, t_opt, arena.peak() / 1073741824.0,
                trainer.plan_activations(batch).bytes / 1073741824.0);
    if (auto_budget && step == 0) {
      // The first step recomputes everything; the rest of the arena above its peak goes to kept activations.
      const size_t margin = static_cast<size_t>(512) << 20;
      const size_t budget = arena.capacity() > arena.peak() + margin ? arena.capacity() - arena.peak() - margin : 0;
      trainer.set_activation_budget(budget);
      const auto plan = trainer.plan_activations(batch);
      const auto kept = [](const std::vector<bool>& v) { return static_cast<int>(std::count(v.begin(), v.end(), true)); };
      std::printf("auto activation budget %.2f GiB (plan keeps %.2f GiB: joint cores %d/%zu, VLM MLPs %d/%zu, SigLIP layers %d/%zu, logits %d/%zu)\n",
                  budget / 1073741824.0, plan.bytes / 1073741824.0, kept(plan.joint_core), plan.joint_core.size(), kept(plan.joint_mlp),
                  plan.joint_mlp.size(), kept(plan.siglip), plan.siglip.size(), kept(plan.joint_logits), plan.joint_logits.size());
    }
    if (step + 1 == warmup) profile::reset();
    if (graph ? step > warmup : step >= warmup) {
      fwd.push_back(t_fwd);
      bwd.push_back(t_bwd);
      clip.push_back(t_clip);
      opt.push_back(t_opt);
      total.push_back(t_total);
    }
  }
  std::printf("median over %zu steps: total %.1f ms | fwd %.1f | bwd %.1f | clip %.1f | adamw %.1f | prefix %lld%s\n", total.size(),
              median(total), median(fwd), median(bwd), median(clip), median(opt), static_cast<long long>(trainer.prefix_len()),
              graph ? " (cuda graph: fwd = forward + backward)" : "");
  if (profile::enabled()) profile::report(static_cast<double>(total.size()));
  return 0;
}
