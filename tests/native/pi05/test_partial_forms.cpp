// Partial-parameter forms against the full step: the gradients of the parameters that train under FRT_TRAIN_FROZEN
// are formed by the same kernels as in the full step, so they are expected bit for bit (the restricted attention
// backward of a frozen VLM half is the one place where a GEMM runs over fewer rows and may accumulate in another order:
// read as a one-code difference). Also times the two backwards on the same batch.
//
//   FRT_TRAIN_FROZEN=paligemma. test_partial_forms model.safetensors [batch]
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <random>
#include <string>
#include <vector>

#include "core/arena.h"
#include "core/blas.h"
#include "core/cuda_buffer.h"
#include "core/weights.h"
#include "host_form.h"
#include "kernels/kernels.h"
#include "models/pi05/step.h"

using namespace flashrt_train;
using namespace flashrt_train::pi05;

namespace {

struct Synthetic {
  StepInputs in;
  std::vector<DeviceBuffer> keep;
};

Synthetic make_inputs(int64_t batch, const Config& model_config, int64_t A) {
  std::mt19937 rng(1234);
  Synthetic s;
  StepInputs& in = s.in;
  const int64_t T = model_config.text_tokens, S = model_config.suffix_len;
  in.batch = batch;
  for (int cam = 0; cam < 3; ++cam) {
    std::uniform_int_distribution<int> pixel(0, 255);
    std::vector<uint16_t> host(batch * 3 * arch::kImage * arch::kImage);
    for (auto& v : host) v = f32_to_bf16(static_cast<float>(pixel(rng)) / 255.0f * 2.0f - 1.0f);
    s.keep.emplace_back(host.size() * 2);
    copy_host_to_device(s.keep.back().data(), host.data(), host.size() * 2);
    in.images[cam] = {s.keep.back().data(), {batch, 1, 3, arch::kImage, arch::kImage}, DType::BF16};
  }
  {
    std::uniform_int_distribution<int64_t> token(1, 257151);
    std::vector<int64_t> tokens(batch * T);
    in.lang_masks.assign(batch * T, 0);
    for (int64_t b = 0; b < batch; ++b) {
      const int64_t valid = std::max<int64_t>(16, 240 - 17 * b);
      for (int64_t t = 0; t < T; ++t) {
        const bool on = t < valid;
        in.lang_masks[b * T + t] = on;
        tokens[b * T + t] = on ? token(rng) : 0;
      }
    }
    s.keep.emplace_back(tokens.size() * sizeof(int64_t));
    copy_host_to_device(s.keep.back().data(), tokens.data(), tokens.size() * sizeof(int64_t));
    in.lang_tokens = {s.keep.back().data(), {batch, T}, DType::I64};
  }
  {
    std::normal_distribution<float> normal(0.0f, 1.0f);
    std::vector<uint16_t> actions(batch * S * A);
    std::vector<float> noise(batch * S * A);
    for (auto& v : actions) v = f32_to_bf16(normal(rng));
    for (auto& v : noise) v = normal(rng);
    s.keep.emplace_back(actions.size() * 2);
    copy_host_to_device(s.keep.back().data(), actions.data(), actions.size() * 2);
    in.actions = {s.keep.back().data(), {batch, S, A}, DType::BF16};
    s.keep.emplace_back(noise.size() * sizeof(float));
    copy_host_to_device(s.keep.back().data(), noise.data(), noise.size() * sizeof(float));
    in.noise = {s.keep.back().data(), {batch, S, A}, DType::F32};
    std::gamma_distribution<float> g_a(1.5f, 1.0f), g_b(1.0f, 1.0f);
    in.time.resize(batch);
    for (auto& t : in.time) {
      const float x = g_a(rng), y = g_b(rng);
      t = x / (x + y) * 0.999f + 0.001f;
    }
  }
  return s;
}

struct Run {
  double loss = 0.0;
  double backward_ms = 0.0, forward_ms = 0.0;
  std::vector<uint8_t> grads;                          // the gradient layout
  std::map<std::string, std::pair<size_t, size_t>> at;  // name -> (offset, nbytes) of each in-graph parameter
  std::map<std::string, DType> dtype;
  size_t in_graph = 0;
};

Run run(const HostForm& form, const std::string& checkpoint, int64_t batch) {
  const auto objective_ptr = form.make_objective();
  const Objective& objective = *objective_ptr;
  auto weights = form.load_weights(checkpoint, objective);
  const int64_t A = weights.get("model.action_out_proj.weight").shape[0];
  Synthetic s = make_inputs(batch, form.config, A);
  Blas blas;
  DeviceBuffer grads(weights.grad_total_bytes());
  kernels::zero_bytes(grads.data(), static_cast<int64_t>(grads.nbytes()));
  Arena arena(cuda_free_bytes() - (static_cast<size_t>(1) << 30));
  Step trainer(weights, blas, arena, form.config, objective);
  trainer.set_activation_budget(Step::kAutoBudget);
  Run r;
  for (int step = 0; step < 3; ++step) {  // the first step calibrates the activation budget; the last is timed
    const size_t mark = arena.mark();
    StepState state;
    cuda_synchronize();
    const auto t0 = std::chrono::steady_clock::now();
    r.loss = trainer.forward(s.in, state).loss_mean;
    cuda_synchronize();
    const auto t1 = std::chrono::steady_clock::now();
    trainer.backward(s.in, state, grads);
    cuda_synchronize();
    const auto t2 = std::chrono::steady_clock::now();
    r.forward_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    r.backward_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
    arena.release(mark);
  }
  r.grads.resize(grads.nbytes());
  copy_device_to_host(r.grads.data(), grads.data(), grads.nbytes());
  for (const auto& p : weights.params()) {
    if (!p.in_graph) continue;
    ++r.in_graph;
    r.at[p.name] = {p.grad_offset, p.nbytes};
    r.dtype[p.name] = p.dtype;
  }
  std::printf("  %s: %zu in-graph parameters, loss %.9f, forward %.1f ms, backward %.1f ms, arena peak %.2f GiB, kept %.2f GiB\n",
              form.frozen.empty() ? "full" : "partial", r.in_graph, r.loss, r.forward_ms, r.backward_ms, arena.peak() / 1073741824.0,
              trainer.plan_activations(batch).bytes / 1073741824.0);
  return r;
}

std::string group_of(const std::string& name) {
  if (name.find("vision_tower") != std::string::npos) return "vision tower";
  if (name.find("multi_modal_projector") != std::string::npos) return "projector";
  if (name.find("language_model") != std::string::npos) return "language model";
  if (name.find("gemma_expert") != std::string::npos) return "action expert";
  return "projections";
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: FRT_TRAIN_FROZEN=<fragments> %s model.safetensors [batch]\n", argv[0]);
    return 2;
  }
  const int64_t batch = argc > 2 ? std::atoll(argv[2]) : 1;
  const HostForm partial = HostForm::from_env();
  if (partial.frozen.empty() || !partial.adapter.empty()) {
    std::fprintf(stderr, "FRT_TRAIN_FROZEN must name the frozen parameters (an adapter form is judged against the host's dump instead)\n");
    return 2;
  }
  HostForm full = partial;
  full.frozen.clear();
  std::printf("partial form: %s\nbatch %lld\n", partial.describe().c_str(), static_cast<long long>(batch));
  const Run a = run(full, argv[1], batch);
  const Run b = run(partial, argv[1], batch);

  int failures = 0;
  std::printf("loss: full %.9f partial %.9f %s\n", a.loss, b.loss, a.loss == b.loss ? "(identical)" : "(DIFFERENT)");
  if (a.loss != b.loss) ++failures;
  struct Group {
    size_t params = 0, identical = 0, elements = 0, differing = 0, beyond_one_code = 0;
    double max_rel = 0.0;
    std::string worst;
  };
  std::map<std::string, Group> groups;
  for (const auto& [name, where] : b.at) {
    const auto it = a.at.find(name);
    if (it == a.at.end()) {
      std::printf("[FAIL] %s trains in the partial form but not in the full one\n", name.c_str());
      ++failures;
      continue;
    }
    Group& g = groups[group_of(name)];
    ++g.params;
    const uint8_t* pa = a.grads.data() + it->second.first;
    const uint8_t* pb = b.grads.data() + where.first;
    const size_t nbytes = where.second;
    if (std::equal(pa, pa + nbytes, pb)) {
      ++g.identical;
      g.elements += nbytes / (b.dtype.at(name) == DType::F32 ? 4 : 2);
      continue;
    }
    const DType dt = b.dtype.at(name);
    const size_t n = nbytes / (dt == DType::F32 ? 4 : 2);
    double max_abs = 0.0, max_diff = 0.0;
    size_t differing = 0, beyond = 0;
    for (size_t i = 0; i < n; ++i) {
      double va, vb;
      if (dt == DType::F32) {
        va = reinterpret_cast<const float*>(pa)[i];
        vb = reinterpret_cast<const float*>(pb)[i];
      } else {
        va = bf16_to_f32(reinterpret_cast<const uint16_t*>(pa)[i]);
        vb = bf16_to_f32(reinterpret_cast<const uint16_t*>(pb)[i]);
      }
      max_abs = std::max(max_abs, std::fabs(va));
      if (va != vb) {
        ++differing;
        max_diff = std::max(max_diff, std::fabs(va - vb));
        // one code of the full step's value (bf16: 2^-8 relative; fp32: 2^-23)
        const double code = std::fabs(va) * (dt == DType::F32 ? 1.1920929e-7 : 7.8125e-3);
        if (std::fabs(va - vb) > code) ++beyond;
      }
    }
    g.elements += n;
    g.differing += differing;
    g.beyond_one_code += beyond;
    const double rel = max_abs > 0 ? max_diff / max_abs : 0.0;
    if (rel > g.max_rel) {
      g.max_rel = rel;
      g.worst = name;
    }
  }
  std::printf("gradients of the trainable parameters, partial form against the full step:\n");
  for (const auto& [group, g] : groups) {
    std::printf("  %-16s %4zu params, %4zu identical; of %zu elements %zu differ, %zu beyond one code of the full value; max |diff| / max |g| %.3e%s%s\n",
                group.c_str(), g.params, g.identical, g.elements, g.differing, g.beyond_one_code, g.max_rel, g.worst.empty() ? "" : " at ",
                g.worst.c_str());
  }
  std::printf("backward: full %.1f ms, partial %.1f ms (%.2fx); forward %.1f / %.1f ms\n", a.backward_ms, b.backward_ms,
              b.backward_ms > 0 ? a.backward_ms / b.backward_ms : 0.0, a.forward_ms, b.forward_ms);
  std::printf("%s\n", failures ? "FAIL" : "PASS");
  return failures ? 1 : 0;
}
