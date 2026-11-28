// Cutting the batch's unused text columns (Step::set_dynamic_text) must leave the step's math unchanged: every
// difference to the full text layout has to be bf16/fp32 rounding noise. The noise scale is calibrated like the M1/M2
// gates: the full layout with every valid prefix element moved by one bf16 code (sign at random). Compared on the valid
// rows: per-element loss, each joint layer's suffix output and valid prefix output, and every parameter gradient.
// Usage: test_dynamic_text model.safetensors [batch=2] [text_valid=0 (synthetic: five eighths of the text layout, 17 fewer per sample)]
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <random>
#include <stdexcept>
#include <string>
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

namespace {

// A device tensor's elements on the host, bf16 or fp32.
std::vector<double> values(const DTensor& t) {
  std::vector<double> out(static_cast<size_t>(t.numel()));
  if (t.dtype == DType::F32) {
    std::vector<float> h(out.size());
    copy_device_to_host(h.data(), t.data, t.nbytes());
    out.assign(h.begin(), h.end());
  } else if (t.dtype == DType::BF16) {
    std::vector<uint16_t> h(out.size());
    copy_device_to_host(h.data(), t.data, t.nbytes());
    for (size_t i = 0; i < h.size(); ++i) out[i] = bf16_to_f32(h[i]);
  } else {
    throw std::runtime_error("test_dynamic_text: a captured tensor is neither bf16 nor fp32");
  }
  return out;
}

double rel_l2(const std::vector<double>& ref, const std::vector<double>& other) {
  double num = 0, den = 0;
  for (size_t i = 0; i < ref.size(); ++i) {
    num += (ref[i] - other[i]) * (ref[i] - other[i]);
    den += ref[i] * ref[i];
  }
  return den > 0 ? std::sqrt(num / den) : 0.0;
}

}  // namespace

int main(int argc, char** argv) {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  if (argc < 2) {
    std::fprintf(stderr, "usage: %s model.safetensors [batch] [text_valid]\n", argv[0]);
    return 2;
  }
  const int64_t batch = argc > 2 ? std::atoll(argv[2]) : 2;
  const int64_t text_valid = argc > 3 ? std::atoll(argv[3]) : 0;
  const HostForm form0 = HostForm::from_env();
  const Config config = form0.config;
  const HostForm form = HostForm::from_env();
  const auto objective_ptr = form.make_objective();
  const Objective& objective = *objective_ptr;
  auto weights = form.load_weights(argv[1], objective);

  // synthetic inputs, same distribution as bench_step
  const int64_t S = config.suffix_len, A = weights.get("model.action_out_proj.weight").shape[0], T = config.text_tokens;
  const int64_t IMG = config.cameras * arch::kVisionTokens, DV = arch::kVlmDim, DE = arch::kExpertDim;
  if (text_valid > T) {
    std::fprintf(stderr, "text_valid %lld is more than the layout's %lld text tokens\n", static_cast<long long>(text_valid), static_cast<long long>(T));
    return 2;
  }
  std::mt19937 rng(1234);
  StepInputs in;
  in.batch = batch;
  if (config.soft_prompt_tokens > 0) {  // soft prompt: one dataset id per sample, cycling through the prompt table
    const int64_t rows = weights.get("model.soft_prompt_embeddings").shape[0];
    in.dataset_id.resize(batch);
    for (int64_t b = 0; b < batch; ++b) in.dataset_id[b] = b % rows;
  }
  std::vector<DeviceBuffer> keep;
  std::vector<int64_t> valid_len(batch);
  for (int cam = 0; cam < config.cameras; ++cam) {
    std::uniform_int_distribution<int> pixel(0, 255);
    const int64_t frames = 1;  // image history: frames per camera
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
      // within the layout: the captures and the perturbation below walk a sample's IMG + valid_len prefix rows
      valid_len[b] = text_valid > 0 ? text_valid : std::min<int64_t>(T, std::max<int64_t>(std::min<int64_t>(16, T), T * 5 / 8 - 17 * b));
      for (int64_t t = 0; t < T; ++t) {
        in.lang_masks[b * T + t] = t < valid_len[b];
        tokens[b * T + t] = t < valid_len[b] ? token(rng) : 0;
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
  Arena arena(cuda_free_bytes() - (static_cast<size_t>(768) << 20));
  Step trainer(weights, blas, arena, config, objective);

  // Captures kept per run, as doubles over the rows valid in both layouts: suffix outputs whole, prefix outputs on the
  // image tokens and each sample's valid text tokens, loss elements whole.
  struct Run {
    double ms = 0;
    int64_t prefix = 0;
    std::map<std::string, std::vector<double>> acts;
    std::vector<uint8_t> grads;  // the gradient buffer's bytes: each parameter's gradient in its own dtype
  };
  auto run = [&](bool dynamic, bool perturb) {
    trainer.set_dynamic_text(dynamic);
    Run r;
    for (int rep = 0; rep < 2; ++rep) {
      const bool last = rep == 1;
      r.acts.clear();
      CaptureFn capture = [&](const std::string& name, const DTensor& t) {
        if (!last) return;
        const bool prefix_out = name.find(".prefix_out") != std::string::npos, suffix_out = name.find(".suffix_out") != std::string::npos;
        const bool loss = name == "losses_after_forward";
        if (!prefix_out && !suffix_out && !loss) return;
        if (name.rfind("grad.", 0) == 0) return;
        std::vector<double>& out = r.acts[name];
        if (loss) {
          out = values(t);
          return;
        }
        const std::vector<double> h = values(t);  // a stream is bf16, or fp32 under the fp32-stream profile
        if (suffix_out) {
          out = h;
          return;
        }
        const int64_t P = t.shape[1];
        for (int64_t b = 0; b < batch; ++b) {
          for (int64_t row = 0; row < IMG + valid_len[b]; ++row) {
            for (int64_t d = 0; d < DV; ++d) out.push_back(h[(b * P + row) * DV + d]);
          }
        }
      };
      ForwardHooks hooks;
      std::mt19937 flip(99);
      if (perturb) {
        hooks.after_prefix = [&](DTensor& prefix) {
          const int64_t P = prefix.shape[1];
          const bool f32 = prefix.dtype == DType::F32;  // an fp32 stream moves by one bf16 code of its value too
          std::vector<uint16_t> h16(f32 ? 0 : prefix.numel());
          std::vector<float> h32(f32 ? prefix.numel() : 0);
          void* host = f32 ? static_cast<void*>(h32.data()) : static_cast<void*>(h16.data());
          copy_device_to_host(host, prefix.data, prefix.nbytes());
          for (int64_t b = 0; b < batch; ++b) {
            for (int64_t row = 0; row < IMG + valid_len[b]; ++row) {
              for (int64_t d = 0; d < DV; ++d) {
                const size_t i = static_cast<size_t>((b * P + row) * DV + d);
                uint16_t v = f32 ? f32_to_bf16(h32[i]) : h16[i];
                if ((v & 0x7fff) == 0 || (v & 0x7fff) >= 0x7f00) continue;
                v = static_cast<uint16_t>(v + ((flip() & 1) ? 1 : -1));
                if (f32) {
                  h32[i] = bf16_to_f32(v);
                } else {
                  h16[i] = v;
                }
              }
            }
          }
          copy_host_to_device(prefix.data, host, prefix.nbytes());
        };
      }
      zero_device(grads.data(), grads.nbytes());
      cuda_synchronize();
      const auto t0 = std::chrono::steady_clock::now();
      const size_t mark = arena.mark();
      StepState state;
      trainer.forward(in, state, capture, hooks);
      trainer.backward(in, state, grads);
      state = StepState{};
      arena.release(mark);
      cuda_synchronize();
      r.ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }
    r.prefix = trainer.prefix_len();
    r.grads.resize(grads.nbytes());
    copy_device_to_host(r.grads.data(), grads.data(), grads.nbytes());
    return r;
  };
  const Run full = run(false, false), self = run(false, true), dyn = run(true, false);
  std::printf("batch %lld: prefix %lld -> %lld tokens (valid text %lld..%lld)\n", static_cast<long long>(batch), static_cast<long long>(full.prefix),
              static_cast<long long>(dyn.prefix), static_cast<long long>(*std::min_element(valid_len.begin(), valid_len.end())),
              static_cast<long long>(*std::max_element(valid_len.begin(), valid_len.end())));

  int failures = 0;
  const auto& loss_ref = full.acts.at("losses_after_forward");
  const double loss_dyn = rel_l2(loss_ref, dyn.acts.at("losses_after_forward")), loss_self = rel_l2(loss_ref, self.acts.at("losses_after_forward"));
  const bool loss_ok = loss_dyn <= std::max(2.0 * loss_self, 2.5e-3);
  failures += !loss_ok;
  std::printf("[%s] loss elements rel-L2: dynamic %.3e | self-perturbation %.3e\n", loss_ok ? "PASS" : "FAIL", loss_dyn, loss_self);
  std::printf("joint layer outputs rel-L2 (gate: dynamic <= 2 * self + 2e-3):\n");
  for (int64_t layer = 0; layer < arch::kLayers; ++layer) {
    for (const char* part : {"suffix_out", "prefix_out"}) {
      const std::string name = "joint." + std::to_string(layer) + "." + part;
      if (!full.acts.count(name)) continue;
      const double d = rel_l2(full.acts.at(name), dyn.acts.at(name)), s = rel_l2(full.acts.at(name), self.acts.at(name));
      const bool ok = d <= 2.0 * s + 2e-3;
      failures += !ok;
      if (!ok || layer % 4 == 0 || layer == arch::kLayers - 1) {
        std::printf("  [%s] L%-2lld %s dynamic %.3e self %.3e\n", ok ? "PASS" : "FAIL", static_cast<long long>(layer), part, d, s);
      }
    }
  }

  // Gradients: per parameter rel-L2 against the full layout, dynamic vs self-perturbation (M2's input-noise sigma).
  std::vector<double> ratios;
  double total_sq = 0, dyn_sq_all = 0, self_sq_all = 0, worst_cos = 1.0;
  int64_t params = 0, over = 0;
  std::string worst_name;
  for (const ParamView& p : weights.params()) {
    if (!p.in_graph) continue;
    ++params;
    // a gradient is stored in its parameter's dtype (bf16, or fp32 where the host keeps the layer in fp32)
    const bool f32 = p.dtype == DType::F32;
    const size_t n = p.nbytes / (f32 ? sizeof(float) : sizeof(uint16_t));
    const auto element = [&](const std::vector<uint8_t>& g, size_t i) {
      if (f32) {
        float v;
        std::memcpy(&v, g.data() + p.grad_offset + i * sizeof(float), sizeof(float));
        return static_cast<double>(v);
      }
      uint16_t v;
      std::memcpy(&v, g.data() + p.grad_offset + i * sizeof(uint16_t), sizeof(uint16_t));
      return static_cast<double>(bf16_to_f32(v));
    };
    double ref = 0, dd = 0, ss = 0, dot = 0, dyn_norm = 0;
    for (size_t i = 0; i < n; ++i) {
      const double a = element(full.grads, i), b = element(dyn.grads, i), c = element(self.grads, i);
      ref += a * a;
      dyn_norm += b * b;
      dot += a * b;
      dd += (a - b) * (a - b);
      ss += (a - c) * (a - c);
    }
    total_sq += ref;
    dyn_sq_all += dd;
    self_sq_all += ss;
    if (ref == 0) continue;
    const double rd = std::sqrt(dd / ref), rs = std::sqrt(ss / ref);
    if (rs > 0) ratios.push_back(rd / rs);
    if (rs < 0.5 && rd > 2.0 * rs + 1e-2) ++over;  // sigma >= 0.5: noise-dominated parameter (M2 rule)
    const double cos = dyn_norm > 0 ? dot / std::sqrt(ref * dyn_norm) : 0.0;
    if (rs < 0.05 && cos < worst_cos) {
      worst_cos = cos;
      worst_name = p.name;
    }
  }
  std::sort(ratios.begin(), ratios.end());
  const auto pct = [&](double q) { return ratios.empty() ? 0.0 : ratios[std::min(ratios.size() - 1, static_cast<size_t>(q * ratios.size()))]; };
  const bool grads_ok = over * 100 <= params && pct(0.5) <= 1.5;
  failures += !grads_ok;
  std::printf("[%s] gradients: global rel-L2 dynamic %.3e | self %.3e; per-parameter ratio median %.2f p90 %.2f max %.2f; "
              "%lld of %lld over 2 sigma + 1e-2; worst cos (sigma < 0.05) %.6f at %s\n",
              grads_ok ? "PASS" : "FAIL", std::sqrt(dyn_sq_all / total_sq), std::sqrt(self_sq_all / total_sq), pct(0.5), pct(0.9),
              ratios.empty() ? 0.0 : ratios.back(), static_cast<long long>(over), static_cast<long long>(params), worst_cos, worst_name.c_str());
  std::printf("fwd+bwd with captures: full %.1f ms, dynamic %.1f ms\n", full.ms, dyn.ms);
  std::printf("%s\n", failures == 0 ? "PASS: dynamic text within bf16 rounding noise" : "FAIL");
  (void)DE;
  return failures == 0 ? 0 : 1;
}
