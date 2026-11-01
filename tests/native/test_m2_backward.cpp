// M2b: one C++ training forward + backward vs the eager reference gradients for every parameter in the graph.
// Gradients are compared per tensor (cosine, rel-L2). With perturbation (default) a second run with a one-code bf16
// prefix perturbation measures the network's own gradient sensitivity; each parameter is gated on
// rel-L2 vs eager <= 2 x self rel-L2 + 1e-2, plus a cosine sanity floor.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "core/arena.h"
#include "core/blas.h"
#include "core/cuda_buffer.h"
#include "kernels/kernels.h"
#include "core/safetensors.h"
#include "models/pi05/flow_matching.h"
#include "models/pi05/step.h"
#include "core/weights.h"

using namespace flashrt_train;
using namespace flashrt_train::pi05;

namespace {

struct Metrics {
  double cosine = 1.0, rel_l2 = 0.0, ref_norm = 0.0, got_norm = 0.0;
};

Metrics compare_bf16(const uint16_t* got, const uint16_t* ref, size_t n) {
  double dot = 0, gn = 0, rn = 0, dn = 0;
  for (size_t i = 0; i < n; ++i) {
    const double g = bf16_to_f32(got[i]), r = bf16_to_f32(ref[i]);
    dot += g * r;
    gn += g * g;
    rn += r * r;
    dn += (g - r) * (g - r);
  }
  Metrics m;
  m.cosine = (gn == 0 && rn == 0) ? 1.0 : dot / std::sqrt(std::max(gn * rn, 1e-300));
  m.rel_l2 = std::sqrt(dn / std::max(rn, 1e-300));
  m.ref_norm = std::sqrt(rn);
  m.got_norm = std::sqrt(gn);
  return m;
}

// {"name": "file", ...}
std::map<std::string, std::string> read_index(const std::string& path) {
  std::ifstream f(path);
  if (!f) throw std::runtime_error("cannot read " + path);
  std::stringstream ss;
  ss << f.rdbuf();
  const std::string text = ss.str();
  std::vector<std::string> strings;
  for (size_t i = 0; i < text.size(); ++i) {
    if (text[i] != '"') continue;
    size_t j = i + 1;
    while (j < text.size() && text[j] != '"') j += text[j] == '\\' ? 2 : 1;
    strings.push_back(text.substr(i + 1, j - i - 1));
    i = j;
  }
  std::map<std::string, std::string> index;
  for (size_t i = 0; i + 1 < strings.size(); i += 2) index[strings[i]] = strings[i + 1];
  return index;
}

DeviceBuffer upload_entry(const SafetensorsFile& file, const std::string& name, DTensor& out) {
  const auto* e = file.find(name);
  if (!e) throw std::runtime_error("input missing: " + name);
  DeviceBuffer buffer(e->end - e->begin);
  copy_host_to_device(buffer.data(), file.data(*e), e->end - e->begin);
  out = {buffer.data(), e->shape, e->dtype};
  return buffer;
}

std::string group_of(const std::string& name) {
  if (name.find("vision_tower") != std::string::npos) return "vision";
  if (name.find("multi_modal_projector") != std::string::npos) return "projector";
  if (name.find("lm_head") != std::string::npos || name.find("embed_tokens") != std::string::npos) return "embedding";
  if (name.find("language_model.layers") != std::string::npos) return "vlm";
  if (name.find("gemma_expert") != std::string::npos) return "expert";
  return "heads";
}

}  // namespace

int main(int argc, char** argv) {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  if (argc < 3) {
    std::fprintf(stderr, "usage: %s model.safetensors reference_dir [noperturb]\n", argv[0]);
    return 2;
  }
  const std::string ref_dir = argv[2];
  const bool perturb = !(argc > 3 && std::string(argv[3]) == "noperturb");

  auto weights = ModelWeights::load(argv[1], out_of_graph);
  SafetensorsFile inputs(ref_dir + "/inputs.safetensors");
  StepInputs in;
  std::vector<DeviceBuffer> keep;
  for (int cam = 0; cam < 3; ++cam) {
    auto source = upload_entry(inputs, "image_" + std::to_string(cam), in.images[cam]);
    if (in.images[cam].dtype == DType::F32) {
      DeviceBuffer converted(static_cast<size_t>(in.images[cam].numel()) * 2);
      kernels::cast_f32_to_bf16(in.images[cam].as<float>(), static_cast<uint16_t*>(converted.data()), in.images[cam].numel());
      in.images[cam] = {converted.data(), in.images[cam].shape, DType::BF16};
      keep.push_back(std::move(converted));
    }
    keep.push_back(std::move(source));
  }
  keep.push_back(upload_entry(inputs, "lang_tokens", in.lang_tokens));
  keep.push_back(upload_entry(inputs, "actions", in.actions));
  keep.push_back(upload_entry(inputs, "noise", in.noise));
  in.batch = in.actions.shape[0];
  const auto& mask_entry = *inputs.find("lang_masks");
  in.lang_masks.assign(inputs.data(mask_entry), inputs.data(mask_entry) + numel(mask_entry.shape));

  Blas blas;
  Arena arena(static_cast<size_t>(12) << 30);
  const Config config;
  FlowMatchingObjective objective;
  Step trainer(weights, blas, arena, config, objective);
  DeviceBuffer grads(weights.grad_total_bytes());

  // Activation-gradient boundaries (present when the reference was dumped with gradient hooks).
  const std::string act_path = ref_dir + "/activation_grads.safetensors";
  std::unique_ptr<SafetensorsFile> act_ref;
  if (std::ifstream(act_path).good()) act_ref = std::make_unique<SafetensorsFile>(act_path);
  std::map<std::string, std::vector<double>> act_clean, act_perturbed;
  std::map<std::string, std::vector<double>>* act_store = &act_clean;
  auto act_capture = [&](const std::string& name, const DTensor& value) {
    if (!act_ref || !act_ref->find(name)) return;
    std::vector<uint16_t> host(value.numel());
    copy_device_to_host(host.data(), value.data, host.size() * 2);
    std::vector<double> values(host.size());
    for (size_t i = 0; i < host.size(); ++i) values[i] = bf16_to_f32(host[i]);
    (*act_store)[name] = std::move(values);
  };

  auto run_step = [&](const ForwardHooks& hooks) {
    zero_device(grads.data(), grads.nbytes());
    const size_t mark = arena.mark();
    StepState state;
    const double loss = trainer.forward(in, state, {}, hooks).loss_mean;
    trainer.backward(in, state, grads, act_capture);
    std::printf("step: loss %.8f, arena peak %.2f GiB, device free %.2f GiB\n", loss, arena.peak() / 1073741824.0,
                cuda_free_bytes() / 1073741824.0);
    arena.release(mark);
    std::vector<uint16_t> host(grads.nbytes() / 2);
    copy_device_to_host(host.data(), grads.data(), grads.nbytes());
    return host;
  };
  const auto t0 = std::chrono::steady_clock::now();
  const auto clean = run_step({});
  std::printf("forward+backward %.1f s (unoptimized M2 path)\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());

  std::vector<uint16_t> perturbed;
  if (perturb) {
    std::mt19937 rng(99);
    std::bernoulli_distribution coin(0.5);
    ForwardHooks hooks;
    // Perturb both chains that differ from eager by rounding: the SigLIP input (covers the vision tower's own
    // forward/backward noise) and the prefix (covers the joint layers).
    hooks.after_patch_embedding = [&](int, DTensor& h) {
      std::vector<uint16_t> host(h.numel());
      copy_device_to_host(host.data(), h.data, host.size() * 2);
      for (auto& v : host) {
        if ((v & 0x7fff) == 0 || (v & 0x7f80) == 0x7f80) continue;
        v = static_cast<uint16_t>(coin(rng) ? v + 1 : v - 1);
      }
      copy_host_to_device(h.data, host.data(), host.size() * 2);
    };
    hooks.after_prefix = [&](DTensor& prefix) {
      std::vector<uint16_t> host(prefix.numel());
      copy_device_to_host(host.data(), prefix.data, host.size() * 2);
      const int64_t P = prefix.shape[1], D = prefix.shape[2];
      for (int64_t b = 0; b < prefix.shape[0]; ++b)
        for (int64_t t = 0; t < P; ++t) {
          if (t >= 768 && !in.lang_masks[b * 384 + (t - 768)]) continue;
          for (int64_t d = 0; d < D; ++d) {
            uint16_t& v = host[(b * P + t) * D + d];
            if ((v & 0x7fff) == 0 || (v & 0x7f80) == 0x7f80) continue;
            v = static_cast<uint16_t>(coin(rng) ? v + 1 : v - 1);
          }
        }
      copy_host_to_device(prefix.data, host.data(), host.size() * 2);
    };
    act_store = &act_perturbed;
    perturbed = run_step(hooks);
  }

  // Algorithm self-sensitivity: identical inputs, second-ranked cuBLASLt algorithms (same math, different fp32
  // accumulation order). Eager runs PyTorch's own GEMM kernels, so this noise source is part of the eager-vs-cpp gap.
  // One algorithm swap is a single draw from that noise distribution; use ranks 1..3 and take the largest deviation.
  std::vector<std::vector<uint16_t>> algo_runs;
  if (perturb) {
    std::map<std::string, std::vector<double>> discard;
    act_store = &discard;
    for (int rank = 1; rank <= 3; ++rank) {
      blas.set_algo_rank(rank);
      algo_runs.push_back(run_step({}));
    }
    blas.set_algo_rank(0);
  }

  if (act_ref) {
    auto metrics = [](const std::vector<double>& got, const std::vector<double>& ref) {
      double dot = 0, gn = 0, rn = 0, dn = 0;
      for (size_t i = 0; i < got.size(); ++i) {
        dot += got[i] * ref[i];
        gn += got[i] * got[i];
        rn += ref[i] * ref[i];
        dn += (got[i] - ref[i]) * (got[i] - ref[i]);
      }
      return std::pair<double, double>{dot / std::sqrt(std::max(gn * rn, 1e-300)), std::sqrt(dn / std::max(rn, 1e-300))};
    };
    std::printf("activation-gradient boundaries (eager vs cpp | cpp self-perturbation):\n");
    std::vector<std::string> names;
    for (const auto& e : act_ref->entries()) names.push_back(e.name);
    std::sort(names.begin(), names.end());
    for (const auto& name : names) {
      if (!act_clean.count(name)) {
        std::printf("  [MISS] %s (not captured by the C++ backward)\n", name.c_str());
        continue;
      }
      const auto& e = *act_ref->find(name);
      std::vector<double> ref(numel(e.shape));
      for (size_t i = 0; i < ref.size(); ++i) {
        uint16_t v;
        std::memcpy(&v, act_ref->data(e) + i * 2, 2);
        ref[i] = e.dtype == DType::BF16 ? bf16_to_f32(v) : 0.0;
      }
      if (e.dtype != DType::BF16) {
        std::printf("  [SKIP] %s dtype %s\n", name.c_str(), dtype_name(e.dtype));
        continue;
      }
      const auto [cos, rel] = metrics(act_clean[name], ref);
      double self_rel = 0.0;
      if (act_perturbed.count(name)) self_rel = metrics(act_perturbed[name], act_clean[name]).second;
      std::printf("  %-32s cos=%.8f rel_l2=%.3e | self rel_l2=%.3e ratio=%.2f\n", name.c_str(), cos, rel, self_rel,
                  rel / std::max(self_rel, 1e-12));
    }
  }

  // reference gradients
  const auto index = read_index(ref_dir + "/grads.index.json");
  std::map<std::string, std::unique_ptr<SafetensorsFile>> shards;
  int failures = 0;
  size_t compared = 0;
  double total_sq = 0, ref_total_sq = 0;
  struct Row {
    std::string name;
    Metrics eager, self;
    bool ok;
    bool noise = false;
    Metrics algo;
  };
  std::vector<Row> rows;
  std::vector<std::string> diagnostics;
  std::map<std::string, std::pair<double, std::string>> worst_by_group;
  for (const auto& [name, shard] : index) {
    if (!shards.count(shard)) shards[shard] = std::make_unique<SafetensorsFile>(ref_dir + "/" + shard);
    const auto* e = shards[shard]->find(name);
    if (!e || e->dtype != DType::BF16) throw std::runtime_error("reference grad missing or not bf16: " + name);
    const auto& p = weights.get(name);
    if (!p.in_graph) {
      std::printf("[FAIL] %s has a reference grad but is marked out of graph\n", name.c_str());
      ++failures;
      continue;
    }
    if (p.nbytes != e->end - e->begin) throw std::runtime_error("grad size mismatch: " + name);
    const size_t n = p.nbytes / 2;
    const uint16_t* ref = reinterpret_cast<const uint16_t*>(shards[shard]->data(*e));
    Row row{name, compare_bf16(clean.data() + p.grad_offset / 2, ref, n), {}, true, false, {}};
    if (perturb) {
      row.self = compare_bf16(perturbed.data() + p.grad_offset / 2, clean.data() + p.grad_offset / 2, n);
      for (const auto& run : algo_runs) {
        const Metrics m = compare_bf16(run.data() + p.grad_offset / 2, clean.data() + p.grad_offset / 2, n);
        if (m.rel_l2 >= row.algo.rel_l2) row.algo = m;
      }
    }
    // Noise scale: the largest deviation of the C++ gradient under an input perturbation or a GEMM algorithm swap.
    // Noise-dominated grads (true gradient ~0, e.g. SigLIP k_proj.bias: softmax is invariant to the per-row q.b
    // shift) differ run-to-run by O(1); for them only the noise gate is meaningful, and the cosine floor only
    // applies to well-conditioned grads.
    const double sigma = perturb ? std::max(row.self.rel_l2, row.algo.rel_l2) : 0.0;
    row.noise = perturb && sigma >= 0.5;
    const double bound = 2.0 * sigma + 1e-2;
    row.ok = (!perturb || row.eager.rel_l2 <= bound) && (row.noise || sigma >= 0.05 || row.eager.cosine >= 0.99);
    if (!row.ok) ++failures;
    // Diagnostics for failing params and every VLM norm weight: norm ratio and the dims with the largest difference.
    const bool vlm_norm = name.find("language_model.layers.") != std::string::npos && name.find("layernorm") != std::string::npos;
    if (!row.ok || vlm_norm) {
      const uint16_t* got = clean.data() + p.grad_offset / 2;
      const uint16_t* self = perturb ? perturbed.data() + p.grad_offset / 2 : got;
      std::vector<size_t> order(n);
      for (size_t i = 0; i < n; ++i) order[i] = i;
      const size_t top = std::min<size_t>(4, n);
      std::partial_sort(order.begin(), order.begin() + top, order.end(), [&](size_t a, size_t b) {
        return std::fabs(bf16_to_f32(got[a]) - bf16_to_f32(ref[a])) > std::fabs(bf16_to_f32(got[b]) - bf16_to_f32(ref[b]));
      });
      char buffer[512];
      const uint16_t* algo = perturb ? algo_runs.front().data() + p.grad_offset / 2 : got;
      int len = std::snprintf(buffer, sizeof(buffer),
                              "  %s |g_cpp|/|g_eager|=%.5f eager_rel=%.3e self_rel=%.3e algo_rel=%.3e top diff dims:",
                              name.substr(name.find("model.", 6) == std::string::npos ? 0 : name.rfind("layers.")).c_str(),
                              row.eager.got_norm / std::max(row.eager.ref_norm, 1e-30), row.eager.rel_l2, row.self.rel_l2,
                              row.algo.rel_l2);
      for (size_t t = 0; t < top && len < 480; ++t) {
        const size_t i = order[t];
        len += std::snprintf(buffer + len, sizeof(buffer) - len, " [%zu cpp %.4g eager %.4g self %.4g algo %.4g]", i,
                             bf16_to_f32(got[i]), bf16_to_f32(ref[i]), bf16_to_f32(self[i]), bf16_to_f32(algo[i]));
      }
      diagnostics.emplace_back(buffer);
    }
    total_sq += row.eager.got_norm * row.eager.got_norm;
    ref_total_sq += row.eager.ref_norm * row.eager.ref_norm;
    if (!row.noise) {
      auto& worst = worst_by_group[group_of(name)];
      if (worst.second.empty() || row.eager.cosine < worst.first) worst = {row.eager.cosine, name};
    }
    rows.push_back(row);
    ++compared;
  }
  size_t in_graph = 0;
  for (const auto& p : weights.params()) in_graph += p.in_graph;
  std::printf("compared %zu reference grads (C++ in-graph params: %zu)\n", compared, in_graph);
  if (compared != in_graph) ++failures;
  std::printf("global grad norm: cpp %.6f vs eager %.6f\n", std::sqrt(total_sq), std::sqrt(ref_total_sq));

  std::map<std::string, const Row*> by_name;
  for (const Row& r : rows) by_name[r.name] = &r;
  std::printf("worst well-conditioned param per group (noise-dominated excluded):\n");
  for (const auto& [group, worst] : worst_by_group) {
    const Row& r = *by_name[worst.second];
    std::printf("  %-10s cos=%.8f eager_rel_l2=%.3e self_rel_l2=%.3e  %s\n", group.c_str(), r.eager.cosine, r.eager.rel_l2, r.self.rel_l2,
                r.name.c_str());
  }

  if (perturb) {
    std::vector<double> ratios;
    std::map<std::string, int> noise_leaves;
    for (const Row& r : rows) {
      if (r.noise) {
        const auto dot = r.name.rfind('.', r.name.rfind('.') - 1);
        ++noise_leaves[r.name.substr(dot + 1)];
      } else {
        ratios.push_back(r.eager.rel_l2 / std::max(std::max(r.self.rel_l2, r.algo.rel_l2), 1e-12));
      }
    }
    std::sort(ratios.begin(), ratios.end());
    if (!ratios.empty()) {
      std::printf("well-conditioned params: %zu, eager / noise-scale rel-L2 ratio median %.3f p90 %.3f max %.3f\n", ratios.size(),
                  ratios[ratios.size() / 2], ratios[ratios.size() * 9 / 10], ratios.back());
    }
    std::printf("noise-dominated params (self rel-L2 >= 0.5): %zu\n", rows.size() - ratios.size());
    for (const auto& [leaf, count] : noise_leaves) std::printf("  %3d x %s\n", count, leaf.c_str());
  }

  std::sort(rows.begin(), rows.end(), [](const Row& a, const Row& b) { return a.eager.cosine < b.eager.cosine; });
  std::printf("lowest cosines among well-conditioned params:\n");
  size_t listed = 0;
  for (const Row& r : rows) {
    if (r.noise) continue;
    std::printf("  [%s] cos=%.8f rel_l2=%.3e self_rel_l2=%.3e |g|=%.3e  %s\n", r.ok ? "PASS" : "FAIL", r.eager.cosine, r.eager.rel_l2,
                r.self.rel_l2, r.eager.ref_norm, r.name.c_str());
    if (++listed >= 15) break;
  }
  bool header = false;
  for (const Row& r : rows) {
    if (r.ok) continue;
    if (!header) std::printf("failing params (all):\n");
    header = true;
    std::printf("  cos=%.8f rel_l2=%.3e self_rel_l2=%.3e noise=%d  %s\n", r.eager.cosine, r.eager.rel_l2, r.self.rel_l2, r.noise ? 1 : 0,
                r.name.c_str());
  }
  std::printf("diagnostics (failing params and VLM norm weights):\n");
  for (const auto& line : diagnostics) std::printf("%s\n", line.c_str());
  std::printf("M2 backward %s (%d failures of %zu params)\n", failures == 0 ? "OK" : "FAILED", failures, compared);
  return failures == 0 ? 0 : 1;
}
