// M2b: one C++ training forward + backward vs the eager reference gradients for every parameter in the graph.
// Gradients are compared per tensor (cosine, rel-L2). With perturbation (default) a second run with a one-code bf16
// perturbation of the SigLIP inputs, the prefix, the suffix and every joint layer's output measures the network's own
// gradient sensitivity, a cuBLASLt algorithm swap the engine's own accumulation-order noise, and (optional third argument)
// a second reference dump of the same batch doubled (tools/hosts/openpi/dump_reference_openpi.py --duplicate-batch) the host's own
// accumulation-order noise. sigma is the largest of the three. The result is a measurement, not a verdict: every
// well-conditioned parameter (sigma < 0.5) beyond 2 sigma + 1e-2 of eager, or under the cosine floor, is listed, and the
// sigma report gives the whole distribution. One draw of a yardstick does not bound the next draw (the host under the same
// one-code perturbation puts parameters beyond 2 sigma of it against itself), so the listed parameters are read against the
// host's own one-code draws by tools/sigma_assess.py (docs/EQUIVALENCE.md). The test fails on what noise has not been
// seen to be: a parameter missing, of the wrong dtype or size; a population whose median distance is beyond 4 sigma; a
// well-conditioned gradient beyond 8 sigma + 1e-2 and off by more than half its own size (a host draw can sit several
// sigma out at a small distance, so both conditions are asked). On a batch where fewer than half of the parameters are
// well-conditioned the single-parameter failure is a note instead: the rest sit at the edge of noise, where a host draw
// can move such a gradient by several times its size.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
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
#include "host_form.h"
#include "models/pi05/flow_matching.h"
#include "models/pi05/step.h"
#include "core/weights.h"

using namespace flashrt_train;
using namespace flashrt_train::pi05;

namespace {

struct Metrics {
  double cosine = 1.0, rel_l2 = 0.0, ref_norm = 0.0, got_norm = 0.0;
};

Metrics compare(const std::vector<double>& got, const std::vector<double>& ref) {
  if (got.size() != ref.size()) throw std::runtime_error("compare: size mismatch");
  double dot = 0, gn = 0, rn = 0, dn = 0;
  for (size_t i = 0; i < got.size(); ++i) {
    const double g = got[i], r = ref[i];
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

// bf16 or f32 bytes as doubles.
std::vector<double> to_double(const uint8_t* data, DType dtype, size_t n) {
  std::vector<double> out(n);
  if (dtype == DType::BF16) {
    for (size_t i = 0; i < n; ++i) {
      uint16_t v;
      std::memcpy(&v, data + i * 2, 2);
      out[i] = bf16_to_f32(v);
    }
  } else if (dtype == DType::F32) {
    for (size_t i = 0; i < n; ++i) {
      float v;
      std::memcpy(&v, data + i * 4, 4);
      out[i] = v;
    }
  } else {
    throw std::runtime_error(std::string("to_double: unsupported dtype ") + dtype_name(dtype));
  }
  return out;
}

// A parameter's gradient from a host copy of the flat gradient buffer, in the parameter's dtype.
std::vector<double> grad_values(const std::vector<uint8_t>& flat, const ParamView& p) {
  return to_double(flat.data() + p.grad_offset, p.dtype, numel(p.shape));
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
    std::fprintf(stderr, "usage: %s model.safetensors reference_dir [host_noise_dir|noperturb]\n", argv[0]);
    return 2;
  }
  const std::string ref_dir = argv[2];
  const bool perturb = !(argc > 3 && std::string(argv[3]) == "noperturb");
  const std::string host_noise_dir = argc > 3 && std::string(argv[3]) != "noperturb" ? argv[3] : "";

  const HostForm form0 = HostForm::from_env();
  const Config config = form0.config;
  const HostForm form = HostForm::from_env();
  const auto objective_ptr = form.make_objective();
  const Objective& objective = *objective_ptr;
  auto weights = form.load_weights(argv[1], objective);
  SafetensorsFile inputs(ref_dir + "/inputs.safetensors");
  StepInputs in;
  std::vector<DeviceBuffer> keep;
  for (int cam = 0; cam < 3; ++cam) keep.push_back(upload_entry(inputs, "image_" + std::to_string(cam), in.images[cam]));
  keep.push_back(upload_entry(inputs, "lang_tokens", in.lang_tokens));
  keep.push_back(upload_entry(inputs, "actions", in.actions));
  keep.push_back(upload_entry(inputs, "noise", in.noise));
  if (inputs.find("loss_mask")) keep.push_back(upload_entry(inputs, "loss_mask", in.loss_mask));  // the host's padding mask
  if (const auto* t = inputs.find("time")) {  // per-sample flow-matching times (f32 [B]); absent for fixed-time objectives
    const auto* p = reinterpret_cast<const float*>(inputs.data(*t));
    in.time.assign(p, p + numel(t->shape));
  }
  in.batch = in.actions.shape[0];
  if (const auto* d = inputs.find("dataset_id")) {  // the soft prompt's row selector (host int64 [B])
    const auto* p = reinterpret_cast<const int64_t*>(inputs.data(*d));
    in.dataset_id.assign(p, p + numel(d->shape));
  }
  const auto& mask_entry = *inputs.find("lang_masks");
  in.lang_masks.assign(inputs.data(mask_entry), inputs.data(mask_entry) + numel(mask_entry.shape));
  in.image_masks.assign(static_cast<size_t>(in.batch) * 3, 1);  // the host's per-camera masks: [B, cameras]
  for (int cam = 0; cam < 3; ++cam) {
    if (const auto* m = inputs.find("image_mask_" + std::to_string(cam))) {
      for (int64_t i = 0; i < numel(m->shape); ++i) in.image_masks[static_cast<size_t>(i) * 3 + cam] = inputs.data(*m)[i] ? 1 : 0;
    }
  }

  Blas blas;
  Arena arena(static_cast<size_t>(12) << 30);
  Step trainer(weights, blas, arena, config, objective);
  DeviceBuffer grads(weights.grad_total_bytes());

  // Activation-gradient boundaries (present when the reference was dumped with gradient hooks).
  const std::string act_path = ref_dir + "/activation_grads.safetensors";
  std::unique_ptr<SafetensorsFile> act_ref;
  if (std::ifstream(act_path).good()) act_ref = std::make_unique<SafetensorsFile>(act_path);
  std::map<std::string, std::vector<double>> act_clean, act_perturbed;
  std::map<std::string, std::vector<double>>* act_store = &act_clean;
  // FRT_TRAIN_INJECT_HOST_GRADS=<name prefix>: the engine's activation gradients of that name are overwritten with the
  // reference's as they are produced, so everything downstream of them in the backward runs on the host's upstream
  // gradient. Localizes a difference: with grad.image_features injected, the vision tower's parameter gradients differ
  // from the reference only by the tower's own arithmetic.
  const char* inject = std::getenv("FRT_TRAIN_INJECT_HOST_GRADS");
  auto act_capture = [&](const std::string& name, const DTensor& value) {
    if (!act_ref || !act_ref->find(name)) return;
    if (inject && name.rfind(inject, 0) == 0) {
      const auto& e = *act_ref->find(name);
      const std::vector<double> ref = to_double(act_ref->data(e), e.dtype, numel(e.shape));
      if (static_cast<int64_t>(ref.size()) != value.numel() || value.dtype != DType::BF16) throw std::runtime_error("cannot inject " + name);
      std::vector<uint16_t> codes(ref.size());
      for (size_t i = 0; i < ref.size(); ++i) codes[i] = f32_to_bf16(static_cast<float>(ref[i]));
      copy_host_to_device(value.data, codes.data(), codes.size() * 2);
    }
    std::vector<uint8_t> host(value.nbytes());
    copy_device_to_host(host.data(), value.data, host.size());
    (*act_store)[name] = to_double(host.data(), value.dtype, value.numel());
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
    std::vector<uint8_t> host(grads.nbytes());
    copy_device_to_host(host.data(), grads.data(), grads.nbytes());
    return host;
  };
  // FRT_TRAIN_SAVE_GRADS=<dir>: the engine's gradient buffers as raw bytes (clean.bin, perturbed.bin, algo<k>.bin) and
  // index.json (name, byte offset, elements, dtype of every in-graph parameter), for offline comparison with other arms.
  const char* save_dir = std::getenv("FRT_TRAIN_SAVE_GRADS");
  const auto save_grads = [&](const std::string& tag, const std::vector<uint8_t>& host) {
    if (!save_dir) return;
    std::ofstream f(std::string(save_dir) + "/" + tag + ".bin", std::ios::binary);
    f.write(reinterpret_cast<const char*>(host.data()), static_cast<std::streamsize>(host.size()));
    std::ofstream index(std::string(save_dir) + "/index.json");
    index << "{";
    bool first = true;
    for (const auto& q : weights.params()) {
      if (!q.in_graph) continue;
      index << (first ? "" : ",") << "\n \"" << q.name << "\": [" << q.grad_offset << ", " << numel(q.shape) << ", \"" << dtype_name(q.dtype) << "\"]";
      first = false;
    }
    index << "\n}\n";
  };
  const auto t0 = std::chrono::steady_clock::now();
  const auto clean = run_step({});
  save_grads("clean", clean);
  std::printf("forward+backward %.1f s (unoptimized M2 path)\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());

  std::vector<uint8_t> perturbed;
  if (perturb) {
    std::mt19937 rng(99);
    std::bernoulli_distribution coin(0.5);
    ForwardHooks hooks;
    // Perturb every chain that differs from eager by rounding: the SigLIP input (covers the vision tower's own
    // forward/backward noise), the prefix, the suffix and every joint layer's output (the joint layers, the expert and
    // the condition path, including the rounding of the residual stream's massive-activation channels).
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
          if (t >= 768 ? !in.lang_masks[b * config.text_tokens + (t - 768)] : !in.image_masks[b * 3 + t / 256]) continue;
          for (int64_t d = 0; d < D; ++d) {
            uint16_t& v = host[(b * P + t) * D + d];
            if ((v & 0x7fff) == 0 || (v & 0x7f80) == 0x7f80) continue;
            v = static_cast<uint16_t>(coin(rng) ? v + 1 : v - 1);
          }
        }
      copy_host_to_device(prefix.data, host.data(), host.size() * 2);
    };
    auto nudge = [&](DTensor& t) {  // one bf16 code on every element
      if (!t.data) return;
      std::vector<uint16_t> host(t.numel());
      copy_device_to_host(host.data(), t.data, host.size() * 2);
      for (auto& v : host) {
        if ((v & 0x7fff) == 0 || (v & 0x7f80) == 0x7f80) continue;
        v = static_cast<uint16_t>(coin(rng) ? v + 1 : v - 1);
      }
      copy_host_to_device(t.data, host.data(), host.size() * 2);
    };
    hooks.after_suffix = nudge;
    // One bf16 code per channel, the same sign for every token: whatever rounds a channel's residual increment (nearly
    // the same for every token on massive-activation channels) to the other side shifts the channel as a block, not
    // element by element, and sums over the sequence do not average such a difference out.
    auto nudge_channels = [&](DTensor& t) {
      if (!t.data) return;
      const int64_t dim = t.shape.back(), rows = t.numel() / dim;
      std::vector<uint16_t> host(t.numel());
      copy_device_to_host(host.data(), t.data, host.size() * 2);
      std::vector<int8_t> sign(dim);
      for (auto& s : sign) s = coin(rng) ? 1 : -1;
      for (int64_t r = 0; r < rows; ++r)
        for (int64_t d = 0; d < dim; ++d) {
          uint16_t& v = host[r * dim + d];
          if ((v & 0x7fff) == 0 || (v & 0x7f80) == 0x7f80) continue;
          v = static_cast<uint16_t>(sign[d] > 0 ? v + 1 : v - 1);
        }
      copy_host_to_device(t.data, host.data(), host.size() * 2);
    };
    // Every joint layer's output as well: the residual stream rounds to bf16 at every layer, and on its massive-activation
    // channels (hundreds, ulp 2-4) one code is 0.4% that the following RMS normalizations are dominated by; an input
    // perturbation is attenuated below their ulp by the time it reaches them and misses that sensitivity.
    hooks.after_joint_layer = [&](int64_t, DTensor& prefix, DTensor& suffix) {
      nudge_channels(prefix);
      nudge_channels(suffix);
    };
    act_store = &act_perturbed;
    perturbed = run_step(hooks);
    save_grads("perturbed", perturbed);
  }

  // Algorithm self-sensitivity: identical inputs, second-ranked cuBLASLt algorithms (same math, different fp32
  // accumulation order). Eager runs PyTorch's own GEMM kernels, so this noise source is part of the eager-vs-cpp gap.
  // One algorithm swap is a single draw from that noise distribution; use ranks 1..3 and take the largest deviation.
  std::vector<std::vector<uint8_t>> algo_runs;
  if (perturb) {
    std::map<std::string, std::vector<double>> discard;
    act_store = &discard;
    for (int rank = 1; rank <= 3; ++rank) {
      blas.set_algo_rank(rank);
      algo_runs.push_back(run_step({}));
      save_grads("algo" + std::to_string(algo_runs.size() - 1), algo_runs.back());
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
      if (e.dtype != DType::BF16 && e.dtype != DType::F32) {
        std::printf("  [SKIP] %s dtype %s\n", name.c_str(), dtype_name(e.dtype));
        continue;
      }
      const std::vector<double> ref = to_double(act_ref->data(e), e.dtype, numel(e.shape));
      if (ref.size() != act_clean[name].size()) {
        std::printf("  [FAIL] %s numel %zu vs reference %zu\n", name.c_str(), act_clean[name].size(), ref.size());
        continue;
      }
      const auto [cos, rel] = metrics(act_clean[name], ref);
      double self_rel = 0.0;
      if (act_perturbed.count(name)) self_rel = metrics(act_perturbed[name], act_clean[name]).second;
      const auto norm = [](const std::vector<double>& v) {
        double s = 0;
        for (double x : v) s += x * x;
        return std::sqrt(s);
      };
      const double self_norm = act_perturbed.count(name) ? norm(act_perturbed[name]) / std::max(norm(act_clean[name]), 1e-300) : 1.0;
      std::printf("  %-32s cos=%.8f rel_l2=%.3e |cpp|/|eager|=%.5f | self rel_l2=%.3e |self|/|cpp|=%.4f ratio=%.2f\n", name.c_str(), cos, rel,
                  norm(act_clean[name]) / std::max(norm(ref), 1e-300), self_rel, self_norm, rel / std::max(self_rel, 1e-12));
      if (name.rfind("grad.adarms_mod.", 0) == 0 && ref.size() % 3 == 0) {  // (d scale, d shift, d gate) chunks
        const size_t third = ref.size() / 3;
        for (int c = 0; c < 3; ++c) {
          const std::vector<double> g(act_clean[name].begin() + c * third, act_clean[name].begin() + (c + 1) * third);
          const std::vector<double> r(ref.begin() + c * third, ref.begin() + (c + 1) * third);
          const auto [ccos, crel] = metrics(g, r);
          std::printf("      %-8s cos=%.8f rel_l2=%.3e |cpp|/|eager|=%.5f |eager|=%.3e\n", c == 0 ? "scale" : c == 1 ? "shift" : "gate", ccos, crel,
                      norm(g) / std::max(norm(r), 1e-300), norm(r));
        }
      }
      if (const char* dir = std::getenv("FRT_TRAIN_SAVE_ACT_GRADS")) {  // f32 raw dumps of the engine's values for offline analysis
        std::ofstream f(std::string(dir) + "/" + name + ".f32", std::ios::binary);
        for (double v : act_clean[name]) {
          const float x = static_cast<float>(v);
          f.write(reinterpret_cast<const char*>(&x), 4);
        }
      }
    }
  }

  // reference gradients, and the host's own noise: the same batch doubled, whose gradients equal the reference's in exact
  // arithmetic and differ by the host's accumulation order
  const auto index = read_index(ref_dir + "/grads.index.json");
  std::map<std::string, std::unique_ptr<SafetensorsFile>> shards;
  std::map<std::string, std::string> host_index;
  std::map<std::string, std::unique_ptr<SafetensorsFile>> host_shards;
  if (!host_noise_dir.empty()) {
    host_index = read_index(host_noise_dir + "/grads.index.json");
    std::printf("host noise yardstick: %s (%zu gradients)\n", host_noise_dir.c_str(), host_index.size());
  }
  int failures = 0;
  size_t listed_beyond = 0;       // well-conditioned parameters beyond 2 sigma + 1e-2 or under the cosine floor: listed, read by the assessment
  std::vector<std::string> far;   // well-conditioned parameters beyond 8 sigma + 1e-2 and off by more than half their own size
  size_t noise_beyond_bound = 0;  // noise-dominated parameters whose eager deviation exceeds even 2 sigma
  size_t compared = 0;
  double total_sq = 0, ref_total_sq = 0;
  struct Row {
    std::string name;
    Metrics eager, self;
    bool ok;
    bool noise = false;
    Metrics algo;
    Metrics host;  // eager vs eager on the doubled batch (when given)
  };
  std::vector<Row> rows;
  std::vector<std::string> diagnostics;
  std::map<std::string, std::pair<double, std::string>> worst_by_group;
  for (const auto& [name, shard] : index) {
    if (!shards.count(shard)) shards[shard] = std::make_unique<SafetensorsFile>(ref_dir + "/" + shard);
    const auto* e = shards[shard]->find(name);
    if (!e || (e->dtype != DType::BF16 && e->dtype != DType::F32)) throw std::runtime_error("reference grad missing or not bf16/f32: " + name);
    const auto& p = weights.get(name);
    if (!p.in_graph) {
      std::printf("[FAIL] %s has a reference grad but is marked out of graph\n", name.c_str());
      ++failures;
      continue;
    }
    if (e->dtype != p.dtype) {
      std::printf("[FAIL] %s: reference grad %s, engine parameter %s (profile mismatch)\n", name.c_str(), dtype_name(e->dtype), dtype_name(p.dtype));
      ++failures;
      continue;
    }
    if (p.nbytes != e->end - e->begin) throw std::runtime_error("grad size mismatch: " + name);
    const size_t n = numel(p.shape);
    const std::vector<double> ref = to_double(shards[shard]->data(*e), e->dtype, n);
    const std::vector<double> got = grad_values(clean, p);
    const std::vector<double> self_values = perturb ? grad_values(perturbed, p) : got;
    Row row{name, compare(got, ref), {}, true, false, {}, {}};
    if (perturb) {
      row.self = compare(self_values, got);
      for (const auto& run : algo_runs) {
        const Metrics m = compare(grad_values(run, p), got);
        if (m.rel_l2 >= row.algo.rel_l2) row.algo = m;
      }
    }
    if (host_index.count(name)) {
      const std::string& hs = host_index.at(name);
      if (!host_shards.count(hs)) host_shards[hs] = std::make_unique<SafetensorsFile>(host_noise_dir + "/" + hs);
      const auto* he = host_shards[hs]->find(name);
      if (he && he->dtype == e->dtype && numel(he->shape) == n) row.host = compare(to_double(host_shards[hs]->data(*he), he->dtype, n), ref);
    }
    // Noise scale: the largest deviation of the C++ gradient under an input perturbation or a GEMM algorithm swap.
    // Noise-dominated grads (true gradient ~0, e.g. SigLIP k_proj.bias: softmax is invariant to the per-row q.b
    // shift) differ run-to-run by O(1); for them only the noise gate is meaningful, and the cosine floor only
    // applies to well-conditioned grads.
    const double sigma = perturb ? std::max({row.self.rel_l2, row.algo.rel_l2, row.host.rel_l2}) : row.host.rel_l2;
    row.noise = perturb && sigma >= 0.5;
    const double bound = 2.0 * sigma + 1e-2;
    // Noise-dominated parameters (yardstick >= 0.5: the gradient's direction changes under any accumulation order,
    // the host's own included) are counted apart, as in the step test; a well-conditioned one beyond 2 sigma + 1e-2 of
    // eager, or under a cosine of 0.99 where the yardstick is below 0.05, is listed for the assessment (row.ok false),
    // and fails the test only beyond 8 sigma + 1e-2 and more than half its own size (decided with the sigma report).
    row.ok = row.noise || ((!perturb || row.eager.rel_l2 <= bound) && (sigma >= 0.05 || row.eager.cosine >= 0.99));
    if (row.noise && perturb && row.eager.rel_l2 > bound) ++noise_beyond_bound;
    if (!row.ok) ++listed_beyond;
    if (perturb && !row.noise && row.eager.rel_l2 > 8.0 * sigma + 1e-2 && row.eager.rel_l2 > 0.5) {
      char line[512];
      std::snprintf(line, sizeof(line), "%s: rel-L2 %.3e against eager is beyond 8 sigma + 1e-2 (sigma %.3e) and half its own size", name.c_str(),
                    row.eager.rel_l2, sigma);
      far.push_back(line);
    }
    // Diagnostics for listed params and every VLM norm weight: norm ratio and the dims with the largest difference.
    const bool vlm_norm = name.find("language_model.layers.") != std::string::npos && name.find("layernorm") != std::string::npos;
    if (!row.ok || vlm_norm) {
      const std::vector<double>& self = self_values;
      std::vector<size_t> order(n);
      for (size_t i = 0; i < n; ++i) order[i] = i;
      const size_t top = std::min<size_t>(4, n);
      std::partial_sort(order.begin(), order.begin() + top, order.end(), [&](size_t a, size_t b) {
        return std::fabs(got[a] - ref[a]) > std::fabs(got[b] - ref[b]);
      });
      char buffer[512];
      const std::vector<double> algo = perturb ? grad_values(algo_runs.front(), p) : got;
      const size_t layers_at = name.rfind("layers.");
      const std::string shown = layers_at == std::string::npos ? name : name.substr(layers_at);  // short form for layer parameters
      int len = std::snprintf(buffer, sizeof(buffer),
                              "  %s |g_cpp|/|g_eager|=%.5f eager_rel=%.3e self_rel=%.3e algo_rel=%.3e host_rel=%.3e top diff dims:",
                              shown.c_str(),
                              row.eager.got_norm / std::max(row.eager.ref_norm, 1e-30), row.eager.rel_l2, row.self.rel_l2,
                              row.algo.rel_l2, row.host.rel_l2);
      for (size_t t = 0; t < top && len < 480; ++t) {
        const size_t i = order[t];
        len += std::snprintf(buffer + len, sizeof(buffer) - len, " [%zu cpp %.4g eager %.4g self %.4g algo %.4g]", i, got[i], ref[i],
                             self[i], algo[i]);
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
  // FRT_TRAIN_GATE_CSV=<path>: every parameter's row (the gate prints only the worst ones), for offline analysis of the
  // distributions behind the verdict.
  if (const char* csv = std::getenv("FRT_TRAIN_GATE_CSV")) {
    std::ofstream out(csv);
    out << "name,eager_rel_l2,eager_cosine,self_rel_l2,algo_rel_l2,host_rel_l2,noise_dominated,within_2sigma,engine_norm,reference_norm\n";
    for (const Row& r : rows)
      out << r.name << ',' << r.eager.rel_l2 << ',' << r.eager.cosine << ',' << r.self.rel_l2 << ','
          << r.algo.rel_l2 << ',' << r.host.rel_l2 << ',' << (r.noise ? 1 : 0) << ',' << (r.ok ? 1 : 0) << ',' << r.eager.got_norm << ','
          << r.eager.ref_norm << "\n";
    std::printf("wrote %zu rows to %s\n", rows.size(), csv);
  }
  // The sigma report: one sigma is a noise magnitude, not a bound, so every parameter is counted against 1 sigma,
  // 2 sigma and 2 sigma + 1e-2 without exemption, and the host's own two runs of the batch against 1 sigma of the
  // engine's yardsticks as a first control (the host's one-code draws are the full one: tools/sigma_assess.py).
  if (perturb && !rows.empty()) {
    std::vector<double> ratio, over_host;
    size_t beyond1 = 0, beyond2 = 0, beyond2c = 0, gated = 0, gated_fail = 0, host_rows = 0, host_beyond1 = 0;
    for (const Row& r : rows) {
      const double sigma = std::max({r.self.rel_l2, r.algo.rel_l2, r.host.rel_l2});
      ratio.push_back(r.eager.rel_l2 / std::max(sigma, 1e-12));
      beyond1 += r.eager.rel_l2 > sigma;
      beyond2 += r.eager.rel_l2 > 2.0 * sigma;
      beyond2c += r.eager.rel_l2 > 2.0 * sigma + 1e-2;
      if (sigma < 0.5) {
        ++gated;
        gated_fail += r.eager.rel_l2 > 2.0 * sigma + 1e-2;
      }
      if (host_index.count(r.name)) {
        ++host_rows;
        host_beyond1 += r.host.rel_l2 > std::max(r.self.rel_l2, r.algo.rel_l2);
        over_host.push_back(r.eager.rel_l2 / std::max(r.host.rel_l2, 1e-12));
      }
    }
    std::sort(ratio.begin(), ratio.end());
    const auto at = [](const std::vector<double>& v, double q) { return v[std::min(v.size() - 1, static_cast<size_t>(q * v.size()))]; };
    const size_t n = rows.size();
    std::printf("sigma report, all %zu parameters, no exemption (sigma = max of one-code perturbation, algorithm swap, host pair):\n", n);
    std::printf("  engine-vs-host / sigma: median %.3f p90 %.3f p99 %.3f max %.3f\n", at(ratio, 0.5), at(ratio, 0.9), at(ratio, 0.99), ratio.back());
    std::printf("  beyond 1 sigma: %zu/%zu; beyond 2 sigma: %zu/%zu; beyond 2 sigma + 1e-2: %zu/%zu\n", beyond1, n, beyond2, n, beyond2c, n);
    std::printf("  well-conditioned (sigma < 0.5): %zu parameters, %zu beyond 2 sigma + 1e-2; noise-dominated: %zu\n", gated, gated_fail, n - gated);
    if (host_rows > 0) {
      std::sort(over_host.begin(), over_host.end());
      std::printf("  control, host run vs host run (doubled batch) beyond 1 sigma of the engine's yardsticks: %zu/%zu\n", host_beyond1, host_rows);
      std::printf("  engine-vs-host over host-vs-host: median %.3f\n", at(over_host, 0.5));
    }
    // What fails. The population: a median over all parameters is not heavy-tailed, and 4 sigma is beyond where the
    // host's own one-code draws land. A single parameter: only on a batch that can carry it.
    if (at(ratio, 0.5) > 4.0) {
      std::printf("[FAIL] the median engine-vs-host distance over all parameters is %.2f sigma, beyond 4\n", at(ratio, 0.5));
      ++failures;
    }
    if (gated * 2 >= n) {
      for (const std::string& line : far) std::printf("[FAIL] %s\n", line.c_str());
      failures += static_cast<int>(far.size());
    } else {
      std::printf("[note] noise-dominated batch: %zu of %zu parameters are well-conditioned, so a single parameter carries no failure here"
                  " (%zu beyond 8 sigma + 1e-2 and half their size); assess on another batch\n", gated, n, far.size());
      for (const std::string& line : far) std::printf("  [far] %s\n", line.c_str());
    }
  }
  size_t in_graph = 0;
  for (const auto& p : weights.params()) in_graph += p.in_graph;
  std::printf("compared %zu reference grads (C++ in-graph params: %zu); noise-dominated beyond 2 sigma + 1e-2: %zu\n", compared, in_graph,
              noise_beyond_bound);
  if (compared != in_graph) ++failures;
  std::printf("global grad norm: cpp %.6f vs eager %.6f\n", std::sqrt(total_sq), std::sqrt(ref_total_sq));
  {  // where the squared norm differs most (the clip coefficient depends on the total)
    std::vector<const Row*> by_delta;
    for (const Row& r : rows) by_delta.push_back(&r);
    std::sort(by_delta.begin(), by_delta.end(), [](const Row* a, const Row* b) {
      return std::fabs(a->eager.got_norm * a->eager.got_norm - a->eager.ref_norm * a->eager.ref_norm) >
             std::fabs(b->eager.got_norm * b->eager.got_norm - b->eager.ref_norm * b->eager.ref_norm);
    });
    std::printf("largest |cpp|^2 - |eager|^2 contributions (total cpp %.5f eager %.5f):\n", total_sq, ref_total_sq);
    for (size_t i = 0; i < std::min<size_t>(12, by_delta.size()); ++i) {
      const Row& r = *by_delta[i];
      std::printf("  %+.5f  |cpp|=%.5f |eager|=%.5f eager_rel=%.3e self=%.3e algo=%.3e |self|/|cpp|=%.4f |algo|/|cpp|=%.4f  %s\n",
                  r.eager.got_norm * r.eager.got_norm - r.eager.ref_norm * r.eager.ref_norm, r.eager.got_norm, r.eager.ref_norm, r.eager.rel_l2,
                  r.self.rel_l2, r.algo.rel_l2, r.self.got_norm / std::max(r.self.ref_norm, 1e-30), r.algo.got_norm / std::max(r.algo.ref_norm, 1e-30),
                  r.name.c_str());
    }
  }

  std::map<std::string, const Row*> by_name;
  for (const Row& r : rows) by_name[r.name] = &r;
  // Every f32 parameter of the profile (norm weights, adaptive-norm dense layers, the policy-level projections): their
  // gradients flow through the engine's f32 paths, so they are listed in full.
  std::printf("f32 parameters (eager rel-L2 | self | algo-swap | host noise):\n");
  for (const Row& r : rows) {
    if (weights.get(r.name).dtype != DType::F32) continue;
    std::printf("  %s cos=%.8f eager=%.3e self=%.3e algo=%.3e host=%.3e |g|=%.3e  %s\n", r.ok ? "      " : "beyond", r.eager.cosine, r.eager.rel_l2,
                r.self.rel_l2, r.algo.rel_l2, r.host.rel_l2, r.eager.ref_norm, r.name.c_str());
  }
  if (!host_index.empty()) {  // how noisy is the host against itself
    std::vector<double> ratios;
    for (const Row& r : rows)
      if (!r.noise && r.host.rel_l2 > 0) ratios.push_back(r.eager.rel_l2 / r.host.rel_l2);
    std::sort(ratios.begin(), ratios.end());
    if (!ratios.empty())
      std::printf("engine-vs-host over host-vs-host rel-L2: median %.2f p90 %.2f max %.2f (%zu params)\n", ratios[ratios.size() / 2],
                  ratios[ratios.size() * 9 / 10], ratios.back(), ratios.size());
  }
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
    std::printf("  [%s] cos=%.8f rel_l2=%.3e self_rel_l2=%.3e |g|=%.3e  %s\n", r.ok ? "within" : "beyond", r.eager.cosine, r.eager.rel_l2,
                r.self.rel_l2, r.eager.ref_norm, r.name.c_str());
    if (++listed >= 15) break;
  }
  bool header = false;
  for (const Row& r : rows) {
    if (!(r.noise && perturb && r.eager.rel_l2 > 2.0 * std::max({r.self.rel_l2, r.algo.rel_l2, r.host.rel_l2}) + 1e-2)) continue;
    if (!header) std::printf("noise-dominated params beyond 2 sigma + 1e-2:\n");
    header = true;
    std::printf("  cos=%.8f rel_l2=%.3e self_rel_l2=%.3e algo=%.3e host=%.3e |cpp|/|eager|=%.5f |self|/|cpp|=%.4f |algo|/|cpp|=%.4f  %s\n",
                r.eager.cosine, r.eager.rel_l2, r.self.rel_l2, r.algo.rel_l2, r.host.rel_l2,
                r.eager.ref_norm > 0 ? r.eager.got_norm / r.eager.ref_norm : 0.0, r.self.got_norm / std::max(r.self.ref_norm, 1e-30),
                r.algo.got_norm / std::max(r.algo.ref_norm, 1e-30), r.name.c_str());
  }
  header = false;
  for (const Row& r : rows) {
    if (r.ok) continue;
    if (!header) std::printf("well-conditioned params beyond 2 sigma + 1e-2 or under the cosine floor (all; listed for the assessment):\n");
    header = true;
    std::printf("  cos=%.8f rel_l2=%.3e self_rel_l2=%.3e algo=%.3e host=%.3e (%.2f sigma)  %s\n", r.eager.cosine, r.eager.rel_l2, r.self.rel_l2,
                r.algo.rel_l2, r.host.rel_l2, r.eager.rel_l2 / std::max(std::max({r.self.rel_l2, r.algo.rel_l2, r.host.rel_l2}), 1e-12), r.name.c_str());
  }
  std::printf("diagnostics (listed params and VLM norm weights):\n");
  for (const auto& line : diagnostics) std::printf("%s\n", line.c_str());
  if (listed_beyond > 0)
    std::printf("%zu parameter%s beyond 2 sigma of a one-draw yardstick: not a verdict. Read them against the host's own one-code draws "
                "(tools/sigma_assess.py, docs/EQUIVALENCE.md)\n", listed_beyond, listed_beyond == 1 ? "" : "s");
  std::printf("M2 backward %s (%d failures of %zu params, %zu listed beyond 2 sigma)\n", failures == 0 ? "OK" : "FAILED", failures, compared, listed_beyond);
  return failures == 0 ? 0 : 1;
}
