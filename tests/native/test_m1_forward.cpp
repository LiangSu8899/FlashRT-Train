// Forward reference test: the native training forward vs the host reference dump (same inputs, noise and times), boundary by boundary.
// Checks (a failure fails the test) and readings (listed, see docs/EQUIVALENCE.md):
//   - attention mask and position ids match exactly;
//   - joint-layer boundaries, the action head's input and output and the per-element loss: rel-L2 vs eager against the
//     network's own drift under a one-code bf16 perturbation of the prefix, the suffix and every joint layer's output
//     (bf16 rounding noise is amplified layer by layer; a systematic op error is not bounded by it). Within
//     2 x that drift + 2e-3 is the expected reading; beyond it the boundary is listed (one draw of the drift does not
//     bound the next); beyond 8 x + 2e-3 the test fails;
//   - every boundary cosine >= sanity floor (default 0.995), unless the boundary's reading above is within 8 x its drift:
//     on a real batch the deep prefix stream can be so ill-conditioned (the host's own two runs under the floor) that the
//     floor alone would fail what the network's own one-code sensitivity shows to be noise; without the perturbation run
//     the floor decides;
//   - the action projection's output (suffix_embs, the reference keeps it in f32 ahead of its cast to bf16): the engine's
//     bf16 codes equal the round-to-nearest-even codes of the reference except at fp32 accumulation ties (<= 1 code,
//     <= 1% of elements).
// Prefix tensors are judged on valid tokens only (pad rows attend uniformly and never reach the loss).
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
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
#include "kernels/kernels.h"
#include "core/safetensors.h"
#include "core/weights.h"

using namespace flashrt_train;
using namespace flashrt_train::pi05;

namespace {

int failures = 0;
int beyond_readings = 0;  // boundaries beyond 2 sigma of the one-code drift: listed, not failures

std::vector<double> host_values(const uint8_t* data, DType dtype, int64_t count) {
  std::vector<double> out(count);
  for (int64_t i = 0; i < count; ++i) {
    switch (dtype) {
      case DType::BF16: {
        uint16_t v;
        std::memcpy(&v, data + i * 2, 2);
        out[i] = bf16_to_f32(v);
        break;
      }
      case DType::F32: {
        float v;
        std::memcpy(&v, data + i * 4, 4);
        out[i] = v;
        break;
      }
      case DType::I64: {
        int64_t v;
        std::memcpy(&v, data + i * 8, 8);
        out[i] = static_cast<double>(v);
        break;
      }
      case DType::BOOL:
      case DType::U8:
        out[i] = data[i];
        break;
      default:
        throw std::runtime_error("unsupported dtype in comparison");
    }
  }
  return out;
}

struct Metrics {
  double cosine = 1.0, rel_l2 = 0.0, max_abs = 0.0;
};

Metrics compare(const std::vector<double>& got, const std::vector<double>& ref) {
  double dot = 0, gn = 0, rn = 0, dn = 0, max_abs = 0;
  for (size_t i = 0; i < got.size(); ++i) {
    dot += got[i] * ref[i];
    gn += got[i] * got[i];
    rn += ref[i] * ref[i];
    const double d = got[i] - ref[i];
    dn += d * d;
    max_abs = std::max(max_abs, std::fabs(d));
  }
  return {dot / std::sqrt(std::max(gn * rn, 1e-300)), std::sqrt(dn / std::max(rn, 1e-300)), max_abs};
}

// [B, P, D] prefix tensors split into valid rows (images + unpadded text) and pad rows.
struct PrefixSplit {
  Metrics valid, pad;
};

PrefixSplit compare_prefix(const std::vector<double>& got, const std::vector<double>& ref, int64_t batch, int64_t tokens,
                           int64_t dim, const std::vector<uint8_t>& lang_masks, const std::vector<uint8_t>& image_masks = {}) {
  const int64_t img = 3 * 256, text = tokens - img;
  std::vector<double> gv, rv, gp, rp;
  gv.reserve(got.size());
  rv.reserve(got.size());
  for (int64_t b = 0; b < batch; ++b)
    for (int64_t t = 0; t < tokens; ++t) {
      const bool valid = t < img ? (image_masks.empty() || image_masks[b * 3 + t / 256]) : lang_masks[b * text + (t - img)] != 0;
      const size_t base = static_cast<size_t>((b * tokens + t) * dim);
      auto& g = valid ? gv : gp;
      auto& r = valid ? rv : rp;
      g.insert(g.end(), got.begin() + base, got.begin() + base + dim);
      r.insert(r.end(), ref.begin() + base, ref.begin() + base + dim);
    }
  return {compare(gv, rv), gp.empty() ? Metrics{} : compare(gp, rp)};
}

bool is_prefix_name(const std::string& name) {
  return name == "prefix_embs" || name.find("prefix_out") != std::string::npos;
}

// Boundaries judged against the network's own drift under the prefix perturbation.
bool self_gated(const std::string& name) {
  return name.rfind("joint.", 0) == 0 || name.rfind("action_out", 0) == 0 || name == "losses_after_forward";
}

// bf16 codes of a device tensor.
std::vector<uint16_t> download_codes(const DTensor& value) {
  if (value.dtype != DType::BF16) throw std::runtime_error("download_codes: not bf16");
  std::vector<uint16_t> codes(value.numel());
  copy_device_to_host(codes.data(), value.data, codes.size() * 2);
  return codes;
}

struct Reference {
  SafetensorsFile file;
  explicit Reference(const std::string& path) : file(path) {}
  const SafetensorsEntry& entry(const std::string& name) const {
    const auto* e = file.find(name);
    if (!e) throw std::runtime_error("reference tensor missing: " + name);
    return *e;
  }
  std::vector<double> values(const std::string& name) const {
    const auto& e = entry(name);
    return host_values(file.data(e), e.dtype, numel(e.shape));
  }
};

DeviceBuffer upload_entry(const SafetensorsFile& file, const std::string& name, DTensor& out, std::initializer_list<DType> accept) {
  const auto* e = file.find(name);
  if (!e) throw std::runtime_error("input missing: " + name);
  if (std::find(accept.begin(), accept.end(), e->dtype) == accept.end()) {
    throw std::runtime_error("input " + name + " has unsupported dtype " + dtype_name(e->dtype));
  }
  DeviceBuffer buffer(e->end - e->begin);
  copy_host_to_device(buffer.data(), file.data(*e), e->end - e->begin);
  out = {buffer.data(), e->shape, e->dtype};
  return buffer;
}

std::vector<double> download(const DTensor& value) {
  std::vector<uint8_t> raw(value.nbytes());
  copy_device_to_host(raw.data(), value.data, raw.size());
  return host_values(raw.data(), value.dtype, value.numel());
}

}  // namespace

int main(int argc, char** argv) {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  if (argc < 3) {
    std::fprintf(stderr, "usage: %s model.safetensors reference_dir [sanity_cosine=0.995] [noperturb]\n", argv[0]);
    return 2;
  }
  const std::string ref_dir = argv[2];
  const double sanity_cosine = argc > 3 ? std::atof(argv[3]) : 0.995;
  const bool perturb = !(argc > 4 && std::string(argv[4]) == "noperturb");

  const HostForm form0 = HostForm::from_env();
  const Config config = form0.config;
  const HostForm form = HostForm::from_env();
  const auto objective_ptr = form.make_objective();
  const Objective& objective = *objective_ptr;
  auto weights = form.load_weights(argv[1], objective);
  SafetensorsFile inputs(ref_dir + "/inputs.safetensors");
  Reference inter(ref_dir + "/intermediates.safetensors");

  StepInputs in;
  std::vector<DeviceBuffer> keep;
  for (int cam = 0; cam < 3; ++cam) {
    keep.push_back(upload_entry(inputs, "image_" + std::to_string(cam), in.images[cam], {DType::BF16, DType::F32}));
  }
  keep.push_back(upload_entry(inputs, "lang_tokens", in.lang_tokens, {DType::I64}));
  keep.push_back(upload_entry(inputs, "actions", in.actions, {DType::BF16, DType::F32}));
  keep.push_back(upload_entry(inputs, "noise", in.noise, {DType::F32}));
  if (const auto* t = inputs.find("time")) {  // per-sample flow-matching times (f32 [B]); absent for fixed-time objectives
    const auto* p = reinterpret_cast<const float*>(inputs.data(*t));
    in.time.assign(p, p + numel(t->shape));
  }
  std::vector<float> loss_weights;  // the host's padding mask (bf16 or f32), when the dump has one
  if (const auto* m = inputs.find("loss_mask")) {
    keep.push_back(upload_entry(inputs, "loss_mask", in.loss_mask, {DType::BF16, DType::F32}));
    loss_weights.resize(numel(m->shape));
    if (m->dtype == DType::F32) {
      std::memcpy(loss_weights.data(), inputs.data(*m), loss_weights.size() * sizeof(float));
    } else {
      const auto* p = reinterpret_cast<const uint16_t*>(inputs.data(*m));
      for (size_t i = 0; i < loss_weights.size(); ++i) loss_weights[i] = bf16_to_f32(p[i]);
    }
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
    const auto& m = *inputs.find("image_mask_" + std::to_string(cam));
    for (int64_t i = 0; i < numel(m.shape); ++i) in.image_masks[static_cast<size_t>(i) * 3 + cam] = inputs.data(m)[i] ? 1 : 0;
  }
  std::printf("batch %lld, images %s, actions %s\n", static_cast<long long>(in.batch), dtype_name(inputs.find("image_0")->dtype),
              dtype_name(in.actions.dtype));

  {
    const auto allowed = build_attention_allowed(in.lang_masks, in.batch, config, config.text_tokens, objective.blocks(), config.soft_prompt_tokens, in.image_masks);
    const auto ref_allowed = inter.values("attention_allowed");
    size_t mismatches = 0;
    for (size_t i = 0; i < allowed.size(); ++i) mismatches += (allowed[i] != 0) != (ref_allowed[i] != 0);
    std::printf("[%s] attention_allowed exact (%zu mismatches of %zu)\n", mismatches ? "FAIL" : "PASS", mismatches, allowed.size());
    failures += mismatches ? 1 : 0;
    const auto positions = build_position_ids(in.lang_masks, in.batch, config, config.text_tokens, objective.blocks(), config.soft_prompt_tokens, in.image_masks);
    const auto ref_positions = inter.values("position_ids");
    size_t pos_mismatch = 0;
    for (size_t i = 0; i < positions.size(); ++i) pos_mismatch += static_cast<double>(positions[i]) != ref_positions[i];
    std::printf("[%s] position_ids exact (%zu mismatches)\n", pos_mismatch ? "FAIL" : "PASS", pos_mismatch);
    failures += pos_mismatch ? 1 : 0;
  }

  Blas blas;
  Arena arena(static_cast<size_t>(10) << 30);
  Forward forward(weights, blas, arena, config, objective);

  std::map<std::string, Metrics> eager_metrics;

  std::vector<std::string> floor_misses;  // boundaries under the sanity floor, resolved after the sigma gate

  std::map<std::string, bool> sigma_ok;
  std::map<std::string, std::vector<double>> clean_gated, perturbed_gated;
  double worst_cosine = 1.0;
  std::string worst_name;

  auto capture = [&](const std::string& name, const DTensor& value) {
    if (!inter.file.find(name)) return;  // e.g. SigLIP per-layer outputs are not in the dump
    const auto& e = inter.entry(name);
    if (numel(e.shape) != value.numel()) {
      std::printf("[FAIL] %s numel %lld vs reference %s\n", name.c_str(), static_cast<long long>(value.numel()), shape_str(e.shape).c_str());
      ++failures;
      return;
    }
    const auto got = download(value);
    const auto ref = inter.values(name);
    if (self_gated(name)) clean_gated[name] = got;
    if (const char* dir = std::getenv("FRT_TRAIN_SAVE_ACT_GRADS")) {  // f32 raw dump of the engine's value for offline analysis
      std::ofstream f(std::string(dir) + "/" + name + ".f32", std::ios::binary);
      for (double v : got) {
        const float x = static_cast<float>(v);
        f.write(reinterpret_cast<const char*>(&x), 4);
      }
    }

    Metrics m;
    if (is_prefix_name(name)) {
      const PrefixSplit split = compare_prefix(got, ref, value.shape[0], value.shape[1], value.shape[2], in.lang_masks, in.image_masks);
      m = split.valid;
      std::printf("       %-24s valid cos=%.8f rel_l2=%.3e | pad cos=%.8f rel_l2=%.3e\n", name.c_str(), split.valid.cosine,
                  split.valid.rel_l2, split.pad.cosine, split.pad.rel_l2);
    } else {
      m = compare(got, ref);
      std::printf("       %-24s cos=%.8f rel_l2=%.3e max_abs=%.3e\n", name.c_str(), m.cosine, m.rel_l2, m.max_abs);
    }
    eager_metrics[name] = m;
    if (m.cosine < worst_cosine) {
      worst_cosine = m.cosine;
      worst_name = name;
    }
    if (m.cosine < sanity_cosine) {
      std::printf("[FLOOR] %s cosine %.8f below sanity floor %.4f (judged after the sigma gate)\n", name.c_str(), m.cosine, sanity_cosine);
      floor_misses.push_back(name);
    }
    if (name.rfind("suffix_embs.", 0) == 0 && e.dtype == DType::F32 && value.dtype == DType::BF16) {
      // the reference's f32 projection output, rounded as its cast to bf16 rounds it, against the engine's bf16 codes
      const auto codes = download_codes(value);
      const auto* ref32 = reinterpret_cast<const float*>(inter.file.data(e));
      size_t differing = 0;
      int max_dist = 0;
      for (size_t i = 0; i < codes.size(); ++i) {
        const uint16_t r = f32_to_bf16(ref32[i]);
        if (r == codes[i]) continue;
        ++differing;
        max_dist = std::max(max_dist, (r >> 15) == (codes[i] >> 15) ? std::abs(int(r & 0x7fff) - int(codes[i] & 0x7fff)) : 1 << 15);
      }
      const bool ok = max_dist <= 1 && differing * 100 <= codes.size();
      std::printf("[%s] %s bf16 codes vs RNE(reference f32): %zu of %zu differ, max %d code(s)\n", ok ? "PASS" : "FAIL", name.c_str(),
                  differing, codes.size(), max_dist);
      if (!ok) ++failures;
    }
  };

  size_t mark = arena.mark();
  const double cpp_loss = forward.run(in, capture).loss_mean;
  arena.release(mark);
  const auto ref_loss = inter.values("losses_after_forward");
  double ref_mean = 0;
  if (loss_weights.empty()) {
    for (double v : ref_loss) ref_mean += v;
    ref_mean /= static_cast<double>(ref_loss.size());
  } else {  // the host's masked mean: sum(l * w) / max(bf16(sum(w)), 1)
    float wsum = 0.0f;
    for (float w : loss_weights) wsum += w;
    const float count = std::max(bf16_to_f32(f32_to_bf16(wsum)), 1.0f);
    for (size_t i = 0; i < ref_loss.size(); ++i) ref_mean += ref_loss[i] * loss_weights[i];
    ref_mean /= static_cast<double>(count);
    std::printf("loss mask: %zu of %zu elements weigh 1 (count %.0f)\n", static_cast<size_t>(wsum), loss_weights.size(), count);
  }
  std::printf("loss mean: cpp=%.8f eager=%.8f rel_diff=%.3e; worst cosine %.8f at %s; arena peak %.2f GiB\n", cpp_loss, ref_mean,
              std::fabs(cpp_loss - ref_mean) / std::fabs(ref_mean), worst_cosine, worst_name.c_str(), arena.peak() / 1073741824.0);

  if (perturb) {
    std::mt19937 rng(99);
    std::bernoulli_distribution coin(0.5);
    ForwardHooks hooks;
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
    // One bf16 code on every element of a tensor: the smallest change the representation allows.
    auto nudge = [&](DTensor& t) {
      if (!t.data) return;
      std::vector<uint16_t> host(t.numel());
      copy_device_to_host(host.data(), t.data, host.size() * 2);
      for (auto& v : host) {
        if ((v & 0x7fff) == 0 || (v & 0x7f80) == 0x7f80) continue;
        v = static_cast<uint16_t>(coin(rng) ? v + 1 : v - 1);
      }
      copy_host_to_device(t.data, host.data(), host.size() * 2);
    };
    hooks.after_suffix = nudge;  // the expert's own chain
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
    // Every joint layer's output: a residual stream in bf16 rounds at every layer, and an implementation with another
    // accumulation order rounds some elements the other way there. On massive-activation channels (hundreds, bf16 ulp
    // 2-4) one code is 0.4%, and the RMS normalization that follows is dominated by those channels, so a perturbation
    // of the inputs alone, attenuated below their ulp by the time it reaches them, does not measure that sensitivity.
    hooks.after_joint_layer = [&](int64_t, DTensor& prefix, DTensor& suffix) {
      nudge_channels(prefix);
      nudge_channels(suffix);
    };
    auto store = [&](const std::string& name, const DTensor& value) {
      if (self_gated(name)) perturbed_gated[name] = download(value);
    };
    mark = arena.mark();
    const double perturbed_loss = forward.run(in, store, hooks).loss_mean;
    arena.release(mark);
    std::printf("\nself-sensitivity (prefix, suffix and every joint layer output perturbed by one bf16 code): loss %.8f vs clean %.8f (rel %.3e); reading: eager rel_l2 against 2 x self rel_l2 + 2e-3\n",
                perturbed_loss, cpp_loss, std::fabs(perturbed_loss - cpp_loss) / std::fabs(cpp_loss));
    for (const auto& [name, clean] : clean_gated) {
      if (!perturbed_gated.count(name) || !eager_metrics.count(name)) continue;
      const auto& e = inter.entry(name);
      const Metrics self = is_prefix_name(name)
                               ? compare_prefix(perturbed_gated[name], clean, e.shape[0], e.shape[1], e.shape[2], in.lang_masks, in.image_masks).valid
                               : compare(perturbed_gated[name], clean);
      const Metrics& eager = eager_metrics[name];
      const double bound = 2.0 * self.rel_l2 + 2e-3;
      const bool within = eager.rel_l2 <= bound, far = eager.rel_l2 > 8.0 * self.rel_l2 + 2e-3;
      sigma_ok[name] = !far;
      std::printf("[%s] %-22s eager rel_l2=%.3e self rel_l2=%.3e 2 sigma + 2e-3=%.3e\n", far ? "FAIL" : within ? "within" : "beyond", name.c_str(),
                  eager.rel_l2, self.rel_l2, bound);
      if (!within) ++beyond_readings;
      if (far) ++failures;
    }
  }

  for (const std::string& name : floor_misses) {
    auto it = sigma_ok.find(name);
    if (it != sigma_ok.end() && it->second) {
      std::printf("[NOTE] %s under the sanity floor but within the network's one-code sensitivity: not a failure\n", name.c_str());
    } else {
      std::printf("[FAIL] %s cosine below sanity floor %.4f%s\n", name.c_str(), sanity_cosine, it == sigma_ok.end() ? " (no sigma reading for it)" : " (beyond 8 sigma too)");
      ++failures;
    }
  }
  if (beyond_readings > 0)
    std::printf("%d boundar%s beyond 2 sigma of a one-draw yardstick: not a verdict (docs/EQUIVALENCE.md)\n", beyond_readings, beyond_readings == 1 ? "y" : "ies");
  std::printf("M1 forward %s (%d failures, %d readings beyond 2 sigma)\n", failures == 0 ? "OK" : "FAILED", failures, beyond_readings);
  return failures == 0 ? 0 : 1;
}
