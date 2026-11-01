// Forward reference gate: the native training forward vs the host reference dump (same inputs, noise and times), boundary by boundary.
// Gates:
//   - attention mask and position ids match exactly;
//   - per-element loss rel-L2 <= 2.5e-3 (the one-step gate of the first host: B=1 1.79e-3, B=8 2.53e-3);
//   - every boundary cosine >= sanity floor (default 0.995);
//   - joint-layer boundaries: rel-L2 vs eager <= 2 x the network's own drift under a one-code bf16 perturbation of
//     the prefix + 2e-3 (bf16 rounding noise is amplified layer by layer; a systematic op error is not bounded by it).
// Prefix tensors are judged on valid tokens only (pad rows attend uniformly and never reach the loss).
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "core/arena.h"
#include "core/blas.h"
#include "core/cuda_buffer.h"
#include "models/pi05/flow_matching.h"
#include "models/pi05/step.h"
#include "kernels/kernels.h"
#include "core/safetensors.h"
#include "core/weights.h"

using namespace flashrt_train;
using namespace flashrt_train::pi05;

namespace {

int failures = 0;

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
                           int64_t dim, const std::vector<uint8_t>& lang_masks) {
  const int64_t img = 3 * 256;
  std::vector<double> gv, rv, gp, rp;
  gv.reserve(got.size());
  rv.reserve(got.size());
  for (int64_t b = 0; b < batch; ++b)
    for (int64_t t = 0; t < tokens; ++t) {
      const bool valid = t < img || lang_masks[b * 384 + (t - img)];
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

// SiglipVisionEmbeddings casts pixel values to the conv weight dtype (bf16) before the patch conv.
DeviceBuffer image_as_bf16(DTensor& image, DeviceBuffer source) {
  if (image.dtype == DType::BF16) return source;
  DeviceBuffer converted(static_cast<size_t>(image.numel()) * 2);
  kernels::cast_f32_to_bf16(image.as<float>(), static_cast<uint16_t*>(converted.data()), image.numel());
  image = {converted.data(), image.shape, DType::BF16};
  return converted;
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

  auto weights = ModelWeights::load(argv[1], out_of_graph);
  const Config config;
  FlowMatchingObjective objective;
  SafetensorsFile inputs(ref_dir + "/inputs.safetensors");
  Reference inter(ref_dir + "/intermediates.safetensors");

  StepInputs in;
  std::vector<DeviceBuffer> keep;
  for (int cam = 0; cam < 3; ++cam) {
    auto source = upload_entry(inputs, "image_" + std::to_string(cam), in.images[cam], {DType::BF16, DType::F32});
    keep.push_back(image_as_bf16(in.images[cam], std::move(source)));
  }
  keep.push_back(upload_entry(inputs, "lang_tokens", in.lang_tokens, {DType::I64}));
  keep.push_back(upload_entry(inputs, "actions", in.actions, {DType::BF16, DType::F32}));
  keep.push_back(upload_entry(inputs, "noise", in.noise, {DType::F32}));
  in.batch = in.actions.shape[0];
  const auto& mask_entry = *inputs.find("lang_masks");
  in.lang_masks.assign(inputs.data(mask_entry), inputs.data(mask_entry) + numel(mask_entry.shape));
  for (int cam = 0; cam < 3; ++cam) {
    const auto& m = *inputs.find("image_mask_" + std::to_string(cam));
    for (int64_t i = 0; i < numel(m.shape); ++i)
      if (!inputs.data(m)[i]) throw std::runtime_error("masked cameras are not supported in M1");
  }
  std::printf("batch %lld, images %s, actions %s\n", static_cast<long long>(in.batch), dtype_name(inputs.find("image_0")->dtype),
              dtype_name(in.actions.dtype));

  {
    const auto allowed = build_attention_allowed(in.lang_masks, in.batch, config, config.text_tokens, objective.blocks());
    const auto ref_allowed = inter.values("attention_allowed");
    size_t mismatches = 0;
    for (size_t i = 0; i < allowed.size(); ++i) mismatches += (allowed[i] != 0) != (ref_allowed[i] != 0);
    std::printf("[%s] attention_allowed exact (%zu mismatches of %zu)\n", mismatches ? "FAIL" : "PASS", mismatches, allowed.size());
    failures += mismatches ? 1 : 0;
    const auto positions = build_position_ids(in.lang_masks, in.batch, config, config.text_tokens, objective.blocks());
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
  std::map<std::string, std::vector<double>> clean_joint, perturbed_joint;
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
    if (name.rfind("joint.", 0) == 0) clean_joint[name] = got;

    Metrics m;
    if (is_prefix_name(name)) {
      const PrefixSplit split = compare_prefix(got, ref, value.shape[0], value.shape[1], value.shape[2], in.lang_masks);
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
      std::printf("[FAIL] %s cosine %.8f below sanity floor %.4f\n", name.c_str(), m.cosine, sanity_cosine);
      ++failures;
    }
    if (name == "losses_after_forward") {
      const bool ok = m.rel_l2 <= 2.5e-3;
      std::printf("[%s] losses_after_forward rel_l2=%.3e (gate <= 2.5e-3)\n", ok ? "PASS" : "FAIL", m.rel_l2);
      if (!ok) ++failures;
    }
  };

  size_t mark = arena.mark();
  const double cpp_loss = forward.run(in, capture).loss_mean;
  arena.release(mark);
  const auto ref_loss = inter.values("losses_after_forward");
  double ref_mean = 0;
  for (double v : ref_loss) ref_mean += v;
  ref_mean /= static_cast<double>(ref_loss.size());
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
          if (t >= 768 && !in.lang_masks[b * 384 + (t - 768)]) continue;
          for (int64_t d = 0; d < D; ++d) {
            uint16_t& v = host[(b * P + t) * D + d];
            if ((v & 0x7fff) == 0 || (v & 0x7f80) == 0x7f80) continue;
            v = static_cast<uint16_t>(coin(rng) ? v + 1 : v - 1);
          }
        }
      copy_host_to_device(prefix.data, host.data(), host.size() * 2);
    };
    auto store = [&](const std::string& name, const DTensor& value) {
      if (name.rfind("joint.", 0) == 0) perturbed_joint[name] = download(value);
    };
    mark = arena.mark();
    const double perturbed_loss = forward.run(in, store, hooks).loss_mean;
    arena.release(mark);
    std::printf("\nself-sensitivity: loss %.8f vs clean %.8f (rel %.3e); gate: eager rel_l2 <= 2 x self rel_l2 + 2e-3\n",
                perturbed_loss, cpp_loss, std::fabs(perturbed_loss - cpp_loss) / std::fabs(cpp_loss));
    for (const auto& [name, clean] : clean_joint) {
      if (!perturbed_joint.count(name) || !eager_metrics.count(name)) continue;
      const auto& e = inter.entry(name);
      const Metrics self = is_prefix_name(name)
                               ? compare_prefix(perturbed_joint[name], clean, e.shape[0], e.shape[1], e.shape[2], in.lang_masks).valid
                               : compare(perturbed_joint[name], clean);
      const Metrics& eager = eager_metrics[name];
      const double bound = 2.0 * self.rel_l2 + 2e-3;
      const bool ok = eager.rel_l2 <= bound;
      std::printf("[%s] %-22s eager rel_l2=%.3e self rel_l2=%.3e bound=%.3e\n", ok ? "PASS" : "FAIL", name.c_str(), eager.rel_l2,
                  self.rel_l2, bound);
      if (!ok) ++failures;
    }
  }

  std::printf("M1 forward %s (%d failures)\n", failures == 0 ? "OK" : "FAILED", failures);
  return failures == 0 ? 0 : 1;
}
