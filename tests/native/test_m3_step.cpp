// M3: gradient clipping + fused AdamW vs the eager reference, then a second forward with the updated weights.
// Checks: bf16 total grad norm as torch reports it, step-0 learning rate, AdamW states for the dumped subset,
// parameters after one step, and the step-2 loss.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "core/arena.h"
#include "core/blas.h"
#include "core/cuda_buffer.h"
#include "kernels/kernels.h"
#include "core/optimizer.h"
#include "core/safetensors.h"
#include "models/pi05/flow_matching.h"
#include "models/pi05/step.h"
#include "core/weights.h"

using namespace flashrt_train;
using namespace flashrt_train::pi05;

namespace {

int failures = 0;

std::string read_text(const std::string& path) {
  std::ifstream f(path);
  if (!f) throw std::runtime_error("cannot read " + path);
  std::stringstream ss;
  ss << f.rdbuf();
  return ss.str();
}

// First numeric value after "key": in a JSON text; for arrays, the index-th element.
double json_number(const std::string& text, const std::string& key, int index = -1) {
  auto pos = text.find("\"" + key + "\"");
  if (pos == std::string::npos) throw std::runtime_error("meta key missing: " + key);
  pos = text.find(':', pos) + 1;
  if (index >= 0) {
    pos = text.find('[', pos) + 1;
    for (int i = 0; i < index; ++i) pos = text.find(',', pos) + 1;
  }
  return std::stod(text.substr(pos, 64));
}

std::map<std::string, std::string> read_index(const std::string& path) {
  const std::string text = read_text(path);
  std::vector<std::string> strings;
  for (size_t i = 0; i < text.size(); ++i) {
    if (text[i] != '"') continue;
    size_t j = i + 1;
    while (j < text.size() && text[j] != '"') ++j;
    strings.push_back(text.substr(i + 1, j - i - 1));
    i = j;
  }
  std::map<std::string, std::string> index;
  for (size_t i = 0; i + 1 < strings.size(); i += 2) index[strings[i]] = strings[i + 1];
  return index;
}

struct Metrics {
  double cosine, rel_l2;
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
  return {dot / std::sqrt(std::max(gn * rn, 1e-300)), std::sqrt(dn / std::max(rn, 1e-300))};
}

void expect(bool ok, const std::string& what) {
  std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
  if (!ok) ++failures;
}

DeviceBuffer upload_entry(const SafetensorsFile& file, const std::string& name, DTensor& out) {
  const auto* e = file.find(name);
  if (!e) throw std::runtime_error("input missing: " + name);
  DeviceBuffer buffer(e->end - e->begin);
  copy_host_to_device(buffer.data(), file.data(*e), e->end - e->begin);
  out = {buffer.data(), e->shape, e->dtype};
  return buffer;
}

// Uploads model.forward inputs from a dump file; buffers are appended to `keep`.
StepInputs load_inputs(const std::string& path, std::vector<DeviceBuffer>& keep) {
  SafetensorsFile inputs(path);
  StepInputs in;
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
  return in;
}

}  // namespace

int main(int argc, char** argv) {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  if (argc < 3) {
    std::fprintf(stderr, "usage: %s model.safetensors reference_dir\n", argv[0]);
    return 2;
  }
  const std::string ref_dir = argv[2];
  const std::string meta = read_text(ref_dir + "/meta.json");

  auto weights = ModelWeights::load(argv[1], out_of_graph);
  std::vector<DeviceBuffer> keep;
  StepInputs in = load_inputs(ref_dir + "/inputs.safetensors", keep);

  Blas blas;
  Arena arena(static_cast<size_t>(in.batch > 1 ? 5 : 2) << 30);
  const Config model_config;
  FlowMatchingObjective objective;
  Step trainer(weights, blas, arena, model_config, objective);
  AdamWConfig config;
  FlatAdamW optimizer(weights, config);
  DeviceBuffer grads(weights.grad_total_bytes());
  zero_device(grads.data(), grads.nbytes());
  std::printf("device free after optimizer state allocation: %.2f GiB\n", cuda_free_bytes() / 1073741824.0);

  // keep a host copy of the initial parameters to count how many elements the step changes
  std::vector<uint16_t> initial(weights.total_bytes() / 2);
  copy_device_to_host(initial.data(), weights.device_ptr(weights.params().front()), weights.total_bytes());

  size_t mark = arena.mark();
  StepState state;
  const double loss1 = trainer.forward(in, state).loss_mean;
  trainer.backward(in, state, grads);
  arena.release(mark);

  const auto clip = optimizer.clip(grads);
  const double ref_norm_torch = json_number(meta, "grad_total_norm_torch");
  const double ref_norm_fp64 = json_number(meta, "grad_total_norm_fp64");
  std::printf("grad norm: cpp bf16 %.6f (fp64 %.6f) vs eager bf16 %.6f (fp64 %.6f); clip coefficient %.8f\n", clip.total_norm,
              clip.total_norm_fp64, ref_norm_torch, ref_norm_fp64, clip.coefficient);
  expect(std::fabs(clip.total_norm_fp64 - ref_norm_fp64) / ref_norm_fp64 < 2e-3, "total grad norm (fp64) within 2e-3 of eager");
  expect(std::fabs(clip.total_norm - ref_norm_torch) <= 0.0625 + 1e-9, "torch-reported bf16 norm within one bf16 step of eager");

  const double lr0 = lr_at(config, 0);
  const double ref_lr0 = json_number(meta, "lr_step0");
  std::printf("lr step 0: cpp %.12e eager %.12e\n", lr0, ref_lr0);
  expect(std::fabs(lr0 - ref_lr0) <= 1e-18 + 1e-12 * ref_lr0, "step-0 learning rate");
  std::printf("lr check points: step 1 %.6e, 999 %.6e, 1000 %.6e, 15000 %.6e, 30000 %.6e\n", lr_at(config, 1), lr_at(config, 999),
              lr_at(config, 1000), lr_at(config, 15000), lr_at(config, 30000));

  // compare clipped grads' contribution through the AdamW states
  optimizer.step(grads, lr0);
  SafetensorsFile adam(ref_dir + "/adam_state_step1.safetensors");
  std::vector<uint16_t> m_host(weights.grad_total_bytes() / 2), v_host(weights.grad_total_bytes() / 2);
  copy_device_to_host(m_host.data(), optimizer.exp_avg().data(), weights.grad_total_bytes());
  copy_device_to_host(v_host.data(), optimizer.exp_avg_sq().data(), weights.grad_total_bytes());
  for (const auto& e : adam.entries()) {
    const bool is_sq = e.name.size() > 11 && e.name.compare(e.name.size() - 11, 11, ".exp_avg_sq") == 0;
    const std::string param_name = e.name.substr(0, e.name.rfind(is_sq ? ".exp_avg_sq" : ".exp_avg"));
    const auto& p = weights.get(param_name);
    const auto m = compare_bf16((is_sq ? v_host : m_host).data() + p.grad_offset / 2, reinterpret_cast<const uint16_t*>(adam.data(e)),
                                p.nbytes / 2);
    std::printf("  %-11s cos=%.8f rel_l2=%.3e  %s\n", is_sq ? "exp_avg_sq" : "exp_avg", m.cosine, m.rel_l2, param_name.c_str());
    if (m.cosine < 0.99) {
      std::printf("[FAIL] optimizer state cosine below 0.99\n");
      ++failures;
    }
  }

  // parameters after one step
  const auto index = read_index(ref_dir + "/params_step1.index.json");
  std::map<std::string, std::unique_ptr<SafetensorsFile>> shards;
  std::vector<uint16_t> after(weights.total_bytes() / 2);
  copy_device_to_host(after.data(), weights.device_ptr(weights.params().front()), weights.total_bytes());
  size_t changed_eager = 0, changed_cpp = 0, changed_both = 0, total = 0, identical = 0;
  for (const auto& [name, shard] : index) {
    if (!shards.count(shard)) shards[shard] = std::make_unique<SafetensorsFile>(ref_dir + "/" + shard);
    const auto* e = shards[shard]->find(name);
    const auto& p = weights.get(name);
    const uint16_t* ref = reinterpret_cast<const uint16_t*>(shards[shard]->data(*e));
    for (size_t i = 0; i < p.nbytes / 2; ++i) {
      const uint16_t before = initial[p.offset / 2 + i], mine = after[p.offset / 2 + i];
      const bool ce = ref[i] != before, cc = mine != before;
      changed_eager += ce;
      changed_cpp += cc;
      changed_both += ce && cc;
      identical += ref[i] == mine;
      ++total;
    }
  }
  std::printf("params after step: %zu elements, identical to eager %zu (%.6f%%); changed by eager %zu, by cpp %zu, both %zu\n", total,
              identical, 100.0 * identical / total, changed_eager, changed_cpp, changed_both);
  expect(identical >= total - total / 1000, "parameters after one step identical to eager for >= 99.9% of elements");

  // step 2 forward with the updated weights, on the step-2 sample and noise eager used
  const std::string step2_path = ref_dir + "/inputs_step2.safetensors";
  if (!std::ifstream(step2_path).good()) {
    std::printf("[FAIL] %s missing (re-dump the reference with the step-2 capture)\n", step2_path.c_str());
    ++failures;
  } else {
    StepInputs in2 = load_inputs(step2_path, keep);
    mark = arena.mark();
    StepState state2;
    const StepOutputs out2 = trainer.forward(in2, state2);
    std::vector<float> got(out2.loss_elements.numel());
    copy_device_to_host(got.data(), out2.loss_elements.data, got.size() * sizeof(float));
    arena.release(mark);
    const double ref_loss1 = json_number(meta, "bench_losses", 0), ref_loss2 = json_number(meta, "bench_losses", 1);
    std::printf("loss step1: cpp %.8f eager %.8f | step2: cpp %.8f eager %.8f (rel %.3e)\n", loss1, ref_loss1, out2.loss_mean,
                ref_loss2, std::fabs(out2.loss_mean - ref_loss2) / ref_loss2);
    expect(std::fabs(out2.loss_mean - ref_loss2) / ref_loss2 < 5e-4, "step-2 loss mean within 5e-4 of eager");
    SafetensorsFile losses2(ref_dir + "/losses_step2.safetensors");
    const auto& e = *losses2.find("losses_after_forward");
    double dn = 0, rn = 0;
    for (size_t i = 0; i < got.size(); ++i) {
      float r;
      std::memcpy(&r, losses2.data(e) + i * 4, 4);
      dn += (double(got[i]) - r) * (double(got[i]) - r);
      rn += double(r) * r;
    }
    const double rel = std::sqrt(dn / rn);
    std::printf("step-2 per-element loss rel_l2 %.3e\n", rel);
    expect(rel <= 2.5e-3, "step-2 per-element loss rel-L2 <= 2.5e-3");
  }

  std::printf("M3 step %s (%d failures)\n", failures == 0 ? "OK" : "FAILED", failures);
  return failures == 0 ? 0 : 1;
}
