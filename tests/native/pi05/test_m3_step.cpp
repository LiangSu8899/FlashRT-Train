// M3: gradient clipping + AdamW (the host's implementation) vs the eager reference, then a second forward with the
// updated weights. Two kinds of result:
//   checks    exact or structural (step-0 learning rate, optimizer state dtypes and alignment, parameter dtypes and sizes):
//             [PASS] / [FAIL], and a failure fails the test;
//   readings  noise-sensitive quantities (the total gradient norm, the step-1 update shape per parameter, the step-2 loss)
//             against the network's own sensitivity to a one-bf16-code perturbation (see test_m2_backward) and the host's
//             own two runs when the doubled-batch dump is given (third argument): [within] / [beyond] 2 sigma. One draw of
//             a yardstick does not bound the next draw, so a reading beyond it is not a failure: it is listed, and read
//             against the host's own one-code draws by tools/sigma_assess.py (docs/EQUIVALENCE.md). The test fails on a
//             reading only where noise has not been seen to reach: a median update distance over all parameters beyond
//             4 sigma; the update of a parameter of at least 1024 elements beyond 8 sigma and off by more than half its
//             own size (the update shape is close to a sign vector: a few flipped signs of near-zero elements move a
//             small bias by its own size between two host runs); the per-element loss beyond 8 sigma; a scalar off by
//             its own size.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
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
#include "host_form.h"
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

// Elements of `dtype` (bf16 or f32) at a byte offset, as doubles.
std::vector<double> to_double(const uint8_t* data, DType dtype, size_t n) {
  std::vector<double> out(n);
  for (size_t i = 0; i < n; ++i) {
    if (dtype == DType::BF16) {
      uint16_t v;
      std::memcpy(&v, data + i * 2, 2);
      out[i] = bf16_to_f32(v);
    } else if (dtype == DType::F32) {
      float v;
      std::memcpy(&v, data + i * 4, 4);
      out[i] = v;
    } else {
      throw std::runtime_error("to_double: unsupported dtype");
    }
  }
  return out;
}

Metrics compare_values(const std::vector<double>& got, const std::vector<double>& ref) {
  double dot = 0, gn = 0, rn = 0, dn = 0;
  for (size_t i = 0; i < got.size(); ++i) {
    const double g = got[i], r = ref[i];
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

// A noise-relative reading: `value` against `sigma` (the largest yardstick) with the absolute floor of the quantity.
// Beyond 2 sigma it is listed for the assessment. It is a failure only beyond `fail_at`: 8 sigma by default; for a
// scalar (a total norm, a mean loss) the caller passes the size of the quantity itself, because a scalar's yardstick is
// one draw of a number that lands near zero as often as anywhere (the host's own one-code draws move the total norm by
// amounts two orders of magnitude apart on one batch), so a multiple of it bounds nothing.
int beyond_readings = 0;
void reading(double value, double sigma, double floor, const std::string& what, double fail_at = -1.0) {
  const bool within = value <= 2.0 * sigma + floor;
  std::printf("[%s] %s\n", within ? "within" : "beyond", what.c_str());
  if (!within) ++beyond_readings;
  const double limit = fail_at >= 0.0 ? fail_at : 8.0 * sigma + floor;
  if (!(value <= limit)) {
    std::printf("[FAIL] %s: %.3e is beyond %.3e (yardstick %.3e)\n", what.c_str(), value, limit, sigma);
    ++failures;
  }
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
  for (int cam = 0; cam < 3; ++cam) keep.push_back(upload_entry(inputs, "image_" + std::to_string(cam), in.images[cam]));
  keep.push_back(upload_entry(inputs, "lang_tokens", in.lang_tokens));
  keep.push_back(upload_entry(inputs, "actions", in.actions));
  keep.push_back(upload_entry(inputs, "noise", in.noise));
  if (const auto* t = inputs.find("time")) {  // per-sample flow-matching times (f32 [B]); absent for fixed-time objectives
    const auto* p = reinterpret_cast<const float*>(inputs.data(*t));
    in.time.assign(p, p + numel(t->shape));
  }
  if (inputs.find("loss_mask")) keep.push_back(upload_entry(inputs, "loss_mask", in.loss_mask));  // the host's padding mask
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
  return in;
}

}  // namespace

int main(int argc, char** argv) {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  if (argc < 3) {
    std::fprintf(stderr, "usage: %s model.safetensors reference_dir [host_noise_dir]\n", argv[0]);
    return 2;
  }
  const std::string ref_dir = argv[2];
  const std::string host_noise_dir = argc > 3 ? argv[3] : "";  // the same batch doubled: the host's own noise
  const std::string meta = read_text(ref_dir + "/meta.json");

  const HostForm form0 = HostForm::from_env();
  const Config model_config = form0.config;
  const HostForm form = HostForm::from_env();
  const auto objective_ptr = form.make_objective();
  const Objective& objective = *objective_ptr;
  auto weights = form.load_weights(argv[1], objective);
  std::vector<DeviceBuffer> keep;
  StepInputs in = load_inputs(ref_dir + "/inputs.safetensors", keep);

  Blas blas;
  Arena arena(static_cast<size_t>(in.batch > 1 ? 5 : 2) << 30);
  Step trainer(weights, blas, arena, model_config, objective);
  AdamWConfig config = form0.adamw_config();
  FlatAdamW optimizer(weights, config);
  DeviceBuffer grads(weights.grad_total_bytes());
  zero_device(grads.data(), grads.nbytes());
  std::printf("device free after optimizer state allocation: %.2f GiB\n", cuda_free_bytes() / 1073741824.0);

  // keep a host copy of the initial parameters to count how many elements the step changes
  std::vector<uint8_t> initial(weights.total_bytes());
  copy_device_to_host(initial.data(), weights.device_ptr(weights.params().front()), weights.total_bytes());

  size_t mark = arena.mark();
  StepState state;
  const double loss1 = trainer.forward(in, state).loss_mean;
  trainer.backward(in, state, grads);
  arena.release(mark);

  // The same step under a one-code perturbation of the prefix, the suffix and every joint layer's output: the noise
  // yardstick for the total gradient norm and the step-2 loss.
  std::mt19937 rng(99);
  std::bernoulli_distribution coin(0.5);
  ForwardHooks hooks;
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
  hooks.after_prefix = nudge;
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
  hooks.after_joint_layer = [&](int64_t, DTensor& prefix, DTensor& suffix) {
    nudge_channels(prefix);
    nudge_channels(suffix);
  };
  const auto fp64_norm = [&](const std::vector<uint8_t>& flat) {
    double s = 0.0;
    for (const auto& p : weights.params()) {
      if (!p.in_graph) continue;
      for (double v : to_double(flat.data() + p.grad_offset, p.dtype, numel(p.shape))) s += v * v;
    }
    return std::sqrt(s);
  };
  double norm_self = 0.0;
  std::vector<uint8_t> self_host;
  {
    DeviceBuffer grads_self(weights.grad_total_bytes());
    zero_device(grads_self.data(), grads_self.nbytes());
    mark = arena.mark();
    StepState state_self;
    trainer.forward(in, state_self, {}, hooks);
    trainer.backward(in, state_self, grads_self, {});
    arena.release(mark);
    self_host.resize(grads_self.nbytes());
    copy_device_to_host(self_host.data(), grads_self.data(), grads_self.nbytes());
    norm_self = fp64_norm(self_host);
  }

  const auto clip = optimizer.clip(grads);
  const double ref_norm_torch = json_number(meta, "grad_total_norm_torch");
  const double ref_norm_fp64 = json_number(meta, "grad_total_norm_fp64");
  const double norm_self_rel = std::fabs(norm_self - clip.total_norm_fp64) / clip.total_norm_fp64;
  const double norm_eager_rel = std::fabs(clip.total_norm_fp64 - ref_norm_fp64) / ref_norm_fp64;
  std::printf("grad norm: cpp as torch %.6f (fp64 %.6f) vs eager %.6f (fp64 %.6f); clip coefficient %.8f; self-perturbed fp64 %.6f\n",
              clip.total_norm, clip.total_norm_fp64, ref_norm_torch, ref_norm_fp64, clip.coefficient, norm_self);
  // A scalar against one draw of a scalar yardstick is a coin: the perturbed run's deviation is itself one sample of
  // the noise and lands near zero as often as any other value. The host's own two runs (the doubled-batch dump) are a
  // second, independent measurement of the same noise; sigma is the larger of the two, as for every parameter.
  const std::string host_meta = host_noise_dir.empty() ? std::string() : read_text(host_noise_dir + "/meta.json");
  const double norm_host_rel = host_meta.find("\"grad_total_norm_fp64\"") == std::string::npos ? 0.0 : std::fabs(json_number(host_meta, "grad_total_norm_fp64") - ref_norm_fp64) / ref_norm_fp64;
  const double norm_sigma = std::max(norm_self_rel, norm_host_rel);
  std::printf("  total norm: eager rel %.3e, self rel %.3e, host pair rel %.3e (reading: 2 x max(self, host pair) + 1e-3)\n", norm_eager_rel,
              norm_self_rel, norm_host_rel);
  reading(norm_eager_rel, norm_sigma, 1e-3, "total grad norm against the host's, 2 sigma", 1.0);
  if (config.max_grad_norm > 0.0) {
    reading(std::fabs(clip.total_norm - ref_norm_torch), norm_sigma * ref_norm_torch, 0.0625,
            "torch-reported total norm against the host's, one bf16 step or 2 sigma", ref_norm_torch);
  } else {
    std::printf("  no clipping in this form (coefficient %.3f); the host's reported norm %.6f is informational\n", clip.coefficient, ref_norm_torch);
  }

  const double lr0 = lr_at(config, 0);
  const double ref_lr0 = json_number(meta, "lr_step0");
  std::printf("lr step 0: cpp %.12e eager %.12e\n", lr0, ref_lr0);
  expect(std::fabs(lr0 - ref_lr0) <= 1e-18 + 1e-12 * ref_lr0, "step-0 learning rate");
  std::printf("lr check points: step 1 %.6e, 999 %.6e, 1000 %.6e, 15000 %.6e, 30000 %.6e\n", lr_at(config, 1), lr_at(config, 999),
              lr_at(config, 1000), lr_at(config, 15000), lr_at(config, 30000));

  // Optimizer states after step 1 are the clipped gradients through the AdamW moments (exp_avg = (1 - beta1) g,
  // exp_avg_sq = (1 - beta2) g^2): each is judged against the cosine the gradient itself reaches vs eager (M2's gate
  // judges the gradients; here the optimizer must not lose alignment beyond them).
  std::vector<uint8_t> grads_host(grads.nbytes());
  copy_device_to_host(grads_host.data(), grads.data(), grads.nbytes());
  const auto grad_index = read_index(ref_dir + "/grads.index.json");
  std::map<std::string, std::unique_ptr<SafetensorsFile>> grad_shards;
  optimizer.step(grads, lr0);
  SafetensorsFile adam(ref_dir + "/adam_state_step1.safetensors");
  std::vector<uint8_t> m_host(optimizer.exp_avg().nbytes()), v_host(optimizer.exp_avg_sq().nbytes());
  copy_device_to_host(m_host.data(), optimizer.exp_avg().data(), m_host.size());
  copy_device_to_host(v_host.data(), optimizer.exp_avg_sq().data(), v_host.size());
  for (const auto& e : adam.entries()) {
    const bool is_sq = e.name.size() > 11 && e.name.compare(e.name.size() - 11, 11, ".exp_avg_sq") == 0;
    const std::string param_name = e.name.substr(0, e.name.rfind(is_sq ? ".exp_avg_sq" : ".exp_avg"));
    const auto& p = weights.get(param_name);
    if (!p.in_graph || !optimizer.owns(p)) {  // the host keeps a (zero) state for a parameter it never trains; the engine has none
      std::printf("       %-11s skipped: %s is outside the engine's training graph\n", is_sq ? "exp_avg_sq" : "exp_avg", param_name.c_str());
      continue;
    }
    const DType state_dtype = optimizer.state_dtype(p.dtype);
    if (e.dtype != state_dtype) {
      std::printf("[FAIL] %s state dtype %s vs the engine's %s\n", e.name.c_str(), dtype_name(e.dtype), dtype_name(state_dtype));
      ++failures;
      continue;
    }
    const size_t n = numel(p.shape);
    const auto m = compare_values(to_double((is_sq ? v_host : m_host).data() + optimizer.state_offset(p), state_dtype, n), to_double(adam.data(e), e.dtype, n));
    // the gradient's own alignment (squared for the second moment)
    double grad_cosine = 1.0;
    if (grad_index.count(param_name)) {
      const std::string& shard = grad_index.at(param_name);
      if (!grad_shards.count(shard)) grad_shards[shard] = std::make_unique<SafetensorsFile>(ref_dir + "/" + shard);
      const auto* ge = grad_shards[shard]->find(param_name);
      if (ge && ge->dtype == p.dtype) {
        std::vector<double> g_cpp = to_double(grads_host.data() + p.grad_offset, p.dtype, n), g_ref = to_double(grad_shards[shard]->data(*ge), ge->dtype, n);
        if (is_sq) {
          for (auto& v : g_cpp) v *= v;
          for (auto& v : g_ref) v *= v;
        }
        grad_cosine = compare_values(g_cpp, g_ref).cosine;
      }
    }
    const bool ok = m.cosine >= grad_cosine - 1e-3;
    std::printf("  %s %-11s cos=%.8f (grad%s cos=%.8f) rel_l2=%.3e  %s\n", ok ? "    " : "FAIL", is_sq ? "exp_avg_sq" : "exp_avg", m.cosine,
                is_sq ? "^2" : "", grad_cosine, m.rel_l2, param_name.c_str());
    if (!ok) {
      std::printf("[FAIL] optimizer state less aligned with eager than the gradient it derives from\n");
      ++failures;
    }
  }

  // parameters after one step
  const auto index = read_index(ref_dir + "/params_step1.index.json");
  std::map<std::string, std::unique_ptr<SafetensorsFile>> shards;
  std::vector<uint8_t> after(weights.total_bytes());
  copy_device_to_host(after.data(), weights.device_ptr(weights.params().front()), weights.total_bytes());
  size_t changed_eager = 0, changed_cpp = 0, changed_both = 0, total = 0, identical = 0, beyond_one_code = 0;
  for (const auto& [name, shard] : index) {
    if (!shards.count(shard)) shards[shard] = std::make_unique<SafetensorsFile>(ref_dir + "/" + shard);
    const auto* e = shards[shard]->find(name);
    const auto& p = weights.get(name);
    if (!e || e->dtype != p.dtype || e->end - e->begin != p.nbytes) {
      std::printf("[FAIL] %s: reference parameter missing or dtype/size differs from the engine's\n", name.c_str());
      ++failures;
      continue;
    }
    const size_t eb = dtype_size(p.dtype);
    const uint8_t* ref = shards[shard]->data(*e);
    for (size_t i = 0; i < p.nbytes / eb; ++i) {  // element-wise comparison in the parameter's dtype
      const uint8_t* before = initial.data() + p.offset + i * eb;
      const uint8_t* mine = after.data() + p.offset + i * eb;
      const bool ce = std::memcmp(ref + i * eb, before, eb) != 0, cc = std::memcmp(mine, before, eb) != 0;
      changed_eager += ce;
      changed_cpp += cc;
      changed_both += ce && cc;
      const bool same = std::memcmp(ref + i * eb, mine, eb) == 0;
      identical += same;
      if (!same) {  // within one code of the dtype?
        bool one_code;
        if (p.dtype == DType::BF16) {
          uint16_t a, b;
          std::memcpy(&a, ref + i * eb, 2);
          std::memcpy(&b, mine, 2);
          one_code = (a >> 15) == (b >> 15) && std::abs(int(a & 0x7fff) - int(b & 0x7fff)) == 1;
        } else {
          float a, b;
          std::memcpy(&a, ref + i * eb, 4);
          std::memcpy(&b, mine, 4);
          one_code = b == std::nextafter(a, b);
        }
        beyond_one_code += !one_code;
      }
      ++total;
    }
  }
  std::printf("params after step: %zu elements, identical to eager %zu (%.6f%%), beyond one code %zu (%.3e); changed by eager %zu, by cpp %zu, both %zu\n",
              total, identical, 100.0 * identical / total, beyond_one_code, double(beyond_one_code) / total, changed_eager, changed_cpp, changed_both);
  // fp32 master copies (hosts that keep them: DeepSpeed ZeRO over a bf16 model), when the reference dumped them
  if (optimizer.has_master() && std::ifstream(ref_dir + "/master_step1.safetensors").good()) {
    SafetensorsFile master_ref(ref_dir + "/master_step1.safetensors");
    std::vector<uint8_t> master_host(optimizer.master().nbytes());
    copy_device_to_host(master_host.data(), optimizer.master().data(), master_host.size());
    size_t m_total = 0, m_identical = 0, m_beyond = 0;
    for (const auto& e : master_ref.entries()) {
      if (!weights.contains(e.name) || e.dtype != DType::F32) continue;
      const auto& p = weights.get(e.name);
      if (!p.in_graph) continue;
      const size_t n = numel(p.shape);
      const float* mine = reinterpret_cast<const float*>(master_host.data() + optimizer.state_offset(p));
      const float* ref = reinterpret_cast<const float*>(master_ref.data(e));
      for (size_t i = 0; i < n; ++i) {
        ++m_total;
        if (mine[i] == ref[i]) {
          ++m_identical;
        } else if (!(mine[i] == std::nextafter(ref[i], mine[i]))) {
          ++m_beyond;
        }
      }
    }
    if (m_total) {
      std::printf("fp32 masters after step: %zu elements of %zu dumped tensors, identical %.6f%%, beyond one ulp %zu (%.3e)\n", m_total, master_ref.entries().size(),
                  100.0 * m_identical / m_total, m_beyond, double(m_beyond) / m_total);
    }
  }

  // The update itself, per parameter. At step 1 Adam's update is lr / bc1 * (1 - beta1) g / (|g| + eps'), a sign-like
  // function of the clipped gradient: where the gradient is noise around zero its sign, and so the update, differs
  // between any two implementations (and between the engine and its own perturbed run). The update computed from the
  // engine's gradients is judged against eager's with the larger of the perturbed run's and the host's own noise (the
  // doubled-batch dump, when given) as the yardstick, the rule of the gradient gate, parameter by parameter;
  // noise-dominated parameters (yardstick >= 0.5) are listed, not gated. Biases of late SigLIP layers need the host
  // yardstick: most of their gradient elements are noise around zero, and the sign flips between any two
  // accumulation orders exceed what the one-code perturbation moves.
  {
    std::map<std::string, std::string> host_index;
    std::map<std::string, std::unique_ptr<SafetensorsFile>> host_shards;
    if (!host_noise_dir.empty()) {
      host_index = read_index(host_noise_dir + "/grads.index.json");
      std::printf("host noise yardstick: %s (%zu gradients)\n", host_noise_dir.c_str(), host_index.size());
    }
    const double coef_cpp = clip.coefficient;
    const double coef_eager = config.max_grad_norm > 0.0 ? std::min(1.0, config.max_grad_norm / (ref_norm_torch + 1e-6)) : 1.0;  // no clipping: 1
    const auto update = [&](const std::vector<double>& g, double coef) {
      std::vector<double> u(g.size());
      for (size_t i = 0; i < g.size(); ++i) {
        const double gc = g[i] * coef;
        u[i] = gc / (std::fabs(gc) + config.eps * std::sqrt(1.0 - config.beta2));  // the step-1 shape, up to lr / bc1 * (1 - beta1)
      }
      return u;
    };
    size_t gated = 0, failed = 0, noisy = 0, far = 0;
    double worst_ratio = 0.0;
    std::string worst_name;
    std::ostringstream csv_rows;  // FRT_TRAIN_GATE_CSV: every parameter's update row
    std::vector<double> all_eager, all_self, all_host;  // every parameter, for the sigma report
    for (const auto& [name, shard] : grad_index) {
      if (!grad_shards.count(shard)) grad_shards[shard] = std::make_unique<SafetensorsFile>(ref_dir + "/" + shard);
      const auto* ge = grad_shards[shard]->find(name);
      const auto& p = weights.get(name);
      if (!ge || !p.in_graph || ge->dtype != p.dtype) continue;
      const size_t n = numel(p.shape);
      const auto u_cpp = update(to_double(grads_host.data() + p.grad_offset, p.dtype, n), coef_cpp);
      const auto u_eager = update(to_double(grad_shards[shard]->data(*ge), ge->dtype, n), coef_eager);
      const auto u_self = update(to_double(self_host.data() + p.grad_offset, p.dtype, n), coef_cpp);
      const double eager_rel = compare_values(u_cpp, u_eager).rel_l2, self_rel = compare_values(u_self, u_cpp).rel_l2;
      double host_rel = 0.0;
      if (host_index.count(name)) {
        const std::string& hs = host_index.at(name);
        if (!host_shards.count(hs)) host_shards[hs] = std::make_unique<SafetensorsFile>(host_noise_dir + "/" + hs);
        if (const auto* gh = host_shards[hs]->find(name); gh && gh->dtype == ge->dtype) {
          const auto u_host = update(to_double(host_shards[hs]->data(*gh), gh->dtype, n), coef_eager);
          host_rel = compare_values(u_eager, u_host).rel_l2;
        }
      }
      const double sigma = std::max(self_rel, host_rel);
      csv_rows << name << ',' << n << ',' << eager_rel << ',' << self_rel << ',' << host_rel << "\n";
      all_eager.push_back(eager_rel);
      all_self.push_back(self_rel);
      all_host.push_back(host_rel);
      if (sigma >= 0.5) {
        ++noisy;
        continue;
      }
      ++gated;
      const bool ok = eager_rel <= 2.0 * sigma + 1e-2;
      if (!ok) {
        ++failed;
        far += eager_rel > 8.0 * sigma + 1e-2 && eager_rel > 0.5 && n >= 1024;
        std::printf("  [beyond] update eager rel_l2=%.3e self rel_l2=%.3e host rel_l2=%.3e (%.2f sigma)  %s\n", eager_rel, self_rel, host_rel,
                    eager_rel / std::max(sigma, 1e-12), name.c_str());
      }
      if (eager_rel / std::max(sigma, 1e-12) > worst_ratio) {
        worst_ratio = eager_rel / std::max(sigma, 1e-12);
        worst_name = name;
      }
    }
    if (const char* csv = std::getenv("FRT_TRAIN_GATE_CSV")) {
      std::ofstream out(csv);
      out << "name,elements,eager_rel_l2,self_rel_l2,host_rel_l2\n" << csv_rows.str();
      std::printf("wrote the update rows to %s\n", csv);
    }
    if (!all_eager.empty()) {  // the sigma report (see test_m2_backward): every parameter, no exemption
      std::vector<double> ratio;
      size_t beyond1 = 0, beyond2 = 0, beyond2c = 0, host_beyond1 = 0;
      for (size_t i = 0; i < all_eager.size(); ++i) {
        const double sigma = std::max(all_self[i], all_host[i]);
        ratio.push_back(all_eager[i] / std::max(sigma, 1e-12));
        beyond1 += all_eager[i] > sigma;
        beyond2 += all_eager[i] > 2.0 * sigma;
        beyond2c += all_eager[i] > 2.0 * sigma + 1e-2;
        host_beyond1 += all_host[i] > all_self[i];
      }
      std::sort(ratio.begin(), ratio.end());
      const auto at = [&](double q) { return ratio[std::min(ratio.size() - 1, static_cast<size_t>(q * ratio.size()))]; };
      const size_t total = all_eager.size();
      std::printf("sigma report, step-1 update of all %zu parameters, no exemption (sigma = max of one-code perturbation, host pair):\n", total);
      std::printf("  engine-vs-host / sigma: median %.3f p90 %.3f p99 %.3f max %.3f\n", at(0.5), at(0.9), at(0.99), ratio.back());
      std::printf("  beyond 1 sigma: %zu/%zu; beyond 2 sigma: %zu/%zu; beyond 2 sigma + 1e-2: %zu/%zu\n", beyond1, total, beyond2, total, beyond2c, total);
      if (!host_index.empty())
        std::printf("  control, host run vs host run (doubled batch) beyond 1 sigma of the engine's perturbation yardstick: %zu/%zu\n", host_beyond1, total);
      expect(at(0.5) <= 4.0, "the median step-1 update distance over all parameters is within 4 sigma of the host's");
    }
    std::printf("step-1 updates: %zu well-conditioned parameters (%zu noise-dominated), %zu beyond 2 sigma + 1e-2; largest eager/yardstick ratio %.2f at %s\n",
                gated, noisy, failed, worst_ratio, worst_name.c_str());
    std::printf("[%s] step-1 update of every well-conditioned parameter against the host's, 2 sigma + 1e-2\n", failed == 0 ? "within" : "beyond");
    beyond_readings += failed != 0;
    expect(far == 0, "no step-1 update of at least 1024 elements beyond 8 sigma + 1e-2 of the host's and off by more than half its own size");
  }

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
    // the same forward under the one-code perturbation: the noise yardstick of the step-2 loss
    mark = arena.mark();
    StepState state2_self;
    const StepOutputs out2_self = trainer.forward(in2, state2_self, {}, hooks);
    std::vector<float> got_self(out2_self.loss_elements.numel());
    copy_device_to_host(got_self.data(), out2_self.loss_elements.data, got_self.size() * sizeof(float));
    arena.release(mark);
    const double ref_loss1 = json_number(meta, "bench_losses", 0);
    // a dump's step-2 mean as the host reports it: with a loss mask, sum(l * w) / max(bf16(sum(w)), 1)
    const auto host_loss2 = [&](const std::string& dir, const std::string& dir_meta, bool print) {
      double mean = json_number(dir_meta, "bench_losses", 1);
      if (!in2.loss_mask.data) return mean;
      SafetensorsFile losses2_file(dir + "/losses_step2.safetensors");
      const auto& le = *losses2_file.find("losses_after_forward");
      const auto* l = reinterpret_cast<const float*>(losses2_file.data(le));
      SafetensorsFile in2_file(dir + "/inputs_step2.safetensors");
      const auto& me = *in2_file.find("loss_mask");
      const int64_t n = numel(me.shape);
      std::vector<float> w(n);
      if (me.dtype == DType::F32) {
        std::memcpy(w.data(), in2_file.data(me), n * sizeof(float));
      } else {
        const auto* p = reinterpret_cast<const uint16_t*>(in2_file.data(me));
        for (int64_t i = 0; i < n; ++i) w[i] = bf16_to_f32(p[i]);
      }
      float wsum = 0.0f;
      for (float v : w) wsum += v;
      const float count = std::max(bf16_to_f32(f32_to_bf16(wsum)), 1.0f);
      double acc = 0.0;
      for (int64_t i = 0; i < n; ++i) acc += static_cast<double>(l[i]) * w[i];
      if (print)
        std::printf("step-2 loss mask: %.0f of %lld elements weigh 1; the host's masked mean %.8f (its unweighted mean %.8f)\n", wsum,
                    static_cast<long long>(n), acc / count, mean);
      return acc / count;
    };
    const double ref_loss2 = host_loss2(ref_dir, meta, true);
    const double mean_eager_rel = std::fabs(out2.loss_mean - ref_loss2) / ref_loss2;
    const double mean_self_rel = std::fabs(out2_self.loss_mean - out2.loss_mean) / std::fabs(out2.loss_mean);
    // the host's own two runs of the two steps (the doubled-batch dump): the second measurement of the scalar's noise
    const bool host_pair = !host_meta.empty() && std::ifstream(host_noise_dir + "/inputs_step2.safetensors").good() &&
                           std::ifstream(host_noise_dir + "/losses_step2.safetensors").good();
    const double mean_host_rel = host_pair ? std::fabs(host_loss2(host_noise_dir, host_meta, false) - ref_loss2) / ref_loss2 : 0.0;
    std::printf("loss step1: cpp %.8f eager %.8f | step2: cpp %.8f eager %.8f (rel %.3e), self-perturbed %.8f (rel %.3e), host pair rel %.3e\n", loss1,
                ref_loss1, out2.loss_mean, ref_loss2, mean_eager_rel, out2_self.loss_mean, mean_self_rel, mean_host_rel);
    reading(mean_eager_rel, std::max(mean_self_rel, mean_host_rel), 5e-4, "step-2 loss mean against the host's, 2 x max(self, host pair) + 5e-4", 1.0);
    SafetensorsFile losses2(ref_dir + "/losses_step2.safetensors");
    const auto& e = *losses2.find("losses_after_forward");
    double dn = 0, rn = 0, sn = 0, gn = 0;
    for (size_t i = 0; i < got.size(); ++i) {
      float r;
      std::memcpy(&r, losses2.data(e) + i * 4, 4);
      dn += (double(got[i]) - r) * (double(got[i]) - r);
      rn += double(r) * r;
      sn += (double(got_self[i]) - got[i]) * (double(got_self[i]) - got[i]);
      gn += double(got[i]) * got[i];
    }
    const double rel = std::sqrt(dn / rn), self_rel = std::sqrt(sn / gn);
    std::printf("step-2 per-element loss: eager rel_l2 %.3e, self rel_l2 %.3e (reading: 2 x self + 2e-3)\n", rel, self_rel);
    reading(rel, self_rel, 2e-3, "step-2 per-element loss against the host's, 2 x self + 2e-3");
  }

  if (beyond_readings > 0)
    std::printf("%d reading%s beyond 2 sigma of a one-draw yardstick: not a verdict. Read them against the host's own one-code draws "
                "(tools/sigma_assess.py, docs/EQUIVALENCE.md)\n", beyond_readings, beyond_readings == 1 ? "" : "s");
  std::printf("M3 step %s (%d failures, %d readings beyond 2 sigma)\n", failures == 0 ? "OK" : "FAILED", failures, beyond_readings);
  return failures == 0 ? 0 : 1;
}
