// AdamW kernels vs torch.optim.AdamW on identical tensors: the fused bf16 kernel vs fused=True, the foreach kernel
// (torch's default implementation) vs foreach on bf16 and on f32 parameters. Parameters and both states must match
// torch's codes exactly. Reference from tools/hosts/torch/dump_adamw_reference.py.
// Usage: test_adamw_torch dump_dir
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "core/cuda_buffer.h"
#include "kernels/kernels.h"
#include "core/safetensors.h"
#include "core/tensor.h"

using namespace flashrt_train;

namespace {

int failures = 0;

// First number after "key": inside the object that follows "section": (or anywhere when section is empty).
double json_number(const std::string& text, const std::string& section, const std::string& key) {
  size_t pos = section.empty() ? 0 : text.find("\"" + section + "\"");
  if (pos == std::string::npos) throw std::runtime_error("meta section missing: " + section);
  pos = text.find("\"" + key + "\"", pos);
  if (pos == std::string::npos) throw std::runtime_error("meta key missing: " + key);
  return std::stod(text.substr(text.find(':', pos) + 1, 64));
}

// A tensor's bytes and dtype (bf16 or f32).
struct Codes {
  DType dtype = DType::BF16;
  std::vector<uint8_t> bytes;
  size_t n() const { return bytes.size() / dtype_size(dtype); }
  double value(size_t i) const {
    if (dtype == DType::BF16) {
      uint16_t v;
      std::memcpy(&v, bytes.data() + i * 2, 2);
      return bf16_to_f32(v);
    }
    float v;
    std::memcpy(&v, bytes.data() + i * 4, 4);
    return v;
  }
  uint32_t code(size_t i) const {
    uint32_t v = 0;
    std::memcpy(&v, bytes.data() + i * dtype_size(dtype), dtype_size(dtype));
    return v;
  }
};

Codes entry_codes(const SafetensorsFile& file, const std::string& name) {
  const auto* e = file.find(name);
  if (!e || (e->dtype != DType::BF16 && e->dtype != DType::F32)) throw std::runtime_error("bf16/f32 tensor missing: " + name);
  Codes c;
  c.dtype = e->dtype;
  c.bytes.assign(file.data(*e), file.data(*e) + (e->end - e->begin));
  return c;
}

void compare(const std::string& what, const Codes& got, const Codes& ref) {
  size_t mismatches = 0, first = got.n();
  for (size_t i = 0; i < got.n(); ++i) {
    if (got.code(i) != ref.code(i)) {
      if (!mismatches) first = i;
      ++mismatches;
    }
  }
  std::printf("[%s] %-32s %zu of %zu codes differ", mismatches ? "FAIL" : "PASS", what.c_str(), mismatches, got.n());
  if (mismatches) {
    std::printf(" (first at %zu: cpp %a / 0x%x, torch %a / 0x%x)", first, got.value(first), got.code(first), ref.value(first), ref.code(first));
    ++failures;
  }
  std::printf("\n");
}

// "key": true/false inside the object that follows "section":
bool json_bool(const std::string& text, const std::string& section, const std::string& key) {
  size_t pos = text.find("\"" + section + "\"");
  if (pos == std::string::npos) throw std::runtime_error("meta section missing: " + section);
  pos = text.find("\"" + key + "\"", pos);
  if (pos == std::string::npos) throw std::runtime_error("meta key missing: " + key);
  return text.compare(text.find(':', pos) + 1, 5, " true") == 0;
}

}  // namespace

int main(int argc, char** argv) {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  if (argc < 2) {
    std::fprintf(stderr, "usage: %s dump_dir\n", argv[0]);
    return 2;
  }
  const std::string dir = argv[1];
  std::ifstream meta_file(dir + "/adamw_torch.json");
  std::stringstream meta_stream;
  meta_stream << meta_file.rdbuf();
  const std::string meta = meta_stream.str();
  SafetensorsFile file(dir + "/adamw_torch.safetensors");
  const double beta1 = 0.9, beta2 = 0.95, eps = json_number(meta, "", "eps");

  for (const std::string name : {"recipe", "decay", "foreach_bf16", "foreach_f32", "foreach_bf16_decay", "foreach_f32_decay"}) {
    if (meta.find("\"" + name + "\"") == std::string::npos) {
      std::printf("case %s: not in the dump, skipped\n", name.c_str());
      continue;
    }
    const double lr = json_number(meta, name, "lr"), weight_decay = json_number(meta, name, "weight_decay");
    const double step = json_number(meta, name, "step"), coefficient = json_number(meta, name, "clip_coefficient");
    const bool fused = json_bool(meta, name, "fused");
    auto param = entry_codes(file, name + ".param0"), grad = entry_codes(file, name + ".grad0");
    auto m = entry_codes(file, name + ".exp_avg0"), v = entry_codes(file, name + ".exp_avg_sq0");
    const size_t n = param.n(), nbytes = param.bytes.size();
    std::printf("case %s (%s, %s): lr %.6e weight_decay %.1e step %.0f clip coefficient %.8f\n", name.c_str(), fused ? "fused" : "foreach",
                dtype_name(param.dtype), lr, weight_decay, step, coefficient);
    DeviceBuffer dp(nbytes), dg(nbytes), dm(nbytes), dv(nbytes);
    copy_host_to_device(dp.data(), param.bytes.data(), nbytes);
    copy_host_to_device(dg.data(), grad.bytes.data(), nbytes);
    copy_host_to_device(dm.data(), m.bytes.data(), nbytes);
    copy_host_to_device(dv.data(), v.bytes.data(), nbytes);
    if (fused) {
      if (param.dtype != DType::BF16) throw std::runtime_error("fused case must be bf16");
      // Bias corrections exactly as FlatAdamW::step computes them.
      const double bias_correction1 = 1.0 - std::pow(beta1, step);
      const double bias_correction2_sqrt = std::sqrt(1.0 - std::pow(beta2, step));
      kernels::adamw_step_bf16(static_cast<uint16_t*>(dp.data()), static_cast<uint16_t*>(dg.data()), static_cast<uint16_t*>(dm.data()),
                               static_cast<uint16_t*>(dv.data()), static_cast<int64_t>(n), static_cast<float>(coefficient), lr, beta1, beta2,
                               eps, weight_decay, bias_correction1, bias_correction2_sqrt);
    } else {
      kernels::adamw_step_foreach(param.dtype, dp.data(), dg.data(), dm.data(), dv.data(), static_cast<int64_t>(n), static_cast<float>(coefficient),
                                  lr, beta1, beta2, eps, weight_decay, static_cast<int64_t>(step));
    }
    copy_device_to_host(param.bytes.data(), dp.data(), nbytes);
    copy_device_to_host(m.bytes.data(), dm.data(), nbytes);
    copy_device_to_host(v.bytes.data(), dv.data(), nbytes);
    compare(name + " param", param, entry_codes(file, name + ".param1"));
    compare(name + " exp_avg", m, entry_codes(file, name + ".exp_avg1"));
    compare(name + " exp_avg_sq", v, entry_codes(file, name + ".exp_avg_sq1"));
  }
  std::printf("AdamW vs torch %s (%d failures)\n", failures == 0 ? "OK" : "FAILED", failures);
  return failures == 0 ? 0 : 1;
}
