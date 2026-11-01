// AdamW kernel vs torch.optim.AdamW(fused=True) on identical bf16 tensors: parameters and both states must match
// torch's bf16 codes exactly. Reference from tools/dump_adamw_reference.py.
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

std::vector<uint16_t> entry_codes(const SafetensorsFile& file, const std::string& name) {
  const auto* e = file.find(name);
  if (!e || e->dtype != DType::BF16) throw std::runtime_error("bf16 tensor missing: " + name);
  const size_t n = (e->end - e->begin) / 2;
  std::vector<uint16_t> codes(n);
  std::memcpy(codes.data(), file.data(*e), n * 2);
  return codes;
}

void compare(const std::string& what, const std::vector<uint16_t>& got, const std::vector<uint16_t>& ref) {
  size_t mismatches = 0, first = got.size();
  for (size_t i = 0; i < got.size(); ++i) {
    if (got[i] != ref[i]) {
      if (!mismatches) first = i;
      ++mismatches;
    }
  }
  std::printf("[%s] %-28s %zu of %zu codes differ", mismatches ? "FAIL" : "PASS", what.c_str(), mismatches, got.size());
  if (mismatches) {
    std::printf(" (first at %zu: cpp %a / 0x%04x, torch %a / 0x%04x)", first, bf16_to_f32(got[first]), got[first], bf16_to_f32(ref[first]),
                ref[first]);
    ++failures;
  }
  std::printf("\n");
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

  for (const std::string name : {"recipe", "decay"}) {
    const double lr = json_number(meta, name, "lr"), weight_decay = json_number(meta, name, "weight_decay");
    const double step = json_number(meta, name, "step"), coefficient = json_number(meta, name, "clip_coefficient");
    std::printf("case %s: lr %.6e weight_decay %.1e step %.0f clip coefficient %.6f\n", name.c_str(), lr, weight_decay, step, coefficient);
    auto param = entry_codes(file, name + ".param0"), grad = entry_codes(file, name + ".grad0");
    auto m = entry_codes(file, name + ".exp_avg0"), v = entry_codes(file, name + ".exp_avg_sq0");
    const size_t n = param.size();
    DeviceBuffer dp(n * 2), dg(n * 2), dm(n * 2), dv(n * 2);
    copy_host_to_device(dp.data(), param.data(), n * 2);
    copy_host_to_device(dg.data(), grad.data(), n * 2);
    copy_host_to_device(dm.data(), m.data(), n * 2);
    copy_host_to_device(dv.data(), v.data(), n * 2);
    // Bias corrections exactly as FlatAdamW::step computes them.
    const double bias_correction1 = 1.0 - std::pow(beta1, step);
    const double bias_correction2_sqrt = std::sqrt(1.0 - std::pow(beta2, step));
    kernels::adamw_step_bf16(static_cast<uint16_t*>(dp.data()), static_cast<uint16_t*>(dg.data()), static_cast<uint16_t*>(dm.data()),
                             static_cast<uint16_t*>(dv.data()), static_cast<int64_t>(n), static_cast<float>(coefficient), lr, beta1, beta2,
                             eps, weight_decay, bias_correction1, bias_correction2_sqrt);
    copy_device_to_host(param.data(), dp.data(), n * 2);
    copy_device_to_host(m.data(), dm.data(), n * 2);
    copy_device_to_host(v.data(), dv.data(), n * 2);
    compare(name + " param", param, entry_codes(file, name + ".param1"));
    compare(name + " exp_avg", m, entry_codes(file, name + ".exp_avg1"));
    compare(name + " exp_avg_sq", v, entry_codes(file, name + ".exp_avg_sq1"));
  }
  std::printf("AdamW vs torch fused %s (%d failures)\n", failures == 0 ? "OK" : "FAILED", failures);
  return failures == 0 ? 0 : 1;
}
