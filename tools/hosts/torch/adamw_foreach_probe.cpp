// Host-only probe: which rounding sequence reproduces torch.optim.AdamW's default (foreach) implementation on the dump
// of tools/hosts/torch/dump_adamw_reference.py? For each candidate form of each list op, counts code mismatches against torch's
// outputs, per case (bf16 and f32 parameters). Build with contraction off so every form is exactly what it says:
//   g++ -O2 -std=c++20 -ffp-contract=off -I native tools/hosts/torch/adamw_foreach_probe.cpp native/core/safetensors.cpp native/core/tensor.cpp -o adamw_foreach_probe
// Usage: adamw_foreach_probe dump_dir
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "core/safetensors.h"
#include "core/tensor.h"

using namespace flashrt_train;

namespace {

double json_number(const std::string& text, const std::string& section, const std::string& key) {
  size_t pos = text.find("\"" + section + "\"");
  if (pos == std::string::npos) throw std::runtime_error("meta section missing: " + section);
  pos = text.find("\"" + key + "\"", pos);
  if (pos == std::string::npos) throw std::runtime_error("meta key missing: " + key);
  return std::stod(text.substr(text.find(':', pos) + 1, 64));
}

struct Values {
  DType dtype;
  std::vector<float> v;  // element values (bf16 upcast or f32)
  std::vector<uint32_t> codes;
};

Values load(const SafetensorsFile& file, const std::string& name) {
  const auto* e = file.find(name);
  if (!e) throw std::runtime_error("missing " + name);
  Values out;
  out.dtype = e->dtype;
  const size_t n = numel(e->shape);
  out.v.resize(n);
  out.codes.resize(n);
  for (size_t i = 0; i < n; ++i) {
    if (e->dtype == DType::BF16) {
      uint16_t c;
      std::memcpy(&c, file.data(*e) + i * 2, 2);
      out.codes[i] = c;
      out.v[i] = bf16_to_f32(c);
    } else {
      float f;
      std::memcpy(&f, file.data(*e) + i * 4, 4);
      std::memcpy(&out.codes[i], &f, 4);
      out.v[i] = f;
    }
  }
  return out;
}

float round_to(DType dtype, float x) { return dtype == DType::BF16 ? bf16_to_f32(f32_to_bf16(x)) : x; }

uint32_t code_of(DType dtype, float x) {
  if (dtype == DType::BF16) return f32_to_bf16(x);
  uint32_t c;
  std::memcpy(&c, &x, 4);
  return c;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: %s dump_dir\n", argv[0]);
    return 2;
  }
  const std::string dir = argv[1];
  std::ifstream meta_file(dir + "/adamw_torch.json");
  std::stringstream ss;
  ss << meta_file.rdbuf();
  const std::string meta = ss.str();
  SafetensorsFile file(dir + "/adamw_torch.safetensors");
  const double beta1 = 0.9, beta2 = 0.95, eps = 1e-8;

  for (const std::string name : {"foreach_bf16", "foreach_f32", "foreach_bf16_decay", "foreach_f32_decay"}) {
    if (meta.find("\"" + name + "\"") == std::string::npos) continue;
    const double lr = json_number(meta, name, "lr"), wd = json_number(meta, name, "weight_decay");
    const double step = json_number(meta, name, "step"), coef = json_number(meta, name, "clip_coefficient");
    const Values p0 = load(file, name + ".param0"), g0 = load(file, name + ".grad0"), m0 = load(file, name + ".exp_avg0"),
                 v0 = load(file, name + ".exp_avg_sq0"), p1 = load(file, name + ".param1"), m1 = load(file, name + ".exp_avg1"),
                 v1 = load(file, name + ".exp_avg_sq1");
    const DType T = p0.dtype;
    const size_t n = p0.v.size();
    const float coef_f = static_cast<float>(coef), coef_t = round_to(T, coef_f);
    const float w = static_cast<float>(1.0 - beta1), b2 = static_cast<float>(beta2), omb2 = static_cast<float>(1.0 - beta2);
    const double bc1 = 1.0 - std::pow(beta1, step), bc2 = 1.0 - std::pow(beta2, step);
    const float ss = static_cast<float>((lr / bc1) * -1.0), bc2s_pow = static_cast<float>(std::pow(bc2, 0.5)),
                bc2s_sqrt = static_cast<float>(std::sqrt(bc2)), eps_f = static_cast<float>(eps);
    const float decay = static_cast<float>(1.0 - lr * wd);
    std::printf("case %s (%s): n=%zu lr %.6e wd %.1e step %.0f coef %.8f (as %s: %.8f) decay factor %.9g\n", name.c_str(), dtype_name(T), n, lr,
                wd, step, coef_f, dtype_name(T), coef_t, decay);

    auto count = [&](const char* what, const std::function<float(size_t)>& f, const Values& ref) {
      size_t mism = 0, first = n;
      for (size_t i = 0; i < n; ++i) {
        if (code_of(T, f(i)) != ref.codes[i]) {
          if (!mism) first = i;
          ++mism;
        }
      }
      std::printf("  %-52s %8zu mismatches", what, mism);
      if (mism) std::printf(" (first %zu: probe %a torch %a)", first, f(first), ref.v[first]);
      std::printf("\n");
    };
    // clipped gradient candidates
    auto g_f32coef = [&](size_t i) { return round_to(T, g0.v[i] * coef_f); };
    auto g_tcoef = [&](size_t i) { return round_to(T, g0.v[i] * coef_t); };
    // first moment: lerp forms
    std::printf(" exp_avg:\n");
    for (int gc = 0; gc < 2; ++gc) {
      auto g = gc ? std::function<float(size_t)>(g_tcoef) : std::function<float(size_t)>(g_f32coef);
      const char* gname = gc ? "coef rounded to T" : "coef f32";
      char buf[128];
      std::snprintf(buf, sizeof buf, "lerp fma(w, g-m, m)            [%s]", gname);
      count(buf, [&](size_t i) { return round_to(T, std::fmaf(w, g(i) - m0.v[i], m0.v[i])); }, m1);
      std::snprintf(buf, sizeof buf, "lerp m + w*(g-m) unfused       [%s]", gname);
      count(buf, [&](size_t i) { return round_to(T, m0.v[i] + w * (g(i) - m0.v[i])); }, m1);
      std::snprintf(buf, sizeof buf, "m*beta1 + g*(1-beta1) unfused  [%s]", gname);
      count(buf, [&](size_t i) { return round_to(T, m0.v[i] * static_cast<float>(beta1) + g(i) * w); }, m1);
      std::snprintf(buf, sizeof buf, "fma(1-beta1, g, beta1*m)       [%s]", gname);
      count(buf, [&](size_t i) { return round_to(T, std::fmaf(w, g(i), static_cast<float>(beta1) * m0.v[i])); }, m1);
    }
    // second moment
    std::printf(" exp_avg_sq:\n");
    for (int gc = 0; gc < 2; ++gc) {
      auto g = gc ? std::function<float(size_t)>(g_tcoef) : std::function<float(size_t)>(g_f32coef);
      const char* gname = gc ? "coef rounded to T" : "coef f32";
      char buf[128];
      std::snprintf(buf, sizeof buf, "T(v*b2); fma(omb2, g*g, v)     [%s]", gname);
      count(buf, [&](size_t i) { const float v = round_to(T, v0.v[i] * b2); return round_to(T, std::fmaf(omb2, g(i) * g(i), v)); }, v1);
      std::snprintf(buf, sizeof buf, "T(v*b2); v + omb2*(g*g) unfused[%s]", gname);
      count(buf, [&](size_t i) { const float v = round_to(T, v0.v[i] * b2); return round_to(T, v + omb2 * (g(i) * g(i))); }, v1);
      std::snprintf(buf, sizeof buf, "T(v*b2); v + (omb2*g)*g        [%s]", gname);
      count(buf, [&](size_t i) { const float v = round_to(T, v0.v[i] * b2); return round_to(T, v + (omb2 * g(i)) * g(i)); }, v1);
    }
    // parameter update from torch's own m1 / v1 (isolates the denominator and update forms)
    std::printf(" param (from torch's exp_avg1 / exp_avg_sq1):\n");
    auto p_decayed = [&](size_t i) { return wd != 0.0 ? round_to(T, p0.v[i] * decay) : p0.v[i]; };
    for (int bc = 0; bc < 2; ++bc) {
      const float bc2s = bc ? bc2s_sqrt : bc2s_pow;
      const char* bname = bc ? "bc2 sqrt" : "bc2 pow(,0.5)";
      auto denom = [&](size_t i) {
        float d = round_to(T, std::sqrt(v1.v[i]));
        d = round_to(T, d / bc2s);
        return round_to(T, d + eps_f);
      };
      char buf[128];
      std::snprintf(buf, sizeof buf, "fma(ss, m/d, p)                [%s]", bname);
      count(buf, [&](size_t i) { return round_to(T, std::fmaf(ss, m1.v[i] / denom(i), p_decayed(i))); }, p1);
      std::snprintf(buf, sizeof buf, "p + ss*(m/d) unfused           [%s]", bname);
      count(buf, [&](size_t i) { return round_to(T, p_decayed(i) + ss * (m1.v[i] / denom(i))); }, p1);
      std::snprintf(buf, sizeof buf, "p + (ss*m)/d                   [%s]", bname);
      count(buf, [&](size_t i) { return round_to(T, p_decayed(i) + (ss * m1.v[i]) / denom(i)); }, p1);
      std::snprintf(buf, sizeof buf, "fma(ss*m, 1/d, p)              [%s]", bname);
      count(buf, [&](size_t i) { return round_to(T, std::fmaf(ss * m1.v[i], 1.0f / denom(i), p_decayed(i))); }, p1);
      std::snprintf(buf, sizeof buf, "p - (lr/bc1)*m/d  (step_size positive, sub) [%s]", bname);
      count(buf, [&](size_t i) { return round_to(T, p_decayed(i) - static_cast<float>(lr / bc1) * (m1.v[i] / denom(i))); }, p1);
      // denominator variants: the scalar division as a multiply by the reciprocal (a TensorIterator scalar-divide path)
      auto denom_rcp = [&](size_t i) {
        float d = round_to(T, std::sqrt(v1.v[i]));
        d = round_to(T, d * (1.0f / bc2s));
        return round_to(T, d + eps_f);
      };
      std::snprintf(buf, sizeof buf, "fma(ss, m/d, p), d via *(1/bc2)   [%s]", bname);
      count(buf, [&](size_t i) { return round_to(T, std::fmaf(ss, m1.v[i] / denom_rcp(i), p_decayed(i))); }, p1);
      std::snprintf(buf, sizeof buf, "fma(ss, m*(1/d), p)               [%s]", bname);
      count(buf, [&](size_t i) { return round_to(T, std::fmaf(ss, m1.v[i] * (1.0f / denom(i)), p_decayed(i))); }, p1);
      std::snprintf(buf, sizeof buf, "fma(ss, m/d, p), eps added in double [%s]", bname);
      count(buf, [&](size_t i) {
        float d = round_to(T, std::sqrt(v1.v[i]));
        d = round_to(T, d / bc2s);
        d = round_to(T, static_cast<float>(static_cast<double>(d) + eps));
        return round_to(T, std::fmaf(ss, m1.v[i] / d, p_decayed(i)));
      }, p1);
      const double ss_d = (lr / bc1) * -1.0;
      std::snprintf(buf, sizeof buf, "p + f32(ss_double * q)               [%s]", bname);
      count(buf, [&](size_t i) { return round_to(T, p_decayed(i) + static_cast<float>(ss_d * static_cast<double>(m1.v[i] / denom(i)))); }, p1);
      std::snprintf(buf, sizeof buf, "f32(double(p) + ss_double * q)       [%s]", bname);
      count(buf, [&](size_t i) { return round_to(T, static_cast<float>(static_cast<double>(p_decayed(i)) + ss_d * static_cast<double>(m1.v[i] / denom(i)))); }, p1);
      std::snprintf(buf, sizeof buf, "f32(double(p) + ss_double * (m/d in double)) [%s]", bname);
      count(buf, [&](size_t i) { return round_to(T, static_cast<float>(static_cast<double>(p_decayed(i)) + ss_d * (static_cast<double>(m1.v[i]) / denom(i)))); }, p1);
      std::snprintf(buf, sizeof buf, "fma(ss, m/d, p), d=sqrt(v/bc2) (sqrt after div) [%s]", bname);
      count(buf, [&](size_t i) {
        float d = round_to(T, std::sqrt(round_to(T, v1.v[i] / (bc2s * bc2s))));
        d = round_to(T, d + eps_f);
        return round_to(T, std::fmaf(ss, m1.v[i] / d, p_decayed(i)));
      }, p1);
    }
  }
  return 0;
}
