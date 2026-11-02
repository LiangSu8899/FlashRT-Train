// M0: load the checkpoint into one device buffer, verify byte round-trips and aliasing,
// and check the bf16 cuBLASLt linear against a float64 host reference.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "core/blas.h"
#include "core/cuda_buffer.h"
#include "core/safetensors.h"
#include "core/weights.h"
#include "models/pi05/config.h"

using namespace flashrt_train;
using namespace flashrt_train::pi05;

namespace {

int failures = 0;

void expect(bool ok, const char* what) {
  std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what);
  if (!ok) ++failures;
}

// Device bytes equal the file's when the parameter keeps its stored dtype; a converted parameter equals the round-to-
// nearest-even bf16 of the stored f32 (or the exact f32 of the stored bf16).
bool roundtrip_equal(const ModelWeights& weights, const SafetensorsFile& file, const std::string& name) {
  const auto& param = weights.get(name);
  std::vector<uint8_t> host(param.nbytes);
  copy_device_to_host(host.data(), weights.device_ptr(param), param.nbytes);
  const auto* entry = file.find(param.name);
  if (!entry) return false;
  if (param.dtype == param.stored_dtype) return std::memcmp(host.data(), file.data(*entry), param.nbytes) == 0;
  const int64_t n = numel(param.shape);
  if (param.dtype == DType::BF16) {
    const auto* stored = reinterpret_cast<const float*>(file.data(*entry));
    const auto* got = reinterpret_cast<const uint16_t*>(host.data());
    for (int64_t i = 0; i < n; ++i)
      if (got[i] != f32_to_bf16(stored[i])) return false;
    return true;
  }
  const auto* stored = reinterpret_cast<const uint16_t*>(file.data(*entry));
  const auto* got = reinterpret_cast<const float*>(host.data());
  for (int64_t i = 0; i < n; ++i)
    if (got[i] != bf16_to_f32(stored[i])) return false;
  return true;
}

// bf16 code distance (same sign) or a sentinel across signs.
int code_dist(uint16_t a, uint16_t b) {
  if (a == b) return 0;
  return (a >> 15) == (b >> 15) ? std::abs(int(a & 0x7fff) - int(b & 0x7fff)) : 1 << 15;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: %s model.safetensors\n", argv[0]);
    return 2;
  }
  const std::string path = argv[1];
  const size_t free_before = cuda_free_bytes();
  const auto t0 = std::chrono::steady_clock::now();
  const Config config;
  auto weights = ModelWeights::load(path, out_of_graph, param_dtype_fn(config.profile), 64, shadow_fn(config.profile));
  const double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

  size_t in_graph = 0;
  for (const auto& p : weights.params()) in_graph += p.in_graph ? 1 : 0;
  std::printf("loaded %zu tensors (%zu in graph), %.2f GiB device, %.1f s, device used %.2f GiB\n",
              weights.params().size(), in_graph, weights.total_bytes() / 1073741824.0, load_s,
              (free_before - cuda_free_bytes()) / 1073741824.0);
  expect(weights.params().size() == 812, "812 stored tensors");
  expect(in_graph == 805, "805 tensors in the training graph (matches PyTorch params_with_grad)");

  const std::string embed = "model.paligemma_with_expert.paligemma.model.language_model.embed_tokens.weight";
  expect(weights.contains(embed), "embed_tokens alias resolves");
  const auto& embed_param = weights.get(embed);
  expect(embed_param.name.ends_with("paligemma_with_expert.paligemma.lm_head.weight") && embed_param.shape == std::vector<int64_t>{257152, 2048},
         "embed_tokens is tied to paligemma.lm_head [257152, 2048]");

  size_t f32_params = 0, converted = 0;
  for (const auto& p : weights.params()) {
    f32_params += p.dtype == DType::F32 ? 1 : 0;
    converted += p.dtype != p.stored_dtype ? 1 : 0;
  }
  std::printf("profile %s: %zu f32 parameters, %zu converted at load\n", config.profile == Profile::kOpenpiBf16 ? "openpi-bf16" : "all-bf16",
              f32_params, converted);
  if (config.profile == Profile::kOpenpiBf16) expect(f32_params == 122, "122 f32 parameters under the openpi profile (the host's count)");

  SafetensorsFile file(path);
  for (const char* name : {"model.action_out_proj.weight",
                           "model.paligemma_with_expert.paligemma.model.vision_tower.vision_model.encoder.layers.26.mlp.fc1.bias",
                           "model.paligemma_with_expert.gemma_expert.model.layers.17.post_attention_layernorm.dense.weight",
                           "model.paligemma_with_expert.gemma_expert.model.layers.0.self_attn.q_proj.weight"}) {
    expect(roundtrip_equal(weights, file, name), (std::string("load round-trip (bytes, or RNE conversion) ") + name).c_str());
  }

  // Linear vs float64 host reference, in each weight dtype: the f32 action_in_proj (W [1024, 32], b [1024]) under the
  // openpi profile and a bf16 expert projection (W [2048, 1024], no bias). The output rounded from the exact result is
  // the reference; cuBLAS accumulates in fp32 and may land on the neighbouring code at a rounding boundary.
  std::mt19937 rng(7);
  std::normal_distribution<float> normal(0.0f, 1.0f);
  Blas blas;
  {
    const auto& w = weights.get("model.action_in_proj.weight");
    const auto& b = weights.get("model.action_in_proj.bias");
    const int64_t n = 37, in = w.shape[1], out = w.shape[0];
    const size_t eb = dtype_size(w.dtype);
    std::vector<float> x(n * in);
    for (auto& v : x) v = w.dtype == DType::BF16 ? bf16_to_f32(f32_to_bf16(normal(rng))) : normal(rng);
    std::vector<uint8_t> x_dev_host(n * in * eb), w_host(w.nbytes), b_host(b.nbytes), y_host(n * out * eb);
    for (int64_t i = 0; i < n * in; ++i) {
      if (w.dtype == DType::BF16) reinterpret_cast<uint16_t*>(x_dev_host.data())[i] = f32_to_bf16(x[i]);
      else reinterpret_cast<float*>(x_dev_host.data())[i] = x[i];
    }
    DeviceBuffer x_dev(x_dev_host.size()), y_dev(y_host.size());
    copy_host_to_device(x_dev.data(), x_dev_host.data(), x_dev_host.size());
    blas.linear(w.dtype, x_dev.data(), weights.device_ptr(w), weights.device_ptr(b), y_dev.data(), n, in, out);
    copy_device_to_host(y_host.data(), y_dev.data(), y_host.size());
    copy_device_to_host(w_host.data(), weights.device_ptr(w), w.nbytes);
    copy_device_to_host(b_host.data(), weights.device_ptr(b), b.nbytes);
    const auto value = [&](const std::vector<uint8_t>& buf, int64_t i) {
      return w.dtype == DType::BF16 ? double(bf16_to_f32(reinterpret_cast<const uint16_t*>(buf.data())[i])) : double(reinterpret_cast<const float*>(buf.data())[i]);
    };
    // |got - exact| against the fp32 accumulation bound of the row, K * 2^-24 * (|b| + sum |x w|): a TF32 product
    // (2^-11 relative per term) would exceed it by orders of magnitude; the bf16 output adds its half ulp.
    double worst_ratio = 0.0, worst_abs = 0.0;
    for (int64_t r = 0; r < n; ++r) {
      for (int64_t o = 0; o < out; ++o) {
        double ref = value(b_host, o), terms = std::fabs(ref);
        for (int64_t i = 0; i < in; ++i) {
          const double t = double(x[r * in + i]) * value(w_host, o * in + i);
          ref += t;
          terms += std::fabs(t);
        }
        const double got = value(y_host, r * out + o);
        double bound = static_cast<double>(in + 1) * 0x1p-24 * terms;
        if (w.dtype == DType::BF16) bound += std::fabs(ref) * 0x1p-8;  // bf16 half ulp of the exact result
        worst_ratio = std::max(worst_ratio, std::fabs(got - ref) / std::max(bound, 1e-30));
        worst_abs = std::max(worst_abs, std::fabs(got - ref));
      }
    }
    std::printf("action_in_proj %s linear vs f64: max |err| %.3e, max err / (fp32 accumulation bound%s) %.3f\n", dtype_name(w.dtype), worst_abs,
                w.dtype == DType::BF16 ? " + bf16 half ulp" : "", worst_ratio);
    expect(worst_ratio <= 1.0, w.dtype == DType::BF16 ? "bf16 linear within the fp32 accumulation bound + bf16 rounding"
                                                       : "f32 linear within the fp32 accumulation bound (true fp32, no TF32)");
  }
  {
    const auto& w = weights.get("model.paligemma_with_expert.gemma_expert.model.layers.0.self_attn.q_proj.weight");
    expect(w.dtype == DType::BF16, "expert q_proj is bf16 in every profile");
    const int64_t n = 37, in = w.shape[1], out = w.shape[0];
    std::vector<uint16_t> x_bf16(n * in);
    for (auto& v : x_bf16) v = f32_to_bf16(normal(rng));
    DeviceBuffer x_dev(x_bf16.size() * 2), y_dev(n * out * 2);
    copy_host_to_device(x_dev.data(), x_bf16.data(), x_bf16.size() * 2);
    blas.linear_bf16(x_dev.data(), weights.device_ptr(w), nullptr, y_dev.data(), n, in, out);
    std::vector<uint16_t> y_bf16(n * out), w_host(out * in);
    copy_device_to_host(y_bf16.data(), y_dev.data(), y_bf16.size() * 2);
    copy_device_to_host(w_host.data(), weights.device_ptr(w), w.nbytes);
    // K = 1024: where terms cancel, fp32 accumulation error spans several bf16 codes of a small result, so the bound is
    // the accumulation bound plus the bf16 half ulp (as above), not a code distance.
    double worst_ratio = 0.0;
    size_t differing = 0;
    for (int64_t r = 0; r < n; ++r) {
      for (int64_t o = 0; o < out; ++o) {
        double ref = 0.0, terms = 0.0;
        for (int64_t i = 0; i < in; ++i) {
          const double t = double(bf16_to_f32(x_bf16[r * in + i])) * double(bf16_to_f32(w_host[o * in + i]));
          ref += t;
          terms += std::fabs(t);
        }
        const double got = bf16_to_f32(y_bf16[r * out + o]);
        const double bound = static_cast<double>(in) * 0x1p-24 * terms + std::fabs(ref) * 0x1p-8;
        worst_ratio = std::max(worst_ratio, std::fabs(got - ref) / std::max(bound, 1e-30));
        differing += y_bf16[r * out + o] != f32_to_bf16(static_cast<float>(ref)) ? 1 : 0;
      }
    }
    std::printf("expert q_proj bf16 linear vs f64: max err / (fp32 accumulation bound + bf16 half ulp) %.3f, %zu of %lld codes differ\n",
                worst_ratio, differing, static_cast<long long>(n * out));
    expect(worst_ratio <= 1.0, "bf16 linear within the fp32 accumulation bound + bf16 rounding");
  }

  std::printf("M0 %s (%d failures)\n", failures == 0 ? "OK" : "FAILED", failures);
  return failures == 0 ? 0 : 1;
}
