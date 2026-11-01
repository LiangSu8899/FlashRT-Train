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

bool roundtrip_equal(const ModelWeights& weights, const SafetensorsFile& file, const std::string& name) {
  const auto& param = weights.get(name);
  std::vector<uint8_t> host(param.nbytes);
  copy_device_to_host(host.data(), weights.device_ptr(param), param.nbytes);
  const auto* entry = file.find(param.name);
  return entry && std::memcmp(host.data(), file.data(*entry), param.nbytes) == 0;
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
  auto weights = ModelWeights::load(path, out_of_graph);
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
  expect(embed_param.name == "model.paligemma_with_expert.paligemma.lm_head.weight" &&
             embed_param.shape == std::vector<int64_t>{257152, 2048},
         "embed_tokens is tied to paligemma.lm_head [257152, 2048]");

  SafetensorsFile file(path);
  for (const char* name : {"model.action_out_proj.weight",
                           "model.paligemma_with_expert.paligemma.model.vision_tower.vision_model.encoder.layers.26.mlp.fc1.bias",
                           "model.paligemma_with_expert.gemma_expert.model.layers.17.post_attention_layernorm.dense.weight"}) {
    expect(roundtrip_equal(weights, file, name), (std::string("byte round-trip ") + name).c_str());
  }

  // bf16 linear vs float64 host reference on action_in_proj (W [1024, 48], b [1024]).
  const auto& w = weights.get("model.action_in_proj.weight");
  const auto& b = weights.get("model.action_in_proj.bias");
  const int64_t n = 37, in = w.shape[1], out = w.shape[0];
  std::mt19937 rng(7);
  std::normal_distribution<float> normal(0.0f, 1.0f);
  std::vector<uint16_t> x_bf16(n * in);
  for (auto& v : x_bf16) v = f32_to_bf16(normal(rng));
  DeviceBuffer x_dev(x_bf16.size() * 2), y_dev(n * out * 2);
  copy_host_to_device(x_dev.data(), x_bf16.data(), x_bf16.size() * 2);
  Blas blas;
  blas.linear_bf16(x_dev.data(), weights.device_ptr(w), weights.device_ptr(b), y_dev.data(), n, in, out);
  std::vector<uint16_t> y_bf16(n * out), w_host(out * in), b_host(out);
  copy_device_to_host(y_bf16.data(), y_dev.data(), y_bf16.size() * 2);
  copy_device_to_host(w_host.data(), weights.device_ptr(w), w.nbytes);
  copy_device_to_host(b_host.data(), weights.device_ptr(b), b.nbytes);

  // The output is bf16, so the exact result rounded to bf16 is the reference; cuBLAS accumulates in fp32 and may
  // land on the neighbouring code at a rounding boundary.
  int worst_code = 0;
  size_t differing = 0;
  for (int64_t r = 0; r < n; ++r) {
    for (int64_t o = 0; o < out; ++o) {
      double ref = bf16_to_f32(b_host[o]);
      for (int64_t i = 0; i < in; ++i) ref += double(bf16_to_f32(x_bf16[r * in + i])) * double(bf16_to_f32(w_host[o * in + i]));
      const uint16_t ref_code = f32_to_bf16(static_cast<float>(ref));
      const uint16_t got_code = y_bf16[r * out + o];
      const int dist = (ref_code >> 15) == (got_code >> 15) ? std::abs(int(ref_code & 0x7fff) - int(got_code & 0x7fff))
                                                             : (ref_code == got_code ? 0 : 1 << 15);
      worst_code = std::max(worst_code, dist);
      differing += dist > 0 ? 1 : 0;
    }
  }
  std::printf("linear_bf16 vs rounded f64: max_code_dist=%d differing=%zu of %lld\n", worst_code, differing,
              static_cast<long long>(n * out));
  expect(worst_code <= 1, "bf16 linear matches the bf16-rounded float64 reference within one code");

  std::printf("M0 %s (%d failures)\n", failures == 0 ? "OK" : "FAILED", failures);
  return failures == 0 ? 0 : 1;
}
