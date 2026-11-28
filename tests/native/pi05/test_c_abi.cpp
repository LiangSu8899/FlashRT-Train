// C ABI gate: one step through the shared library equals the same step through the engine's C++ interface bit for bit
// (loss, gradient buffer, parameters after the update), on synthetic inputs.
// Usage: test_c_abi model.safetensors [batch=1]
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "api/flashrt_train.h"
#include "core/arena.h"
#include "core/blas.h"
#include "core/cuda_buffer.h"
#include "core/optimizer.h"
#include "core/tensor.h"
#include "core/weights.h"
#include "kernels/kernels.h"
#include "models/pi05/config.h"
#include "models/pi05/objectives.h"
#include "models/pi05/step.h"
#include "host_form.h"

using namespace flashrt_train;
using namespace flashrt_train::pi05;

namespace {

struct Synthetic {
  int64_t batch, T, S, A;
  std::vector<DeviceBuffer> keep;
  std::vector<uint16_t> images[3];
  std::vector<int64_t> tokens;
  std::vector<uint8_t> masks;
  std::vector<uint16_t> actions;
  std::vector<float> noise, time;
  StepInputs engine;
  frt_step_inputs abi{};
};

Synthetic make_inputs(int64_t batch, int64_t T, int64_t S, int64_t A) {
  Synthetic s;
  s.batch = batch;
  s.T = T;
  s.S = S;
  s.A = A;
  std::mt19937 rng(1234);
  s.engine.batch = batch;
  s.abi.batch = batch;
  for (int cam = 0; cam < 3; ++cam) {
    std::uniform_int_distribution<int> pixel(0, 255);
    s.images[cam].resize(batch * 3 * arch::kImage * arch::kImage);
    for (auto& v : s.images[cam]) v = f32_to_bf16(static_cast<float>(pixel(rng)) / 255.0f * 2.0f - 1.0f);
    s.keep.emplace_back(s.images[cam].size() * 2);
    copy_host_to_device(s.keep.back().data(), s.images[cam].data(), s.images[cam].size() * 2);
    s.engine.images[cam] = {s.keep.back().data(), {batch, 3, arch::kImage, arch::kImage}, DType::BF16};
    s.abi.images[cam] = s.keep.back().data();
  }
  std::uniform_int_distribution<int64_t> token(1, 257151);
  s.tokens.resize(batch * T);
  s.masks.assign(batch * T, 0);
  for (int64_t b = 0; b < batch; ++b) {
    const int64_t valid = std::max<int64_t>(16, 240 - 17 * b);
    for (int64_t t = 0; t < T; ++t) {
      s.masks[b * T + t] = t < valid;
      s.tokens[b * T + t] = t < valid ? token(rng) : 0;
    }
  }
  s.keep.emplace_back(s.tokens.size() * sizeof(int64_t));
  copy_host_to_device(s.keep.back().data(), s.tokens.data(), s.tokens.size() * sizeof(int64_t));
  s.engine.lang_tokens = {s.keep.back().data(), {batch, T}, DType::I64};
  s.engine.lang_masks = s.masks;
  s.abi.lang_tokens = static_cast<const int64_t*>(s.keep.back().data());
  s.abi.lang_masks = s.masks.data();
  std::normal_distribution<float> normal(0.0f, 1.0f);
  s.actions.resize(batch * S * A);
  s.noise.resize(batch * S * A);
  for (auto& v : s.actions) v = f32_to_bf16(normal(rng));
  for (auto& v : s.noise) v = normal(rng);
  s.keep.emplace_back(s.actions.size() * 2);
  copy_host_to_device(s.keep.back().data(), s.actions.data(), s.actions.size() * 2);
  s.engine.actions = {s.keep.back().data(), {batch, S, A}, DType::BF16};
  s.abi.actions = s.keep.back().data();
  s.abi.actions_dtype = FRT_BF16;
  s.keep.emplace_back(s.noise.size() * sizeof(float));
  copy_host_to_device(s.keep.back().data(), s.noise.data(), s.noise.size() * sizeof(float));
  s.engine.noise = {s.keep.back().data(), {batch, S, A}, DType::F32};
  s.abi.noise = static_cast<const float*>(s.keep.back().data());
  std::gamma_distribution<float> g_a(1.5f, 1.0f), g_b(1.0f, 1.0f);
  s.time.resize(batch);
  for (auto& t : s.time) {
    const float x = g_a(rng), y = g_b(rng);
    t = x / (x + y) * 0.999f + 0.001f;
  }
  s.engine.time = s.time;
  s.abi.time = s.time.data();
  return s;
}

uint64_t fnv(const std::vector<uint8_t>& bytes) {
  uint64_t h = 1469598103934665603ull;
  for (uint8_t b : bytes) h = (h ^ b) * 1099511628211ull;
  return h;
}

uint64_t device_hash(const void* ptr, size_t nbytes) {
  std::vector<uint8_t> host(nbytes);
  copy_device_to_host(host.data(), ptr, nbytes);
  return fnv(host);
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: %s model.safetensors [batch]\n", argv[0]);
    return 2;
  }
  const int64_t batch = argc > 2 ? std::atoll(argv[2]) : 1;
  const HostForm form = HostForm::from_env();
  const Config model_config = form.config;
  const double lr = 1e-5;
  int failures = 0;
  const auto expect = [&](bool ok, const char* what) {
    std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what);
    if (!ok) ++failures;
  };

  // ---- the engine's own interface
  uint64_t engine_grads = 0, engine_params = 0;
  double engine_loss = 0.0;
  float engine_norm = 0.0f;
  {
    const auto objective_ptr = form.make_objective();
    const Objective& objective = *objective_ptr;
    auto weights = form.load_weights(argv[1], objective);
    const int64_t A = weights.get("model.action_out_proj.weight").shape[0];
    Synthetic in = make_inputs(batch, model_config.text_tokens, model_config.suffix_len, A);
    Blas blas;
    DeviceBuffer grads(weights.grad_total_bytes());
    kernels::zero_bytes(grads.data(), static_cast<int64_t>(grads.nbytes()));
    AdamWConfig adamw = form.adamw_config();
    FlatAdamW optimizer(weights, adamw);
    Arena arena(cuda_free_bytes() - (static_cast<size_t>(1) << 30));
    Step trainer(weights, blas, arena, model_config, objective);
    const size_t mark = arena.mark();
    StepState state;
    engine_loss = trainer.forward(in.engine, state).loss_mean;
    trainer.backward(in.engine, state, grads);
    arena.release(mark);
    engine_grads = device_hash(grads.data(), grads.nbytes());
    engine_norm = optimizer.clip(grads).total_norm;
    optimizer.step(grads, lr);
    cuda_synchronize();
    engine_params = device_hash(weights.device_ptr(weights.params().front()), weights.total_bytes());
  }

  // ---- the same step through the C ABI
  frt_trainer_config config;
  frt_trainer_config_default(&config);
  config.model_path = argv[1];
  const std::string profile = pi05::profile_name(model_config.profile);
  const std::string adamw_name = form.adamw == AdamWImpl::kFusedBf16 ? "fused_bf16" : form.adamw == AdamWImpl::kFusedFp32Master ? "fused_fp32_master" : "foreach";
  config.profile = profile.c_str();
  config.objective = form.objective.c_str();
  config.adamw = adamw_name.c_str();
  config.text_tokens = model_config.text_tokens;
  config.suffix_len = model_config.suffix_len;
  config.max_grad_norm = form.max_grad_norm;
  std::string frozen_list;
  for (const std::string& f : form.frozen) frozen_list += (frozen_list.empty() ? "" : ",") + f;
  if (!frozen_list.empty()) config.frozen = frozen_list.c_str();
  if (!form.adapter.empty()) config.adapter = form.adapter.c_str();
  frt_trainer* trainer = nullptr;
  if (frt_trainer_create(&config, &trainer) != 0) {
    std::printf("[FAIL] frt_trainer_create: %s\n", frt_last_error());
    return 1;
  }
  std::printf("ABI %d, %lld parameters, prefix %lld\n", frt_abi_version(), static_cast<long long>(frt_trainer_param_count(trainer)),
              static_cast<long long>(frt_trainer_prefix_len(trainer)));
  int64_t A = 0;
  {
    const int64_t idx = frt_trainer_param_index(trainer, "model.action_out_proj.weight");
    frt_param_info info;
    expect(idx >= 0 && frt_trainer_param_info(trainer, idx, &info) == 0, "action_out_proj found through the ABI");
    A = info.shape[0];
  }
  Synthetic in = make_inputs(batch, model_config.text_tokens, model_config.suffix_len, A);
  frt_step_result result;
  if (frt_trainer_forward_backward(trainer, &in.abi, &result) != 0) {
    std::printf("[FAIL] frt_trainer_forward_backward: %s\n", frt_last_error());
    return 1;
  }
  std::printf("loss: engine %.9f abi %.9f\n", engine_loss, result.loss_mean);
  expect(std::memcmp(&engine_loss, &result.loss_mean, sizeof(double)) == 0, "loss bitwise equal");
  // the gradient buffer: every in-graph parameter's gradient through the ABI's pointers
  {
    const int64_t n = frt_trainer_param_count(trainer);
    size_t grad_bytes = 0;
    frt_param_info first{};
    for (int64_t i = 0; i < n; ++i) {
      frt_param_info info;
      if (frt_trainer_param_info(trainer, i, &info) != 0 || !info.grad) continue;
      if (!first.grad) first = info;
      grad_bytes = std::max(grad_bytes, static_cast<size_t>(static_cast<char*>(info.grad) - static_cast<char*>(first.grad)) +
                                             static_cast<size_t>(info.numel) * (info.dtype == FRT_BF16 ? 2 : 4));
    }
    // the buffer is contiguous from the first gradient: hash the same bytes the engine run hashed
    expect(first.grad != nullptr, "gradient pointers exposed");
    const uint64_t abi_grads = device_hash(first.grad, grad_bytes);
    std::printf("grads: engine %016llx abi %016llx (%zu bytes)\n", static_cast<unsigned long long>(engine_grads),
                static_cast<unsigned long long>(abi_grads), grad_bytes);
    expect(abi_grads == engine_grads, "gradient buffer bitwise equal");
  }
  if (frt_trainer_optimizer_step(trainer, lr, &result) != 0) {
    std::printf("[FAIL] frt_trainer_optimizer_step: %s\n", frt_last_error());
    return 1;
  }
  std::printf("clip: engine total norm %.6f abi %.6f, coefficient %.8f, steps %lld\n", engine_norm, result.grad_total_norm, result.clip_coefficient,
              static_cast<long long>(result.optimizer_steps));
  expect(engine_norm == result.grad_total_norm, "total gradient norm bitwise equal");
  {
    frt_param_info first;
    frt_trainer_param_info(trainer, 0, &first);
    size_t total = 0;
    const int64_t n = frt_trainer_param_count(trainer);
    for (int64_t i = 0; i < n; ++i) {
      frt_param_info info;
      frt_trainer_param_info(trainer, i, &info);
      total = std::max(total, static_cast<size_t>(static_cast<char*>(info.data) - static_cast<char*>(first.data)) +
                                  static_cast<size_t>(info.numel) * (info.dtype == FRT_BF16 ? 2 : 4));
    }
    const uint64_t abi_params = device_hash(first.data, total);
    std::printf("params after step: engine %016llx abi %016llx (%zu bytes)\n", static_cast<unsigned long long>(engine_params),
                static_cast<unsigned long long>(abi_params), total);
    expect(abi_params == engine_params, "parameters after the update bitwise equal");
  }
  // read / write round trip of one parameter
  {
    const int64_t idx = frt_trainer_param_index(trainer, "model.action_out_proj.bias");
    frt_param_info info;
    frt_trainer_param_info(trainer, idx, &info);
    const size_t nbytes = static_cast<size_t>(info.numel) * (info.dtype == FRT_BF16 ? 2 : 4);
    DeviceBuffer copy(nbytes);
    expect(frt_trainer_read_param(trainer, idx, copy.data(), nbytes) == 0, "read_param");
    const uint64_t before = device_hash(info.data, nbytes);
    kernels::zero_bytes(info.data, static_cast<int64_t>(nbytes));
    expect(frt_trainer_write_param(trainer, idx, copy.data(), nbytes) == 0, "write_param");
    expect(device_hash(info.data, nbytes) == before, "read/write round trip restores the parameter");
  }
  // a parameter's bytes in ranges through host memory
  {
    const int64_t idx = frt_trainer_param_index(trainer, "model.action_out_proj.bias");
    frt_param_info info;
    frt_trainer_param_info(trainer, idx, &info);
    const size_t nbytes = static_cast<size_t>(info.numel) * (info.dtype == FRT_BF16 ? 2 : 4), cut = nbytes / 3 / 4 * 4;
    std::vector<unsigned char> host(nbytes);
    expect(frt_trainer_read_param_bytes(trainer, idx, 0, host.data(), cut) == 0 &&
               frt_trainer_read_param_bytes(trainer, idx, cut, host.data() + cut, nbytes - cut) == 0,
           "read_param_bytes to host memory, in two ranges");
    const uint64_t before = device_hash(info.data, nbytes);
    kernels::zero_bytes(info.data, static_cast<int64_t>(nbytes));
    expect(frt_trainer_write_param_bytes(trainer, idx, 0, host.data(), cut) == 0 &&
               frt_trainer_write_param_bytes(trainer, idx, cut, host.data() + cut, nbytes - cut) == 0,
           "write_param_bytes from host memory, in two ranges");
    expect(device_hash(info.data, nbytes) == before, "the ranges restore the parameter");
    expect(frt_trainer_read_param_bytes(trainer, idx, 4, host.data(), nbytes) != 0, "a range past the parameter is refused");
  }
  // the optimizer's state of a parameter: held whole on one device, read and written in ranges through host memory
  {
    const int64_t idx = frt_trainer_param_index(trainer, "model.action_out_proj.weight");
    const size_t nbytes = frt_trainer_state_bytes(trainer, idx, FRT_STATE_EXP_AVG), cut = nbytes / 3 / 4 * 4;
    uint64_t lo = 1, hi = 0;
    expect(nbytes > 0 && frt_trainer_state_range(trainer, idx, &lo, &hi) == 0 && lo == 0 && hi == nbytes, "one device holds a parameter's whole state");
    const int64_t steps = frt_trainer_optimizer_steps(trainer);
    expect(steps > 0, "the optimizer has stepped");
    const int moments[2] = {FRT_STATE_EXP_AVG, FRT_STATE_EXP_AVG_SQ};
    std::vector<unsigned char> whole[2], parts(nbytes), back(nbytes, 1);
    for (int m = 0; m < 2; ++m) {
      whole[m].resize(nbytes);
      expect(frt_trainer_read_state(trainer, idx, moments[m], 0, whole[m].data(), nbytes) == 0, "read_state to host memory");
      expect(frt_trainer_read_state(trainer, idx, moments[m], 0, parts.data(), cut) == 0 &&
                 frt_trainer_read_state(trainer, idx, moments[m], cut, parts.data() + cut, nbytes - cut) == 0 && parts == whole[m],
             "a state read in two ranges is the state");
      expect(std::any_of(whole[m].begin(), whole[m].end(), [](unsigned char b) { return b != 0; }), "a moment is not zero after a step");
      expect(frt_trainer_read_state(trainer, idx, moments[m], 4, back.data(), nbytes) != 0, "a range past the state is refused");
    }
    expect(frt_trainer_reset_optimizer_state(trainer) == 0 && frt_trainer_optimizer_steps(trainer) == 0, "a reset optimizer has taken no step");
    for (int m = 0; m < 2; ++m) {
      expect(frt_trainer_read_state(trainer, idx, moments[m], 0, back.data(), nbytes) == 0 &&
                 std::all_of(back.begin(), back.end(), [](unsigned char b) { return b == 0; }),
             "a reset optimizer's moments are zero");
      expect(frt_trainer_write_state(trainer, idx, moments[m], cut, whole[m].data() + cut, nbytes - cut) == 0 &&
                 frt_trainer_write_state(trainer, idx, moments[m], 0, whole[m].data(), cut) == 0 &&
                 frt_trainer_read_state(trainer, idx, moments[m], 0, back.data(), nbytes) == 0 && back == whole[m],
             "a state written in two ranges reads back");
    }
    expect(frt_trainer_set_optimizer_steps(trainer, steps) == 0 && frt_trainer_optimizer_steps(trainer) == steps, "the step count is restored");
    expect(frt_trainer_set_optimizer_steps(trainer, -1) != 0, "a negative step count is refused");
    if (frt_trainer_state_bytes(trainer, idx, FRT_STATE_MASTER) == 0) {
      unsigned char byte = 0;
      expect(frt_trainer_read_state(trainer, idx, FRT_STATE_MASTER, 0, &byte, 1) != 0, "no master state without fp32 master weights");
    }
  }
  frt_trainer_destroy(trainer);
  std::printf(failures ? "C ABI FAILED (%d failures)\n" : "C ABI OK (%d failures)\n", failures);
  return failures ? 1 : 0;
}
