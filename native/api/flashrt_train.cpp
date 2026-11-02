// C ABI over the pi05 step: a trainer owns the weights, the arena, the gradient buffer and the optimizer; every call is
// a thin translation of pointers and strings into the engine's types, with exceptions turned into error codes.
#include "api/flashrt_train.h"

#include <cuda_runtime.h>

#include <cstring>
#include <exception>
#include <memory>
#include <string>
#include <vector>

#include "core/arena.h"
#include "core/blas.h"
#include "core/cuda_buffer.h"
#include "core/optimizer.h"
#include "core/weights.h"
#include "kernels/kernels.h"
#include "models/pi05/config.h"
#include "models/pi05/objectives.h"
#include "models/pi05/step.h"

using namespace flashrt_train;
using namespace flashrt_train::pi05;

namespace {

thread_local std::string g_last_error;

int fail(const std::string& what, int code = 1) {
  g_last_error = what;
  return code;
}

Profile parse_profile(const std::string& name) {
  if (name == "openpi_bf16") return Profile::kOpenpiBf16;
  if (name == "all_bf16") return Profile::kAllBf16;
  if (name == "f32_autocast") return Profile::kF32MasterAutocast;
  throw std::runtime_error("unknown profile '" + name + "' (openpi_bf16 | all_bf16 | f32_autocast)");
}

AdamWImpl parse_adamw(const std::string& name) {
  if (name == "foreach") return AdamWImpl::kForeach;
  if (name == "fused_bf16") return AdamWImpl::kFusedBf16;
  throw std::runtime_error("unknown adamw implementation '" + name + "' (foreach | fused_bf16)");
}

int to_frt_dtype(DType dtype) {
  switch (dtype) {
    case DType::BF16: return FRT_BF16;
    case DType::F32: return FRT_F32;
    case DType::I64: return FRT_I64;
    default: throw std::runtime_error(std::string("parameter dtype without an ABI code: ") + dtype_name(dtype));
  }
}

}  // namespace

struct frt_trainer {
  Config model_config;
  std::unique_ptr<Objective> objective;
  std::unique_ptr<ModelWeights> weights;
  std::unique_ptr<Blas> blas;
  std::unique_ptr<Arena> arena;
  std::unique_ptr<Step> step;
  std::unique_ptr<DeviceBuffer> grads;
  std::unique_ptr<FlatAdamW> optimizer;
  AdamWConfig adamw_config;
  void* stream = nullptr;
  int device = 0;
  std::string unproduced;
  void make_current() const { check_cuda(cudaSetDevice(device), "cudaSetDevice"); }  // last backward's unproduced gradient names, newline-separated
  std::vector<std::string> names;  // parameter names in index order (frt_param_info::name points into them)

  StepInputs inputs(const frt_step_inputs& in) const {
    if (in.batch <= 0) throw std::runtime_error("batch must be positive");
    const int64_t B = in.batch, T = model_config.text_tokens, S = model_config.suffix_len;
    const int64_t A = weights->get("model.action_out_proj.weight").shape[0];
    StepInputs s;
    s.batch = B;
    for (int cam = 0; cam < arch::kCameras; ++cam) {
      if (!in.images[cam]) throw std::runtime_error("images[" + std::to_string(cam) + "] is null");
      s.images[cam] = {const_cast<void*>(in.images[cam]), {B, 3, arch::kImage, arch::kImage}, DType::BF16};
    }
    if (!in.lang_tokens || !in.lang_masks) throw std::runtime_error("lang_tokens and lang_masks are required");
    s.lang_tokens = {const_cast<int64_t*>(in.lang_tokens), {B, T}, DType::I64};
    s.lang_masks.assign(in.lang_masks, in.lang_masks + B * T);
    if (!in.actions || !in.noise) throw std::runtime_error("actions and noise are required");
    if (in.actions_dtype != FRT_BF16 && in.actions_dtype != FRT_F32) throw std::runtime_error("actions_dtype must be FRT_BF16 or FRT_F32");
    s.actions = {const_cast<void*>(in.actions), {B, S, A}, in.actions_dtype == FRT_BF16 ? DType::BF16 : DType::F32};
    s.noise = {const_cast<float*>(in.noise), {B, S, A}, DType::F32};
    if (in.time) s.time.assign(in.time, in.time + B);
    return s;
  }

  void forward_backward(const frt_step_inputs& in, frt_step_result& result) {
    const StepInputs s = inputs(in);
    const size_t mark = arena->mark();
    try {
      StepState state;
      result.loss_mean = step->forward(s, state).loss_mean;
      step->backward(s, state, *grads);
    } catch (...) {
      arena->release(mark);
      throw;
    }
    arena->release(mark);
    unproduced.clear();
    for (const auto& name : step->unproduced_gradients()) unproduced += (unproduced.empty() ? "" : "\n") + name;
  }

  void optimizer_step(double lr, frt_step_result& result) {
    if (!optimizer) throw std::runtime_error("the trainer was created without the optimizer");
    const auto clip = optimizer->clip(*grads);
    optimizer->step(*grads, lr);
    result.grad_total_norm = clip.total_norm;
    result.clip_coefficient = clip.coefficient;
    result.optimizer_steps = optimizer->steps();
  }

  void finish() const {
    if (!stream) cuda_synchronize();
  }
};

extern "C" {

int frt_abi_version(void) { return FRT_TRAIN_ABI_VERSION; }

const char* frt_last_error(void) { return g_last_error.c_str(); }

void frt_trainer_config_default(frt_trainer_config* c) {
  if (!c) return;
  std::memset(c, 0, sizeof(*c));
  c->profile = "openpi_bf16";
  c->objective = "flow_matching";
  c->adamw = "foreach";
  const Config model;
  c->text_tokens = model.text_tokens;
  c->suffix_len = model.suffix_len;
  const AdamWConfig adamw;
  c->beta1 = adamw.beta1;
  c->beta2 = adamw.beta2;
  c->eps = adamw.eps;
  c->weight_decay = adamw.weight_decay;
  c->max_grad_norm = adamw.max_grad_norm;
  c->activation_budget = static_cast<size_t>(-1);
  c->optimizer = 1;
  c->device = -1;
}

int frt_trainer_create(const frt_trainer_config* config, frt_trainer** out) {
  if (!config || !out) return fail("config and out are required");
  *out = nullptr;
  try {
    if (!config->model_path) throw std::runtime_error("model_path is required");
    auto t = std::make_unique<frt_trainer>();
    if (config->device >= 0) {
      t->device = config->device;
    } else {
      check_cuda(cudaGetDevice(&t->device), "cudaGetDevice");
    }
    t->make_current();
    t->model_config.text_tokens = config->text_tokens;
    t->model_config.suffix_len = config->suffix_len;
    t->model_config.profile = parse_profile(config->profile ? config->profile : "openpi_bf16");
    t->objective = make_objective(config->objective ? config->objective : "flow_matching");
    const Objective& objective = *t->objective;
    t->weights = std::make_unique<ModelWeights>(ModelWeights::load(
        config->model_path, [&objective](const std::string& name) { return out_of_graph(name) || objective.out_of_graph(name); },
        param_dtype_fn(t->model_config.profile), 64, shadow_fn(t->model_config.profile)));
    for (const auto& p : t->weights->params()) t->names.push_back(p.name);
    t->blas = std::make_unique<Blas>();
    t->grads = std::make_unique<DeviceBuffer>(t->weights->grad_total_bytes());
    kernels::zero_bytes(t->grads->data(), static_cast<int64_t>(t->grads->nbytes()));  // once: every gradient is written by its producer
    t->adamw_config.beta1 = config->beta1;
    t->adamw_config.beta2 = config->beta2;
    t->adamw_config.eps = config->eps;
    t->adamw_config.weight_decay = config->weight_decay;
    t->adamw_config.max_grad_norm = config->max_grad_norm;
    t->adamw_config.impl = parse_adamw(config->adamw ? config->adamw : "foreach");
    if (config->optimizer) t->optimizer = std::make_unique<FlatAdamW>(*t->weights, t->adamw_config);
    size_t arena_bytes = config->arena_bytes;
    if (arena_bytes == 0) {
      const size_t margin = config->arena_margin_bytes ? config->arena_margin_bytes : (static_cast<size_t>(1) << 30);
      const size_t free_bytes = cuda_free_bytes();
      if (free_bytes <= margin) throw std::runtime_error("not enough free device memory for the activation arena");
      arena_bytes = free_bytes - margin;
    }
    t->arena = std::make_unique<Arena>(arena_bytes);
    t->step = std::make_unique<Step>(*t->weights, *t->blas, *t->arena, t->model_config, objective);
    t->step->set_activation_budget(config->activation_budget);
    t->step->set_dynamic_text(config->dynamic_text != 0, config->text_bucket);
    cuda_synchronize();
    *out = t.release();
    return 0;
  } catch (const std::exception& e) {
    return fail(e.what());
  }
}

void frt_trainer_destroy(frt_trainer* trainer) {
  if (!trainer) return;
  try {
    trainer->make_current();
    cuda_synchronize();
  } catch (...) {
  }
  delete trainer;
}

int frt_trainer_set_stream(frt_trainer* trainer, void* cuda_stream) {
  if (!trainer) return fail("trainer is null");
  try {
    trainer->make_current();
    set_compute_stream(cuda_stream);
    trainer->stream = cuda_stream;
    return 0;
  } catch (const std::exception& e) {
    return fail(e.what());
  }
}

int frt_trainer_step(frt_trainer* trainer, const frt_step_inputs* inputs, double lr, frt_step_result* result) {
  if (!trainer || !inputs || !result) return fail("trainer, inputs and result are required");
  try {
    trainer->make_current();
    std::memset(result, 0, sizeof(*result));
    trainer->forward_backward(*inputs, *result);
    if (trainer->optimizer) trainer->optimizer_step(lr, *result);
    trainer->finish();
    return 0;
  } catch (const std::exception& e) {
    return fail(e.what());
  }
}

int frt_trainer_forward_backward(frt_trainer* trainer, const frt_step_inputs* inputs, frt_step_result* result) {
  if (!trainer || !inputs || !result) return fail("trainer, inputs and result are required");
  try {
    trainer->make_current();
    std::memset(result, 0, sizeof(*result));
    trainer->forward_backward(*inputs, *result);
    if (trainer->optimizer) result->optimizer_steps = trainer->optimizer->steps();
    trainer->finish();
    return 0;
  } catch (const std::exception& e) {
    return fail(e.what());
  }
}

int frt_trainer_optimizer_step(frt_trainer* trainer, double lr, frt_step_result* result) {
  if (!trainer || !result) return fail("trainer and result are required");
  try {
    trainer->make_current();
    trainer->optimizer_step(lr, *result);
    trainer->finish();
    return 0;
  } catch (const std::exception& e) {
    return fail(e.what());
  }
}

const char* frt_trainer_unproduced_gradients(frt_trainer* trainer) { return trainer ? trainer->unproduced.c_str() : ""; }

int64_t frt_trainer_param_count(const frt_trainer* trainer) { return trainer ? static_cast<int64_t>(trainer->weights->params().size()) : 0; }

int frt_trainer_param_info(const frt_trainer* trainer, int64_t index, frt_param_info* out) {
  if (!trainer || !out) return fail("trainer and out are required");
  const auto& params = trainer->weights->params();
  if (index < 0 || index >= static_cast<int64_t>(params.size())) return fail("parameter index out of range");
  try {
    const ParamView& p = params[static_cast<size_t>(index)];
    std::memset(out, 0, sizeof(*out));
    out->name = trainer->names[static_cast<size_t>(index)].c_str();
    out->dtype = to_frt_dtype(p.dtype);
    if (p.shape.size() > 8) return fail("parameter rank above 8");
    out->ndim = static_cast<int>(p.shape.size());
    for (size_t d = 0; d < p.shape.size(); ++d) out->shape[d] = p.shape[d];
    out->numel = numel(p.shape);
    out->data = trainer->weights->device_ptr(p);
    if (p.in_graph) {
      out->grad = static_cast<char*>(trainer->grads->data()) + p.grad_offset;
      if (trainer->optimizer) {
        out->exp_avg = static_cast<char*>(trainer->optimizer->exp_avg().data()) + p.grad_offset;
        out->exp_avg_sq = static_cast<char*>(trainer->optimizer->exp_avg_sq().data()) + p.grad_offset;
      }
    }
    return 0;
  } catch (const std::exception& e) {
    return fail(e.what());
  }
}

int64_t frt_trainer_param_index(const frt_trainer* trainer, const char* name) {
  if (!trainer || !name || !trainer->weights->contains(name)) return -1;
  const std::string stored = trainer->weights->get(name).name;
  for (size_t i = 0; i < trainer->names.size(); ++i) {
    if (trainer->names[i] == stored) return static_cast<int64_t>(i);
  }
  return -1;
}

int frt_trainer_read_param(const frt_trainer* trainer, int64_t index, void* dst_device, size_t nbytes) {
  if (!trainer || !dst_device) return fail("trainer and dst are required");
  const auto& params = trainer->weights->params();
  if (index < 0 || index >= static_cast<int64_t>(params.size())) return fail("parameter index out of range");
  const ParamView& p = params[static_cast<size_t>(index)];
  if (nbytes != p.nbytes) return fail("size mismatch for parameter " + p.name);
  try {
    trainer->make_current();
    copy_device_to_device(dst_device, trainer->weights->device_ptr(p), nbytes);
    trainer->finish();
    return 0;
  } catch (const std::exception& e) {
    return fail(e.what());
  }
}

int frt_trainer_write_param(frt_trainer* trainer, int64_t index, const void* src_device, size_t nbytes) {
  if (!trainer || !src_device) return fail("trainer and src are required");
  const auto& params = trainer->weights->params();
  if (index < 0 || index >= static_cast<int64_t>(params.size())) return fail("parameter index out of range");
  const ParamView& p = params[static_cast<size_t>(index)];
  if (nbytes != p.nbytes) return fail("size mismatch for parameter " + p.name);
  try {
    trainer->make_current();
    copy_device_to_device(trainer->weights->device_ptr(p), src_device, nbytes);
    if (p.shadow) trainer->weights->refresh_shadows();
    trainer->finish();
    return 0;
  } catch (const std::exception& e) {
    return fail(e.what());
  }
}

int64_t frt_trainer_prefix_len(const frt_trainer* trainer) { return trainer ? trainer->step->prefix_len() : 0; }

int frt_trainer_synchronize(frt_trainer* trainer) {
  if (!trainer) return fail("trainer is null");
  try {
    trainer->make_current();
    cuda_synchronize();
    return 0;
  } catch (const std::exception& e) {
    return fail(e.what());
  }
}

}  // extern "C"
