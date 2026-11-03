// C ABI over the pi05 step: a trainer owns the weights, the arena, the gradient buffer and the optimizer; every call is
// a thin translation of pointers and strings into the engine's types, with exceptions turned into error codes.
#include "api/flashrt_train.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstring>
#include <exception>
#include <unordered_map>
#include <memory>
#include <string>
#include <vector>

#include "core/arena.h"
#include "core/blas.h"
#include "core/comm.h"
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
  if (name == "fused_fp32_master") return AdamWImpl::kFusedFp32Master;
  throw std::runtime_error("unknown adamw implementation '" + name + "' (foreach | fused_bf16 | fused_fp32_master)");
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
  std::unique_ptr<Comm> comm;
  // Overlapped gradient reduction: a layer's gradient range is scaled and summed on the reduction stream as soon as the
  // backward has finished it; the compute stream joins before the optimizer.
  struct GradRange {
    size_t begin = 0, end = 0;  // bytes in the gradient layout
    DType dtype = DType::BF16;
    size_t reduced_flag_first = 0, reduced_flag_last = 0;  // the parameter indices this run covers
  };
  std::unordered_map<std::string, std::vector<GradRange>> ranges_by_prefix;  // layer prefix -> dtype runs
  std::vector<bool> reduced;  // per in-graph parameter index in params(): reduced this step
  cudaStream_t reduce_stream = nullptr;
  cudaEvent_t ready_event = nullptr, done_event = nullptr;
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

  // Per-layer optimizer updates overlapped with the backward: allowed when nothing has to wait for every gradient (no
  // clipping) and no parameter has bf16 shadows to refresh (a profile-wide refresh). Set per step by frt_trainer_step.
  bool early_updates = false;
  double step_lr = 0.0;
  bool shard_optimizer = true;
  size_t auto_arena_margin = 0;  // nonzero: the arena was sized from the free memory with this margin (it may grow later)
  std::vector<std::pair<size_t, size_t>> shard_bounds;  // per rank, gradient-layout bytes (from each rank's FlatAdamW rule)

  // Parameter pieces of the gradient byte range [begin, end) updated by other ranks: broadcast from their owners.
  void broadcast_params(size_t begin, size_t end, cudaStream_t stream) {
    if (!comm || comm->world() <= 1 || !optimizer || shard_bounds.empty()) return;
    const auto& params = weights->params();
    comm->group_begin();
    for (int r = 0; r < comm->world(); ++r) {
      const size_t lo = std::max(begin, shard_bounds[r].first), hi = std::min(end, shard_bounds[r].second);
      if (lo >= hi) continue;
      // walk the in-graph parameters covering [lo, hi): contiguous runs share spacing between the two layouts
      for (size_t i = 0; i < params.size(); ++i) {
        const ParamView& p = params[i];
        if (!p.in_graph) continue;
        const size_t plo = std::max(lo, p.grad_offset), phi = std::min(hi, p.grad_offset + p.nbytes);
        if (plo >= phi) continue;
        char* dst = static_cast<char*>(weights->device_ptr(p)) + (plo - p.grad_offset);
        comm->broadcast(dst, (phi - plo) / dtype_size(p.dtype), p.dtype, r, stream);
      }
    }
    comm->group_end();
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
    if ((comm && comm->world() > 1) || early_updates) finish_reduction();
  }

  bool overlap_enabled() const { return (comm && comm->world() > 1) || early_updates; }

  // After a range's gradient is final (and reduced): update its parameters on the reduction stream.
  void update_on_reduce_stream(size_t begin, size_t end) {
    if (!early_updates || !optimizer) return;
    void* saved = compute_stream();
    set_compute_stream(reduce_stream);  // the optimizer kernels launch on the compute stream
    optimizer->update_bytes(*grads, begin, end);
    set_compute_stream(saved);
  }

  // DeepSpeed's reduce: each rank divides its gradients by the world size in their dtype, then the ranks sum them.
  void scale_and_reduce(size_t begin, size_t end, DType dt, cudaStream_t stream) {
    const float inv = 1.0f / static_cast<float>(comm->world());
    void* g = static_cast<char*>(grads->data()) + begin;
    const int64_t n = static_cast<int64_t>((end - begin) / dtype_size(dt));
    if (dt == DType::BF16) {
      kernels::scale_bf16(static_cast<uint16_t*>(g), static_cast<uint16_t*>(g), inv, n);
    } else {
      kernels::scale_f32(static_cast<float*>(g), static_cast<float*>(g), inv, n);
    }
    if (stream == static_cast<cudaStream_t>(compute_stream())) {
      comm->all_reduce_sum(g, static_cast<size_t>(n), dt);
    } else {  // the scale ran on the compute stream: the reduction stream waits for it
      check_cuda(cudaEventRecord(ready_event, static_cast<cudaStream_t>(compute_stream())), "cudaEventRecord");
      check_cuda(cudaStreamWaitEvent(stream, ready_event, 0), "cudaStreamWaitEvent");
      comm->all_reduce_sum(g, static_cast<size_t>(n), dt, stream);
    }
  }

  // Step::backward reports a layer whose gradients are final: reduce its runs on the reduction stream while the
  // backward continues.
  void on_gradients_ready(const std::string& prefix) {
    if (!overlap_enabled()) return;
    auto it = ranges_by_prefix.find(prefix);
    if (it == ranges_by_prefix.end()) return;
    for (const GradRange& r : it->second) {
      if (r.reduced_flag_first != r.reduced_flag_last && reduced[r.reduced_flag_first]) continue;  // already handled under another key
      if (comm && comm->world() > 1) {
        scale_and_reduce(r.begin, r.end, r.dtype, reduce_stream);
      } else {  // the gradient is final on the compute stream: the reduction stream waits for it
        check_cuda(cudaEventRecord(ready_event, static_cast<cudaStream_t>(compute_stream())), "cudaEventRecord");
        check_cuda(cudaStreamWaitEvent(reduce_stream, ready_event, 0), "cudaStreamWaitEvent");
      }
      update_on_reduce_stream(r.begin, r.end);
      if (early_updates) broadcast_params(r.begin, r.end, reduce_stream);
      for (size_t i = r.reduced_flag_first; i < r.reduced_flag_last; ++i) reduced[i] = true;
    }
  }

  std::vector<std::pair<size_t, size_t>> broadcast_pending;  // ranges finish_reduction found unreduced (not updated early)
  void broadcast_remaining() {
    for (const auto& [b, e] : broadcast_pending) broadcast_params(b, e, static_cast<cudaStream_t>(compute_stream()));
    broadcast_pending.clear();
  }

  // After the backward: the runs no layer hook covered, on the compute stream; then join the reduction stream.
  void finish_reduction() {
    const auto& params = weights->params();
    size_t i = 0;
    while (i < params.size()) {
      if (!params[i].in_graph || reduced[i]) {
        ++i;
        continue;
      }
      const DType dt = params[i].dtype;
      size_t j = i;
      while (j + 1 < params.size() && params[j + 1].in_graph && !reduced[j + 1] && params[j + 1].dtype == dt) ++j;
      if (comm && comm->world() > 1) {
        scale_and_reduce(params[i].grad_offset, params[j].grad_offset + params[j].nbytes, dt, static_cast<cudaStream_t>(compute_stream()));
      }
      broadcast_pending.emplace_back(params[i].grad_offset, params[j].grad_offset + params[j].nbytes);
      i = j + 1;
    }
    check_cuda(cudaEventRecord(done_event, reduce_stream), "cudaEventRecord");
    check_cuda(cudaStreamWaitEvent(static_cast<cudaStream_t>(compute_stream()), done_event, 0), "cudaStreamWaitEvent");
    std::fill(reduced.begin(), reduced.end(), false);
  }

  void ensure_streams() {
    if (reduce_stream) return;
    // highest priority: the reductions and updates issued behind the backward's kernels should not queue behind them
    int least = 0, greatest = 0;
    check_cuda(cudaDeviceGetStreamPriorityRange(&least, &greatest), "cudaDeviceGetStreamPriorityRange");
    check_cuda(cudaStreamCreateWithPriority(&reduce_stream, cudaStreamNonBlocking, greatest), "cudaStreamCreateWithPriority");
    check_cuda(cudaEventCreateWithFlags(&ready_event, cudaEventDisableTiming), "cudaEventCreate");
    check_cuda(cudaEventCreateWithFlags(&done_event, cudaEventDisableTiming), "cudaEventCreate");
    build_reduction_plan();
    frt_trainer* self = this;
    step->set_gradients_ready_hook([self](const std::string& prefix) { self->on_gradients_ready(prefix); });
  }

  // Layer prefixes -> contiguous gradient runs (the checkpoint stores a layer's tensors together; a prefix whose
  // in-graph parameters are not one contiguous run is left to finish_reduction).
  void build_reduction_plan() {
    ranges_by_prefix.clear();
    const auto& params = weights->params();
    reduced.assign(params.size(), false);
    std::unordered_map<std::string, std::vector<size_t>> members;
    for (size_t i = 0; i < params.size(); ++i) {
      if (!params[i].in_graph) continue;
      const std::string& n = params[i].name;
      members[n].push_back(i);  // the parameter itself
      const size_t at = n.find(".layers.");
      if (at != std::string::npos) {
        const size_t dot = n.find('.', at + 8);
        if (dot != std::string::npos) members[n.substr(0, dot + 1)].push_back(i);  // its layer
      }
      const size_t last = n.rfind('.');
      if (last != std::string::npos) members[n.substr(0, last + 1)].push_back(i);  // its module ("model.time_mlp_in.")
    }
    for (auto& [prefix, idx] : members) {
      std::sort(idx.begin(), idx.end());
      bool contiguous = true;
      for (size_t k = 0; k + 1 < idx.size(); ++k) {
        for (size_t m = idx[k] + 1; m < idx[k + 1]; ++m) contiguous = contiguous && !params[m].in_graph;
      }
      if (!contiguous) continue;
      std::vector<GradRange> runs;
      for (size_t i : idx) {
        if (!runs.empty() && runs.back().dtype == params[i].dtype) {  // alignment padding inside a run: zero, never read
          runs.back().end = params[i].grad_offset + params[i].nbytes;
          runs.back().reduced_flag_last = i + 1;
        } else {
          runs.push_back({params[i].grad_offset, params[i].grad_offset + params[i].nbytes, params[i].dtype, i, i + 1});
        }
      }
      ranges_by_prefix[prefix] = std::move(runs);
    }
  }

  ~frt_trainer() {
    if (reduce_stream) cudaStreamDestroy(reduce_stream);
    if (ready_event) cudaEventDestroy(ready_event);
    if (done_event) cudaEventDestroy(done_event);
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
  c->shard_optimizer = 1;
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
    t->shard_optimizer = config->shard_optimizer != 0;
    size_t arena_bytes = config->arena_bytes;
    if (arena_bytes == 0) {
      const size_t margin = config->arena_margin_bytes ? config->arena_margin_bytes : (static_cast<size_t>(1) << 30);
      const size_t free_bytes = cuda_free_bytes();
      if (free_bytes <= margin) throw std::runtime_error("not enough free device memory for the activation arena");
      arena_bytes = free_bytes - margin;
      t->auto_arena_margin = margin;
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
    trainer->early_updates = trainer->optimizer && trainer->adamw_config.max_grad_norm <= 0.0 && !trainer->weights->has_shadows();
    if (trainer->early_updates) {
      trainer->ensure_streams();
      trainer->optimizer->step_begin(lr);  // the layer hooks update as the backward finishes each layer
    }
    trainer->forward_backward(*inputs, *result);
    if (trainer->optimizer) {
      if (trainer->early_updates) {
        const auto clip = trainer->optimizer->clip(*trainer->grads);  // the norm, reported; no clipping in this form
        trainer->optimizer->step_finish(*trainer->grads);
        trainer->broadcast_remaining();
        result->grad_total_norm = clip.total_norm;
        result->clip_coefficient = clip.coefficient;
        result->optimizer_steps = trainer->optimizer->steps();
      } else {
        trainer->optimizer_step(lr, *result);
        trainer->broadcast_params(0, trainer->grads->nbytes(), static_cast<cudaStream_t>(compute_stream()));
      }
    }
    trainer->early_updates = false;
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
      if (trainer->optimizer && trainer->optimizer->owns(p)) {
        const size_t so = trainer->optimizer->state_offset(p);
        out->state_dtype = to_frt_dtype(trainer->optimizer->state_dtype(p.dtype));
        out->exp_avg = static_cast<char*>(trainer->optimizer->exp_avg().data()) + so;
        out->exp_avg_sq = static_cast<char*>(trainer->optimizer->exp_avg_sq().data()) + so;
        if (trainer->optimizer->has_master()) out->master = static_cast<char*>(trainer->optimizer->master().data()) + so;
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

size_t frt_comm_unique_id_size(void) { return Comm::available() ? Comm::unique_id_bytes() : 0; }

int frt_comm_unique_id(void* out) {
  if (!out) return fail("out is required");
  try {
    const std::vector<uint8_t> id = Comm::unique_id();
    std::memcpy(out, id.data(), id.size());
    return 0;
  } catch (const std::exception& e) {
    return fail(e.what());
  }
}

int frt_trainer_set_comm(frt_trainer* trainer, int world, int rank, const void* unique_id) {
  if (!trainer || !unique_id) return fail("trainer and unique_id are required");
  try {
    trainer->make_current();
    trainer->comm = std::make_unique<Comm>(world, rank, unique_id);
    trainer->ensure_streams();
    if (trainer->optimizer && trainer->shard_optimizer && world > 1) {
      if (trainer->optimizer->steps() != 0) return fail("set the communicator before the first step");
      AdamWConfig c = trainer->adamw_config;
      c.shards = world;
      c.shard = rank;
      trainer->optimizer.reset();  // frees the replicated states first
      trainer->optimizer = std::make_unique<FlatAdamW>(*trainer->weights, c);
      trainer->shard_bounds.clear();
      for (int r = 0; r < world; ++r) {
        AdamWConfig probe = c;
        probe.shard = r;
        // the same rule every rank applies (FlatAdamW::shard_begin/end), without building another optimizer
        const size_t total = trainer->weights->grad_total_bytes();
        const size_t unit = (total + static_cast<size_t>(world) - 1) / static_cast<size_t>(world), aligned = (unit + 63) / 64 * 64;
        trainer->shard_bounds.emplace_back(std::min(total, aligned * static_cast<size_t>(r)), std::min(total, aligned * static_cast<size_t>(r + 1)));
      }
      if (trainer->shard_bounds[rank] != std::make_pair(trainer->optimizer->shard_begin(), trainer->optimizer->shard_end())) return fail("shard bounds disagree");
      // The replicated states were allocated before the arena took the rest of the memory: the arena grows into what the
      // sharded states hand back.
      if (trainer->auto_arena_margin && trainer->arena->used() == 0) {
        cuda_synchronize();
        const size_t free_bytes = cuda_free_bytes();
        if (free_bytes > trainer->auto_arena_margin) trainer->arena->resize(trainer->arena->capacity() + free_bytes - trainer->auto_arena_margin);
      }
    }
    return 0;
  } catch (const std::exception& e) {
    return fail(e.what());
  }
}

int frt_trainer_comm_world(const frt_trainer* trainer) { return trainer && trainer->comm ? trainer->comm->world() : 1; }

int frt_trainer_read_grad(const frt_trainer* trainer, int64_t index, void* dst_device, size_t nbytes) {
  if (!trainer || !dst_device) return fail("trainer and dst are required");
  const auto& params = trainer->weights->params();
  if (index < 0 || index >= static_cast<int64_t>(params.size())) return fail("parameter index out of range");
  const ParamView& p = params[static_cast<size_t>(index)];
  if (!p.in_graph) return fail("no gradient for out-of-graph parameter " + p.name);
  if (nbytes != p.nbytes) return fail("size mismatch for parameter " + p.name);
  try {
    trainer->make_current();
    copy_device_to_device(dst_device, static_cast<char*>(trainer->grads->data()) + p.grad_offset, nbytes);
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
