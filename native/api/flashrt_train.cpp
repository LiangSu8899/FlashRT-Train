// C ABI over the pi05 step: a trainer owns the weights, the arena, the gradient buffer and the optimizer; every call is
// a thin translation of pointers and strings into the engine's types, with exceptions turned into error codes.
#include "api/flashrt_train.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <unordered_map>
#include <memory>
#include <string>
#include <vector>

#include "core/adapter.h"
#include "core/arena.h"
#include "core/blas.h"
#include "core/comm.h"
#include "core/cuda_buffer.h"
#include "core/optimizer.h"
#include "core/profile.h"
#include "core/weights.h"
#include "kernels/kernels.h"
#include "models/pi05/bundle.h"
#include "models/pi05/config.h"
#include "models/pi05/objectives.h"
#include "models/pi05/step.h"
#include "rl/value_head.h"

using namespace flashrt_train;
using namespace flashrt_train::pi05;

namespace {

thread_local std::string g_last_error;

int fail(const std::string& what, int code = 1) {
  g_last_error = what;
  return code;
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
    char* params = nullptr;  // the same bytes in the parameter buffer (a run's two layouts share their spacing)
  };
  std::unordered_map<std::string, std::vector<GradRange>> ranges_by_prefix;  // layer prefix -> dtype runs
  // The reduction units: a partition of the in-graph gradient layout into runs (a layer's parameters of one dtype, or a
  // module's outside the layers). With a sharded optimizer every rank owns one slice of every unit: the unit is
  // reduce-scattered, each rank updates its slice, the updated parameters are all-gathered.
  std::vector<GradRange> units;
  bool sharded = false;  // the optimizer owns slices of the units (set_comm with shard_optimizer)
  DeviceBuffer norm_scratch;  // the per-parameter gradient squares summed over the ranks
  std::vector<bool> reduced;  // per in-graph parameter index in params(): reduced this step
  cudaStream_t reduce_stream = nullptr;
  cudaEvent_t ready_event = nullptr, done_event = nullptr;
  AdamWConfig adamw_config;
  void* stream = nullptr;
  int device = 0;
  std::string unproduced;
  void make_current() const { check_cuda(cudaSetDevice(device), "cudaSetDevice"); }  // last backward's unproduced gradient names, newline-separated
  std::vector<std::string> names;  // parameter names in index order (frt_param_info::name points into them)

  // ---- the policy schedule: a rollout's prefix, kept in the arena under everything a later call allocates, and an
  // on-policy update between its forward and its backward ----
  std::string objective_name;
  PolicyState policy;
  size_t policy_mark = 0;
  bool policy_active = false;
  StepInputs update_inputs;
  StepState update_state;
  size_t update_mark = 0;
  bool update_open = false;
  void drop_update() {
    if (!update_open) return;
    update_state = StepState{};
    arena->release(update_mark);
    update_open = false;
  }
  void policy_release() {
    drop_update();
    if (!policy_active) return;
    policy = PolicyState{};
    arena->release(policy_mark);
    policy_active = false;
  }

  // ---- the sampler as a device graph (frt_policy_set_graph): the velocity steps of a rollout captured once per
  // layout and replayed. A velocity step at low width is a few hundred small launches; the graph issues them as one.
  // The captured work reads the kept prefix, the parameters and the arena's scratch at fixed addresses and the
  // sampler's own staging buffers, so a call copies its noise in and its actions and trace out. ----
  struct SamplerGraph {
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    bool warmed = false;  // one eager rollout at this layout first: every GEMM plan exists before the capture
    // the layout the graph is valid for
    int64_t batch = 0;
    int steps = 0;
    bool sde = false, trace = false;
    size_t mark = 0;
    const void* prefix = nullptr;
    cudaStream_t stream = nullptr;
    DeviceBuffer x, eps, sigma, trace_x, trace_v, time;
    std::vector<float> sigma_host;
    void reset() {
      if (exec) cudaGraphExecDestroy(exec);
      if (graph) cudaGraphDestroy(graph);
      *this = SamplerGraph{};
    }
  };
  bool policy_graph = pi05::bundle::kPolicyGraph;
  SamplerGraph sampler;
  cudaStream_t sampler_stream = nullptr;  // the capture stream when the host gave none (the default stream cannot capture)

  // ---- the prefix as a device graph, with the sampler's (frt_policy_set_graph): an observation's prefix is several
  // hundred launches and, at low width, as much launching as computing. The layout is the batch and the masks (which
  // rows hold a token decides the rows computed, what attends what and the rotary rows); what follows from the masks
  // alone stays on the device (PolicyTables). A call copies its images and token ids into the graph's buffers; the
  // state the capture left (the kept keys and values, in the arena at the addresses of every call) is the call's. ----
  struct PrefixGraph {
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    bool warmed = false;  // one eager prefix at this layout first: its GEMM plans and the tables exist before the capture
    int64_t batch = 0;
    size_t mark = 0, after = 0;  // the arena before the prefix and after it
    cudaStream_t stream = nullptr;
    std::vector<uint8_t> lang_masks, image_masks;
    PolicyTables tables;
    std::array<DeviceBuffer, 3> images;
    DeviceBuffer tokens;
    PolicyState state;
    void reset() {
      if (exec) cudaGraphExecDestroy(exec);
      if (graph) cudaGraphDestroy(graph);
      *this = PrefixGraph{};
    }
  };
  bool prefix_graph = pi05::bundle::kPolicyPrefixGraph;
  PrefixGraph prefix;

  // An observation's prefix through the graph of its layout: the first call at a layout runs eagerly (and leaves the
  // tables), the second captures, the later ones replay.
  void prefix_through_graph(const StepInputs& in) {
    const int64_t B = in.batch, T = model_config.text_tokens;
    if (!stream && !sampler_stream) check_cuda(cudaStreamCreate(&sampler_stream), "cudaStreamCreate");
    cudaStream_t s = stream ? static_cast<cudaStream_t>(stream) : sampler_stream;
    PrefixGraph& g = prefix;
    if (g.batch != B || g.mark != arena->mark() || g.stream != s || g.lang_masks != in.lang_masks || g.image_masks != in.image_masks) {
      g.reset();
      g.batch = B, g.mark = arena->mark(), g.stream = s, g.lang_masks = in.lang_masks, g.image_masks = in.image_masks;
    }
    if (!g.warmed) {
      g.warmed = true;
      step->policy_prefix(in, policy, &g.tables);
      return;
    }
    void* const saved = compute_stream();
    set_compute_stream(s);
    try {
      const int64_t image_bytes = in.images[0].nbytes(), token_bytes = B * T * static_cast<int64_t>(sizeof(int64_t));
      if (!g.exec) {
        StepInputs captured = in;
        for (int cam = 0; cam < model_config.cameras; ++cam) {
          g.images[static_cast<size_t>(cam)] = DeviceBuffer(static_cast<size_t>(image_bytes));
          captured.images[cam].data = g.images[static_cast<size_t>(cam)].data();
        }
        g.tokens = DeviceBuffer(static_cast<size_t>(token_bytes));
        captured.lang_tokens.data = g.tokens.data();
        check_cuda(cudaStreamSynchronize(s), "cudaStreamSynchronize");
        check_cuda(cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal), "cudaStreamBeginCapture");
        try {
          step->policy_prefix(captured, policy, &g.tables);
        } catch (...) {
          cudaGraph_t discarded = nullptr;
          cudaStreamEndCapture(s, &discarded);
          if (discarded) cudaGraphDestroy(discarded);
          throw;
        }
        check_cuda(cudaStreamEndCapture(s, &g.graph), "cudaStreamEndCapture");
        if (!g.graph) throw std::runtime_error("policy prefix: the capture was invalidated (an operation in the prefix cannot be captured)");
        check_cuda(cudaGraphInstantiate(&g.exec, g.graph, 0), "cudaGraphInstantiate");
        g.state = policy;
        g.after = arena->mark();
      }
      // this call's images and ids in, then the captured prefix: all queued on the capture stream
      for (int cam = 0; cam < model_config.cameras; ++cam) {
        kernels::copy_rows(g.images[static_cast<size_t>(cam)].data(), image_bytes, in.images[cam].data, image_bytes, image_bytes, 1);
      }
      kernels::copy_rows(g.tokens.data(), token_bytes, in.lang_tokens.data, token_bytes, token_bytes, 1);
      check_cuda(cudaGraphLaunch(g.exec, s), "cudaGraphLaunch");
      policy = g.state;
      arena->seek(g.after);
      if (!stream) check_cuda(cudaStreamSynchronize(s), "cudaStreamSynchronize");  // our own stream: done before the call returns
    } catch (...) {
      set_compute_stream(saved);
      g.reset();
      throw;
    }
    set_compute_stream(saved);
  }

  // The eager rollout: x advances in `actions`.
  // A schedule's evaluations. `te` holds the time embedding of every (evaluation, sample), [steps * B, expert dim] on
  // the device. schedule_conditions is the conditioning of all of them in one pass where the step shares it between
  // evaluations (empty otherwise, and each evaluation then computes its own); schedule_velocity queues evaluation s.
  DTensor schedule_embeddings(const std::vector<float>& times, int steps) {  // times: [steps * B], host
    const int64_t B = policy.batch, DE = arch::kExpertDim;
    const DType dtype = step->policy_time_dtype();
    const DTensor te{arena->alloc(static_cast<size_t>(steps * B * DE) * dtype_size(dtype)), {steps * B, DE}, dtype};
    step->policy_time_embedding(times, te.data);
    return te;
  }
  // uniform: every sample of an evaluation has the evaluation's time
  PolicyConditions schedule_conditions(const DTensor& te, int steps, bool uniform) {
    const bool share = step->policy_fused() ? step->policy_hoists() : step->policy_shares_conditions();
    return share ? step->policy_conditions(te, steps, policy.batch, uniform) : PolicyConditions{};
  }
  void schedule_velocity(const DTensor& te, const PolicyConditions& shared, int s, const DTensor& x, const DTensor& v) {
    const int64_t B = policy.batch, DE = arch::kExpertDim;
    const DTensor one{static_cast<char*>(te.data) + static_cast<size_t>(s) * static_cast<size_t>(B * DE) * dtype_size(te.dtype), {B, DE}, te.dtype};
    if (!step->policy_fused()) {
      step->policy_velocity(policy, x, one, v, nullptr, shared.steps > 0 ? &shared : nullptr, s);
    } else if (shared.steps > 0) {
      step->policy_velocity(policy, x, shared, s, v);
    } else {
      const size_t mark = arena->mark();
      const PolicyConditions own = step->policy_conditions(one, 1, B);
      step->policy_velocity(policy, x, own, 0, v);
      arena->release(mark);
    }
  }

  void sample_eager(int steps, const float* sigma, const float* step_noise, float* actions, float* trace_x, float* trace_v) {
    const int64_t B = policy.batch, S = model_config.suffix_len;
    const int64_t A = weights->get("model.action_out_proj.weight").shape[0], n = B * S * A, nbytes = n * static_cast<int64_t>(sizeof(float));
    const size_t mark = arena->mark();
    try {
      const DTensor x{actions, {B, S, A}, DType::F32};
      const DTensor v{arena->alloc(static_cast<size_t>(nbytes)), {B, S, A}, DType::F32};
      // the host's schedule: t from 1 in fp32 steps of dt = -1 / steps
      const float dt = -1.0f / static_cast<float>(steps);
      std::vector<float> times(static_cast<size_t>(steps) * static_cast<size_t>(B));
      float time = 1.0f;
      for (int s = 0; s < steps; ++s, time += dt) std::fill_n(times.begin() + static_cast<int64_t>(s) * B, B, time);
      const DTensor te = schedule_embeddings(times, steps);
      const PolicyConditions conditions = schedule_conditions(te, steps, true);
      for (int s = 0; s < steps; ++s) {
        schedule_velocity(te, conditions, s, x, v);
        if (trace_x) kernels::copy_rows(trace_x + static_cast<int64_t>(s) * n, nbytes, actions, nbytes, nbytes, 1);
        if (trace_v) kernels::copy_rows(trace_v + static_cast<int64_t>(s) * n, nbytes, v.data, nbytes, nbytes, 1);
        kernels::policy_step_f32(actions, v.as<float>(), step_noise ? step_noise + static_cast<int64_t>(s) * n : nullptr, dt, sigma ? sigma[s] : 0.0f,
                                 actions, n);
      }
    } catch (...) {
      arena->release(mark);
      throw;
    }
    arena->release(mark);
  }

  // The same rollout through the graph of its layout (captured on the second call at a layout; the first runs eagerly).
  // Returns false when this call was the eager one.
  bool sample_graph(const float* noise, int steps, const float* sigma, const float* step_noise, float* actions, float* trace_x, float* trace_v) {
    const int64_t B = policy.batch, S = model_config.suffix_len, DE = arch::kExpertDim;
    const int64_t A = weights->get("model.action_out_proj.weight").shape[0], n = B * S * A, nbytes = n * static_cast<int64_t>(sizeof(float));
    const bool sde = sigma != nullptr, trace = trace_x || trace_v;
    if (!stream && !sampler_stream) check_cuda(cudaStreamCreate(&sampler_stream), "cudaStreamCreate");
    cudaStream_t s = stream ? static_cast<cudaStream_t>(stream) : sampler_stream;
    SamplerGraph& g = sampler;
    if (g.batch != B || g.steps != steps || g.sde != sde || g.trace != trace || g.mark != arena->mark() || g.prefix != policy.k[0].data || g.stream != s) {
      static const bool log = std::getenv("FRT_TRAIN_POLICY_GRAPH_LOG") != nullptr;  // why a layout was dropped
      if (log) {
        std::fprintf(stderr, "frt policy graph: new layout (batch %lld -> %lld, steps %d -> %d, sde %d -> %d, trace %d -> %d, arena mark %zu -> %zu, "
                             "prefix %p -> %p, stream %p -> %p)\n",
                     static_cast<long long>(g.batch), static_cast<long long>(B), g.steps, steps, int(g.sde), int(sde), int(g.trace), int(trace), g.mark,
                     arena->mark(), g.prefix, static_cast<const void*>(policy.k[0].data), static_cast<void*>(g.stream), static_cast<void*>(s));
      }
      g.reset();
      g.batch = B, g.steps = steps, g.sde = sde, g.trace = trace, g.mark = arena->mark(), g.prefix = policy.k[0].data, g.stream = s;
    }
    if (!g.warmed) {
      g.warmed = true;
      return false;
    }
    void* const saved = compute_stream();
    set_compute_stream(s);
    try {
      const float dt = -1.0f / static_cast<float>(steps);
      const DType time_dtype = step->policy_time_dtype();
      const int64_t time_bytes = B * DE * static_cast<int64_t>(dtype_size(time_dtype));
      if (!g.exec) {  // the staging buffers and the schedule's time embeddings, then the capture
        g.x = DeviceBuffer(static_cast<size_t>(nbytes));
        g.time = DeviceBuffer(static_cast<size_t>(steps * time_bytes));
        if (sde) {
          g.eps = DeviceBuffer(static_cast<size_t>(steps * nbytes));
          g.sigma = DeviceBuffer(static_cast<size_t>(steps) * sizeof(float));
        }
        if (trace) {
          g.trace_x = DeviceBuffer(static_cast<size_t>(steps * nbytes));
          g.trace_v = DeviceBuffer(static_cast<size_t>(steps * nbytes));
        }
        float time = 1.0f;
        for (int k = 0; k < steps; ++k) {
          step->policy_time_embedding(std::vector<float>(static_cast<size_t>(B), time), static_cast<char*>(g.time.data()) + k * time_bytes);
          time += dt;
        }
        float* const gx = static_cast<float*>(g.x.data());
        check_cuda(cudaStreamSynchronize(s), "cudaStreamSynchronize");
        check_cuda(cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal), "cudaStreamBeginCapture");
        const size_t mark = arena->mark();
        try {
          const DTensor x{gx, {B, S, A}, DType::F32};
          const DTensor v{arena->alloc(static_cast<size_t>(nbytes)), {B, S, A}, DType::F32};
          const DTensor te{g.time.data(), {static_cast<int64_t>(steps) * B, DE}, time_dtype};
          const PolicyConditions conditions = schedule_conditions(te, steps, true);  // captured: a replay reads the weights of its time
          for (int k = 0; k < steps; ++k) {
            schedule_velocity(te, conditions, k, x, v);
            if (trace) {
              kernels::copy_rows(static_cast<float*>(g.trace_x.data()) + static_cast<int64_t>(k) * n, nbytes, gx, nbytes, nbytes, 1);
              kernels::copy_rows(static_cast<float*>(g.trace_v.data()) + static_cast<int64_t>(k) * n, nbytes, v.data, nbytes, nbytes, 1);
            }
            if (sde) {
              kernels::policy_step_sigma_f32(gx, v.as<float>(), static_cast<const float*>(g.eps.data()) + static_cast<int64_t>(k) * n, dt,
                                             static_cast<const float*>(g.sigma.data()) + k, gx, n);
            } else {
              kernels::policy_step_f32(gx, v.as<float>(), nullptr, dt, 0.0f, gx, n);
            }
          }
        } catch (...) {
          arena->release(mark);
          cudaGraph_t discarded = nullptr;
          cudaStreamEndCapture(s, &discarded);
          if (discarded) cudaGraphDestroy(discarded);
          throw;
        }
        arena->release(mark);
        check_cuda(cudaStreamEndCapture(s, &g.graph), "cudaStreamEndCapture");
        if (!g.graph) throw std::runtime_error("policy sampler: the capture was invalidated (an operation in the rollout cannot be captured)");
        check_cuda(cudaGraphInstantiate(&g.exec, g.graph, 0), "cudaGraphInstantiate");
      }
      // this call's inputs in, the captured steps, its outputs out: all queued on the capture stream
      kernels::copy_rows(g.x.data(), nbytes, noise, nbytes, nbytes, 1);
      if (sde) {
        kernels::copy_rows(g.eps.data(), steps * nbytes, step_noise, steps * nbytes, steps * nbytes, 1);
        g.sigma_host.assign(sigma, sigma + steps);
        copy_host_to_device_async(g.sigma.data(), g.sigma_host.data(), static_cast<size_t>(steps) * sizeof(float));
      }
      check_cuda(cudaGraphLaunch(g.exec, s), "cudaGraphLaunch");
      kernels::copy_rows(actions, nbytes, g.x.data(), nbytes, nbytes, 1);
      if (trace_x) kernels::copy_rows(trace_x, steps * nbytes, g.trace_x.data(), steps * nbytes, steps * nbytes, 1);
      if (trace_v) kernels::copy_rows(trace_v, steps * nbytes, g.trace_v.data(), steps * nbytes, steps * nbytes, 1);
      if (!stream) check_cuda(cudaStreamSynchronize(s), "cudaStreamSynchronize");  // the sampler's own stream: done before the call returns
    } catch (...) {
      set_compute_stream(saved);
      g.reset();
      throw;
    }
    set_compute_stream(saved);
    return true;
  }

  StepInputs inputs(const frt_step_inputs& in, bool need_noise = true) const {
    if (in.batch <= 0) throw std::runtime_error("batch must be positive");
    const int64_t B = in.batch, T = model_config.text_tokens, S = model_config.suffix_len;
    const int64_t A = weights->get("model.action_out_proj.weight").shape[0];
    StepInputs s;
    s.batch = B;
    for (int cam = 0; cam < model_config.cameras; ++cam) {
      if (!in.images[cam]) throw std::runtime_error("images[" + std::to_string(cam) + "] is null");
      s.images[cam] = {const_cast<void*>(in.images[cam]), {B, model_config.image_frames, 3, arch::kImage, arch::kImage}, DType::BF16};
    }
    if (!in.lang_tokens || !in.lang_masks) throw std::runtime_error("lang_tokens and lang_masks are required");
    s.lang_tokens = {const_cast<int64_t*>(in.lang_tokens), {B, T}, DType::I64};
    s.lang_masks.assign(in.lang_masks, in.lang_masks + B * T);
    if (in.image_masks) s.image_masks.assign(in.image_masks, in.image_masks + B * model_config.cameras);
    if (!in.actions || (need_noise && !in.noise)) throw std::runtime_error("actions and noise are required");
    if (in.actions_dtype != FRT_BF16 && in.actions_dtype != FRT_F32) throw std::runtime_error("actions_dtype must be FRT_BF16 or FRT_F32");
    s.actions = {const_cast<void*>(in.actions), {B, S, A}, in.actions_dtype == FRT_BF16 ? DType::BF16 : DType::F32};
    if (in.noise) s.noise = {const_cast<float*>(in.noise), {B, S, A}, DType::F32};
    if (in.time) s.time.assign(in.time, in.time + B);
    if (in.loss_mask) {
      if (in.loss_mask_dtype != FRT_BF16 && in.loss_mask_dtype != FRT_F32) throw std::runtime_error("loss_mask_dtype must be FRT_BF16 or FRT_F32");
      s.loss_mask = {const_cast<void*>(in.loss_mask), {B, S, A}, in.loss_mask_dtype == FRT_BF16 ? DType::BF16 : DType::F32};
    }
    if (in.dataset_id) s.dataset_id.assign(in.dataset_id, in.dataset_id + B);
    if (model_config.soft_prompt_tokens > 0 && !in.dataset_id) throw std::runtime_error("the soft prompt needs dataset_id");
    return s;
  }

  // Per-layer optimizer updates overlapped with the backward: allowed when nothing has to wait for every gradient (no
  // clipping) and no parameter has bf16 shadows to refresh (a profile-wide refresh). Set per step by frt_trainer_step.
  bool early_updates = false;
  // Gradient accumulation: the running sum of the backwards since the last zero (the host's .grad), in the layout of
  // `grads`; `accumulated` counts them.
  bool accumulate = false;
  std::unique_ptr<DeviceBuffer> grad_sum;
  int64_t accumulated = 0;
  bool sum_reduced = false;  // in a group: the sum is the ranks' reduced one, and takes no further backward before a zero
  double step_lr = 0.0;
  bool shard_optimizer = true;
  size_t auto_arena_margin = 0;  // nonzero: the arena was sized from the free memory with this margin (it may grow later)

  // A unit's equal slices: `world` slices of a 64-byte multiple; the last rank's slice also takes the remainder (under
  // world * 64 bytes), which is all-reduced and broadcast rather than scattered and gathered.
  size_t piece_bytes(const GradRange& u) const { return (u.end - u.begin) / static_cast<size_t>(comm->world()) / 64 * 64; }
  std::pair<size_t, size_t> piece_of(const GradRange& u, int rank) const {
    const size_t piece = piece_bytes(u), lo = u.begin + piece * static_cast<size_t>(rank);
    return {lo, rank == comm->world() - 1 ? u.end : lo + piece};
  }
  bool is_unit(const GradRange& r) const {
    auto it = std::lower_bound(units.begin(), units.end(), r.begin, [](const GradRange& u, size_t b) { return u.begin < b; });
    return it != units.end() && it->begin == r.begin && it->end == r.end;
  }

  // Sharded reduction of one unit on `stream`: scale, reduce-scatter (this rank's slice summed), the slice's optimizer
  // update, all-gather of the updated parameters; the remainder all-reduced and broadcast by the last rank.
  void reduce_scatter_unit(const GradRange& u, cudaStream_t stream) {
    const size_t elem = dtype_size(u.dtype), len = u.end - u.begin, piece = piece_bytes(u), body = piece * static_cast<size_t>(comm->world());
    const float inv = 1.0f / static_cast<float>(comm->world());
    void* g = static_cast<char*>(grads->data()) + u.begin;
    const int64_t n = static_cast<int64_t>(len / elem);
    if (u.dtype == DType::BF16) {
      kernels::scale_bf16(static_cast<uint16_t*>(g), static_cast<uint16_t*>(g), inv, n);
    } else {
      kernels::scale_f32(static_cast<float*>(g), static_cast<float*>(g), inv, n);
    }
    if (stream != static_cast<cudaStream_t>(compute_stream())) {  // the scale ran on the compute stream
      check_cuda(cudaEventRecord(ready_event, static_cast<cudaStream_t>(compute_stream())), "cudaEventRecord");
      check_cuda(cudaStreamWaitEvent(stream, ready_event, 0), "cudaStreamWaitEvent");
    }
    if (piece) comm->reduce_scatter_sum(g, piece / elem, u.dtype, stream);
    if (body < len) comm->all_reduce_sum(static_cast<char*>(g) + body, (len - body) / elem, u.dtype, stream);
    const auto [lo, hi] = piece_of(u, comm->rank());
    update_on_stream(lo, hi, stream);
    if (piece) comm->all_gather(u.params, piece / elem, u.dtype, stream);
    if (body < len) comm->broadcast(u.params + body, (len - body) / elem, u.dtype, comm->world() - 1, stream);
  }

  // After the optimizer's own step (no early updates): every unit's updated parameters from their owners.
  void gather_all_units() {
    if (!sharded) return;
    cudaStream_t stream = static_cast<cudaStream_t>(compute_stream());
    comm->group_begin();  // one group: the units' gathers are queued and launched together by group_end
    for (const GradRange& u : units) {
      const size_t elem = dtype_size(u.dtype), len = u.end - u.begin, piece = piece_bytes(u), body = piece * static_cast<size_t>(comm->world());
      if (piece) comm->all_gather(u.params, piece / elem, u.dtype, stream);
      if (body < len) comm->broadcast(u.params + body, (len - body) / elem, u.dtype, comm->world() - 1, stream);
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
    if (reduces_each_backward() || early_updates) finish_reduction();
    accumulate_backward();
  }

  // In a group every backward's gradient is reduced as it is produced, unless the backwards are being accumulated: the
  // ranks then reduce their sums once, at the optimizer step.
  bool reduces_each_backward() const { return comm && comm->world() > 1 && !accumulate; }
  bool overlap_enabled() const { return reduces_each_backward() || early_updates; }

  // After a range's gradient is final (and reduced): update its parameters on `stream`.
  void update_on_stream(size_t begin, size_t end, cudaStream_t stream) {
    if (!early_updates || !optimizer) return;
    void* saved = compute_stream();
    set_compute_stream(stream);  // the optimizer kernels launch on the compute stream
    optimizer->update_bytes(*grads, begin, end);
    set_compute_stream(saved);
  }

  // DeepSpeed's reduce: each rank divides its gradients by the world size in their dtype, then the ranks sum them.
  void scale_and_reduce(size_t begin, size_t end, DType dt, cudaStream_t stream) { scale_and_reduce(*grads, begin, end, dt, stream); }
  void scale_and_reduce(DeviceBuffer& buffer, size_t begin, size_t end, DType dt, cudaStream_t stream) {
    const float inv = 1.0f / static_cast<float>(comm->world());
    void* g = static_cast<char*>(buffer.data()) + begin;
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
        if (sharded && early_updates) {
          if (!is_unit(r)) continue;  // a sub-range of a unit: left to finish_reduction, which goes by units
          reduce_scatter_unit(r, reduce_stream);
          for (size_t i = r.reduced_flag_first; i < r.reduced_flag_last; ++i) reduced[i] = true;
          continue;
        }
        scale_and_reduce(r.begin, r.end, r.dtype, reduce_stream);
      } else {  // the gradient is final on the compute stream: the reduction stream waits for it
        check_cuda(cudaEventRecord(ready_event, static_cast<cudaStream_t>(compute_stream())), "cudaEventRecord");
        check_cuda(cudaStreamWaitEvent(reduce_stream, ready_event, 0), "cudaStreamWaitEvent");
      }
      update_on_stream(r.begin, r.end, reduce_stream);
      for (size_t i = r.reduced_flag_first; i < r.reduced_flag_last; ++i) reduced[i] = true;
    }
  }

  // After the backward: the runs no layer hook covered, on the compute stream; then join the reduction stream.
  void finish_reduction() {
    const auto& params = weights->params();
    cudaStream_t stream = static_cast<cudaStream_t>(compute_stream());
    if (sharded) {
      for (const GradRange& u : units) {
        if (reduced[u.reduced_flag_first]) continue;
        if (early_updates) {
          reduce_scatter_unit(u, stream);
        } else {
          scale_and_reduce(u.begin, u.end, u.dtype, stream);
        }
        for (size_t i = u.reduced_flag_first; i < u.reduced_flag_last; ++i) reduced[i] = true;
      }
    } else {
      size_t i = 0;
      while (i < params.size()) {
        if (!params[i].in_graph || reduced[i]) {
          ++i;
          continue;
        }
        const DType dt = params[i].dtype;
        size_t j = i;
        while (j + 1 < params.size() && params[j + 1].in_graph && !reduced[j + 1] && params[j + 1].dtype == dt) ++j;
        if (comm && comm->world() > 1) scale_and_reduce(params[i].grad_offset, params[j].grad_offset + params[j].nbytes, dt, stream);
        i = j + 1;
      }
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
          runs.push_back({params[i].grad_offset, params[i].grad_offset + params[i].nbytes, params[i].dtype, i, i + 1, static_cast<char*>(weights->device_ptr(params[i]))});
        }
      }
      ranges_by_prefix[prefix] = std::move(runs);
    }
    // The units: every in-graph parameter under its layer (".layers.N.") or else its module; a unit is a run of
    // consecutive in-graph parameters of one dtype (consecutive in both layouts, so the all-gather can go in place).
    units.clear();
    std::unordered_map<std::string, std::vector<size_t>> unit_members;
    std::vector<std::string> unit_order;
    for (size_t i = 0; i < params.size(); ++i) {
      if (!params[i].in_graph) continue;
      const std::string& n = params[i].name;
      std::string key;
      const size_t at = n.find(".layers.");
      const size_t dot = at != std::string::npos ? n.find('.', at + 8) : std::string::npos;
      if (dot != std::string::npos) {
        key = n.substr(0, dot + 1);
      } else {
        const size_t last = n.rfind('.');
        key = last != std::string::npos ? n.substr(0, last + 1) : n;
      }
      if (unit_members.find(key) == unit_members.end()) unit_order.push_back(key);
      unit_members[key].push_back(i);
    }
    for (const std::string& key : unit_order) {
      const std::vector<size_t>& idx = unit_members[key];
      for (size_t k = 0; k < idx.size(); ++k) {
        const size_t i = idx[k];
        if (!units.empty() && units.back().reduced_flag_last == i && units.back().dtype == params[i].dtype && k > 0) {
          units.back().end = params[i].grad_offset + params[i].nbytes;
          units.back().reduced_flag_last = i + 1;
        } else {
          units.push_back({params[i].grad_offset, params[i].grad_offset + params[i].nbytes, params[i].dtype, i, i + 1, static_cast<char*>(weights->device_ptr(params[i]))});
        }
      }
    }
    std::sort(units.begin(), units.end(), [](const GradRange& a, const GradRange& b) { return a.begin < b.begin; });
  }

  ~frt_trainer() {
    if (reduce_stream) cudaStreamDestroy(reduce_stream);
    if (ready_event) cudaEventDestroy(ready_event);
    if (done_event) cudaEventDestroy(done_event);
  }

  // The buffer the optimizer and the host read: the running sum under accumulation, else the last backward's.
  DeviceBuffer& current_grads() {
    if (!accumulate) return *grads;
    if (accumulated == 0) throw std::runtime_error("gradient accumulation is on and no backward has run since the last zero");
    return *grad_sum;
  }

  // After a backward under accumulation: the first of a group is copied (its bits, signed zeros included), the
  // following are added in each gradient's dtype.
  void accumulate_backward() {
    if (!accumulate) return;
    if (sum_reduced) throw std::runtime_error("the accumulated gradients were reduced by an optimizer step: frt_trainer_zero_gradients before the next backward");
    if (!grad_sum) grad_sum = std::make_unique<DeviceBuffer>(grads->nbytes());
    if (accumulated == 0) {
      copy_device_to_device(grad_sum->data(), grads->data(), grads->nbytes());
    } else {
      for (const ParamView& p : weights->params()) {
        if (!p.in_graph) continue;
        char* sum = static_cast<char*>(grad_sum->data()) + p.grad_offset;
        const char* g = static_cast<const char*>(grads->data()) + p.grad_offset;
        if (p.dtype == DType::BF16) {
          kernels::add_bf16(reinterpret_cast<const uint16_t*>(sum), reinterpret_cast<const uint16_t*>(g), reinterpret_cast<uint16_t*>(sum),
                            static_cast<int64_t>(p.nbytes / sizeof(uint16_t)));
        } else if (p.dtype == DType::F32) {
          kernels::add_f32(reinterpret_cast<const float*>(sum), reinterpret_cast<const float*>(g), reinterpret_cast<float*>(sum),
                           static_cast<int64_t>(p.nbytes / sizeof(float)));
        } else {
          throw std::runtime_error("gradient accumulation: unsupported gradient dtype of " + p.name);
        }
      }
    }
    ++accumulated;
  }

  // Accumulation in a group, once per optimizer step: every rank's sum divided by the world size and summed over the
  // ranks (DeepSpeed's reduce, applied to the sums). A rank that ran no backward since the last zero contributes
  // zeros. Every rank then holds the same gradient, whatever each of them accumulated.
  void reduce_accumulated() {
    if (sum_reduced) throw std::runtime_error("the accumulated gradients were already reduced: frt_trainer_zero_gradients first");
    if (!grad_sum) grad_sum = std::make_unique<DeviceBuffer>(grads->nbytes());
    if (accumulated == 0) {
      zero_device(grad_sum->data(), grads->nbytes());
      accumulated = 1;
    }
    cudaStream_t stream = static_cast<cudaStream_t>(compute_stream());
    const auto& params = weights->params();
    size_t i = 0;
    while (i < params.size()) {  // runs of in-graph parameters of one dtype, in the gradient layout
      if (!params[i].in_graph) {
        ++i;
        continue;
      }
      const DType dt = params[i].dtype;
      size_t j = i;
      while (j + 1 < params.size() && params[j + 1].in_graph && params[j + 1].dtype == dt &&
             params[j + 1].grad_offset == params[j].grad_offset + params[j].nbytes) {
        ++j;
      }
      scale_and_reduce(*grad_sum, params[i].grad_offset, params[j].grad_offset + params[j].nbytes, dt, stream);
      i = j + 1;
    }
    sum_reduced = true;
  }

  void optimizer_step(double lr, frt_step_result& result) {
    if (!optimizer) throw std::runtime_error("the trainer was created without the optimizer");
    DeviceBuffer& g = current_grads();
    const auto clip = optimizer->clip(g);
    optimizer->step(g, lr);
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
  c->image_frames = model.image_frames;
  c->mem_attention_every = model.mem_attention_every;
  c->mem_drop_after = model.mem_drop_after;
  const AdamWConfig adamw;
  c->beta1 = adamw.beta1;
  c->beta2 = adamw.beta2;
  c->eps = adamw.eps;
  c->weight_decay = adamw.weight_decay;
  c->max_grad_norm = adamw.max_grad_norm;
  c->activation_budget = static_cast<size_t>(-2);  // automatic
  c->optimizer = 1;
  c->device = -1;
  c->shard_optimizer = 1;
  c->gemm_reference_width = -1;
  c->cameras = arch::kCameras;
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
    if (config->cameras < 1 || config->cameras > arch::kCameras) throw std::runtime_error("cameras must be 1 to 3");
    t->model_config.cameras = config->cameras;
    t->model_config.profile = pi05::parse_profile(config->profile ? config->profile : "openpi_bf16");
    t->objective_name = config->objective ? config->objective : "flow_matching";
    t->objective = make_objective(t->objective_name);
    if (config->soft_prompt_tokens < 0) throw std::runtime_error("soft_prompt_tokens must be >= 0");
    t->model_config.soft_prompt_tokens = config->soft_prompt_tokens;
    t->objective->set_soft_prompt(config->soft_prompt_tokens);
    if (config->image_frames < 1 || config->mem_attention_every < 1 || config->mem_drop_after < 0) {
      throw std::runtime_error("image_frames and mem_attention_every must be >= 1, mem_drop_after >= 0");
    }
    t->model_config.image_frames = config->image_frames;
    t->model_config.mem_attention_every = config->mem_attention_every;
    t->model_config.mem_drop_after = config->mem_drop_after;
    const Objective& objective = *t->objective;
    // partial-parameter forms: frozen name fragments and a PEFT adapter (every base parameter frozen, the pairs trained)
    std::vector<std::string> frozen, adapters;
    if (config->frozen) {
      std::string list = config->frozen;
      for (size_t at = 0; at <= list.size();) {
        const size_t comma = list.find(',', at);
        const std::string item = list.substr(at, comma == std::string::npos ? std::string::npos : comma - at);
        if (!item.empty()) frozen.push_back(item);
        if (comma == std::string::npos) break;
        at = comma + 1;
      }
    }
    const bool has_adapter = config->adapter && config->adapter[0];
    if (has_adapter) {
      const AdapterSpec adapter = read_adapter(config->adapter);
      adapters.push_back(adapter.weights);
      t->model_config.lora_scaling = adapter.scaling;
    }
    const auto frozen_param = [frozen, has_adapter](const std::string& name) {
      if (is_adapter_param(name)) return false;
      if (has_adapter) return true;
      for (const std::string& fragment : frozen) {
        if (name.find(fragment) != std::string::npos) return true;
      }
      return false;
    };
    t->weights = std::make_unique<ModelWeights>(ModelWeights::load(
        config->model_path,
        [&objective, frozen_param](const std::string& name) { return out_of_graph(name) || objective.out_of_graph(name) || frozen_param(name); },
        param_dtype_fn(t->model_config.profile), 64, shadow_fn(t->model_config.profile), adapters));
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
    if (config->gemm_algo) {
      if (std::strcmp(config->gemm_algo, "autotune") == 0) {
        t->blas->set_autotune(true);
      } else if (std::strcmp(config->gemm_algo, "heuristic") == 0) {
        t->blas->set_autotune(false);
        t->blas->set_invariant(false);
      } else if (std::strcmp(config->gemm_algo, "invariant") == 0) {
        t->blas->set_autotune(false);
        t->blas->set_invariant(true);
      } else {
        throw std::runtime_error("gemm_algo must be heuristic, autotune or invariant");
      }
    }
    if (config->gemm_reference_width >= 0) t->blas->set_reference_width(config->gemm_reference_width);
    if (const char* graph = std::getenv("FRT_TRAIN_POLICY_GRAPH")) t->policy_graph = std::atoi(graph) != 0;
    if (const char* graph = std::getenv("FRT_TRAIN_POLICY_PREFIX_GRAPH")) t->prefix_graph = std::atoi(graph) != 0;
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
    if (config->mlp_gate_up) {
      if (std::strcmp(config->mlp_gate_up, "fused") == 0) {
        t->step->set_fused_gate_up(true);
      } else if (std::strcmp(config->mlp_gate_up, "split") == 0) {
        t->step->set_fused_gate_up(false);
      } else {
        throw std::runtime_error("mlp_gate_up must be fused or split");
      }
    }
    if (config->key_pitch) {
      if (std::strcmp(config->key_pitch, "aligned") == 0) {
        t->step->set_aligned_key_pitch(true);
      } else if (std::strcmp(config->key_pitch, "packed") == 0) {
        t->step->set_aligned_key_pitch(false);
      } else {
        throw std::runtime_error("key_pitch must be aligned or packed");
      }
    }
    if (config->attention_logits) {
      if (std::strcmp(config->attention_logits, "bf16") == 0) {
        t->step->set_fp32_attention_logits(false);
      } else if (std::strcmp(config->attention_logits, "fp32") == 0) {
        t->step->set_fp32_attention_logits(true);
      } else {
        throw std::runtime_error("attention_logits must be bf16 or fp32");
      }
    }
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
    trainer->sampler.reset();
    if (trainer->sampler_stream) cudaStreamDestroy(trainer->sampler_stream);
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
    if (trainer->accumulate) throw std::runtime_error("gradient accumulation is on: frt_trainer_forward_backward and frt_trainer_optimizer_step");
    trainer->early_updates = trainer->optimizer && trainer->adamw_config.max_grad_norm <= 0.0 && !trainer->weights->has_shadows();
    if (trainer->early_updates) {
      trainer->ensure_streams();
      trainer->optimizer->step_begin(lr);  // the layer hooks update as the backward finishes each layer
    }
    trainer->forward_backward(*inputs, *result);
    if (trainer->optimizer) {
      if (trainer->early_updates) {  // every unit was reduced, updated and gathered behind the backward
        const auto clip = trainer->optimizer->clip(*trainer->grads);  // the norm, reported; no clipping in this form
        trainer->optimizer->step_finish(*trainer->grads);
        result->grad_total_norm = clip.total_norm;
        result->clip_coefficient = clip.coefficient;
        result->optimizer_steps = trainer->optimizer->steps();
      } else {
        trainer->optimizer_step(lr, *result);
        trainer->gather_all_units();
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
    if (trainer->accumulate && trainer->comm && trainer->comm->world() > 1) trainer->reduce_accumulated();
    trainer->optimizer_step(lr, *result);
    trainer->gather_all_units();  // a sharded optimizer updated its slices: the parameters from their owners
    trainer->finish();
    return 0;
  } catch (const std::exception& e) {
    return fail(e.what());
  }
}

int frt_trainer_set_gradient_accumulation(frt_trainer* trainer, int on) {
  if (!trainer) return fail("trainer is null");
  try {
    trainer->make_current();
    trainer->accumulate = on != 0;
    trainer->accumulated = 0;
    trainer->sum_reduced = false;
    if (!trainer->accumulate) trainer->grad_sum.reset();
    return 0;
  } catch (const std::exception& e) {
    return fail(e.what());
  }
}

int frt_trainer_zero_gradients(frt_trainer* trainer) {
  if (!trainer) return fail("trainer is null");
  trainer->accumulated = 0;
  trainer->sum_reduced = false;
  return 0;
}

int frt_profile_enabled(void) { return flashrt_train::profile::enabled() ? 1 : 0; }

void frt_profile_reset(void) { flashrt_train::profile::reset(); }

void frt_profile_report(double per) {
  if (!flashrt_train::profile::enabled()) return;
  flashrt_train::profile::report(per > 0.0 ? per : 1.0);
  std::fflush(stdout);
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
      for (const auto& u : trainer->units) {  // this rank's slice of every unit (the same rule on every rank)
        const auto [lo, hi] = trainer->piece_of(u, rank);
        if (lo < hi) c.owned.emplace_back(lo, hi);
      }
      trainer->optimizer.reset();  // frees the replicated states first
      trainer->optimizer = std::make_unique<FlatAdamW>(*trainer->weights, c);
      trainer->sharded = true;
      frt_trainer* self = trainer;
      trainer->optimizer->set_norm_reducer([self](std::vector<double>& sq) {  // every rank's part of every parameter
        const size_t bytes = sq.size() * sizeof(double);
        if (self->norm_scratch.nbytes() < bytes) self->norm_scratch = DeviceBuffer(bytes);
        copy_host_to_device(self->norm_scratch.data(), sq.data(), bytes);
        self->comm->all_reduce_sum(self->norm_scratch.data(), sq.size(), DType::F64, compute_stream());
        copy_device_to_host(sq.data(), self->norm_scratch.data(), bytes);
      });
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
int frt_trainer_comm_rank(const frt_trainer* trainer) { return trainer && trainer->comm ? trainer->comm->rank() : 0; }

namespace {
const ParamView* param_at(const frt_trainer* trainer, int64_t index) {
  if (!trainer) return nullptr;
  const auto& params = trainer->weights->params();
  return index >= 0 && index < static_cast<int64_t>(params.size()) ? &params[static_cast<size_t>(index)] : nullptr;
}

// Bytes of a parameter to `dst` or from `src` (the other is null).
int copy_param_bytes(const frt_trainer* trainer, int64_t index, uint64_t offset, void* dst, const void* src, uint64_t nbytes) {
  const ParamView* p = param_at(trainer, index);
  if (!p) return fail("trainer and a parameter index in range are required");
  if (!dst && !src) return fail("a buffer is required");
  if (offset > p->nbytes || nbytes > p->nbytes - offset) return fail("byte range outside parameter " + p->name);
  try {
    trainer->make_current();
    char* data = static_cast<char*>(trainer->weights->device_ptr(*p)) + offset;
    if (src) {
      copy_bytes(data, src, nbytes);
      if (p->shadow && nbytes && offset + nbytes == p->nbytes) {
        trainer->weights->refresh_shadows();
        cuda_synchronize();
      }
    } else {
      copy_bytes(dst, data, nbytes);
    }
    return 0;
  } catch (const std::exception& e) {
    return fail(e.what());
  }
}

// Bytes of a parameter's optimizer state to `dst` or from `src` (the other is null).
int copy_state_bytes(const frt_trainer* trainer, int64_t index, int which, uint64_t offset, void* dst, const void* src, uint64_t nbytes) {
  const ParamView* p = param_at(trainer, index);
  if (!p) return fail("trainer and a parameter index in range are required");
  if (!dst && !src) return fail("a buffer is required");
  if (!trainer->optimizer) return fail("the trainer has no optimizer");
  try {
    const auto [lo, hi] = trainer->optimizer->state_held(*p);
    if (offset < lo || offset > hi || nbytes > hi - offset) {
      return fail("byte range outside the state this trainer holds of " + p->name + " (frt_trainer_state_range)");
    }
    if (nbytes == 0) return 0;
    void* data = trainer->optimizer->state_data(which, *p, offset);
    if (!data) return fail("no such optimizer state");
    trainer->make_current();
    if (src) {
      copy_bytes(data, src, nbytes);
    } else {
      copy_bytes(dst, data, nbytes);
    }
    return 0;
  } catch (const std::exception& e) {
    return fail(e.what());
  }
}
}  // namespace

int frt_trainer_read_param_bytes(const frt_trainer* trainer, int64_t index, uint64_t offset, void* dst, uint64_t nbytes) {
  if (!dst) return fail("dst is required");
  return copy_param_bytes(trainer, index, offset, dst, nullptr, nbytes);
}

int frt_trainer_write_param_bytes(frt_trainer* trainer, int64_t index, uint64_t offset, const void* src, uint64_t nbytes) {
  if (!src) return fail("src is required");
  return copy_param_bytes(trainer, index, offset, nullptr, src, nbytes);
}

size_t frt_trainer_state_bytes(const frt_trainer* trainer, int64_t index, int which) {
  const ParamView* p = param_at(trainer, index);
  if (!p || !trainer->optimizer || which < 0 || which > 2 || (which == 2 && !trainer->optimizer->has_master())) return 0;
  return trainer->optimizer->state_nbytes(*p);
}

int frt_trainer_state_range(const frt_trainer* trainer, int64_t index, uint64_t* begin, uint64_t* end) {
  const ParamView* p = param_at(trainer, index);
  if (!p || !begin || !end) return fail("trainer, a parameter index in range, begin and end are required");
  *begin = *end = 0;
  if (!trainer->optimizer) return 0;
  try {
    const auto [lo, hi] = trainer->optimizer->state_held(*p);
    *begin = lo;
    *end = hi;
    return 0;
  } catch (const std::exception& e) {
    return fail(e.what());
  }
}

int frt_trainer_read_state(const frt_trainer* trainer, int64_t index, int which, uint64_t offset, void* dst, uint64_t nbytes) {
  if (!dst) return fail("dst is required");
  return copy_state_bytes(trainer, index, which, offset, dst, nullptr, nbytes);
}

int frt_trainer_write_state(frt_trainer* trainer, int64_t index, int which, uint64_t offset, const void* src, uint64_t nbytes) {
  if (!src) return fail("src is required");
  return copy_state_bytes(trainer, index, which, offset, nullptr, src, nbytes);
}

int64_t frt_trainer_optimizer_steps(const frt_trainer* trainer) { return trainer && trainer->optimizer ? trainer->optimizer->steps() : 0; }

int frt_trainer_set_optimizer_steps(frt_trainer* trainer, int64_t steps) {
  if (!trainer || !trainer->optimizer) return fail("the trainer has no optimizer");
  if (steps < 0) return fail("the step count must not be negative");
  trainer->optimizer->set_steps(steps);
  return 0;
}

int frt_trainer_reset_optimizer_state(frt_trainer* trainer) {
  if (!trainer || !trainer->optimizer) return fail("the trainer has no optimizer");
  try {
    trainer->make_current();
    trainer->optimizer->reset_state();
    trainer->finish();
    return 0;
  } catch (const std::exception& e) {
    return fail(e.what());
  }
}

int frt_trainer_read_grad(const frt_trainer* trainer, int64_t index, void* dst_device, size_t nbytes) {
  if (!trainer || !dst_device) return fail("trainer and dst are required");
  const auto& params = trainer->weights->params();
  if (index < 0 || index >= static_cast<int64_t>(params.size())) return fail("parameter index out of range");
  const ParamView& p = params[static_cast<size_t>(index)];
  if (!p.in_graph) return fail("no gradient for out-of-graph parameter " + p.name);
  if (nbytes != p.nbytes) return fail("size mismatch for parameter " + p.name);
  try {
    trainer->make_current();
    copy_device_to_device(dst_device, static_cast<char*>(const_cast<frt_trainer*>(trainer)->current_grads().data()) + p.grad_offset, nbytes);
    trainer->finish();
    return 0;
  } catch (const std::exception& e) {
    return fail(e.what());
  }
}

int frt_policy_prefix(frt_trainer* trainer, const frt_policy_observation* obs) {
  if (!trainer || !obs) return fail("trainer and observation are required");
  try {
    trainer->make_current();
    if (obs->batch <= 0) throw std::runtime_error("batch must be positive");
    const int64_t B = obs->batch, T = trainer->model_config.text_tokens;
    StepInputs s;
    s.batch = B;
    for (int cam = 0; cam < trainer->model_config.cameras; ++cam) {
      if (!obs->images[cam]) throw std::runtime_error("images[" + std::to_string(cam) + "] is null");
      s.images[cam] = {const_cast<void*>(obs->images[cam]), {B, trainer->model_config.image_frames, 3, arch::kImage, arch::kImage}, DType::BF16};
    }
    if (!obs->lang_tokens || !obs->lang_masks) throw std::runtime_error("lang_tokens and lang_masks are required");
    s.lang_tokens = {const_cast<int64_t*>(obs->lang_tokens), {B, T}, DType::I64};
    s.lang_masks.assign(obs->lang_masks, obs->lang_masks + B * T);
    if (obs->image_masks) s.image_masks.assign(obs->image_masks, obs->image_masks + B * trainer->model_config.cameras);
    trainer->policy_release();
    trainer->policy_mark = trainer->arena->mark();
    try {
      if (trainer->policy_graph && trainer->prefix_graph && !profile::enabled()) {
        trainer->prefix_through_graph(s);
      } else {
        trainer->step->policy_prefix(s, trainer->policy);
      }
    } catch (...) {
      trainer->policy = PolicyState{};
      trainer->arena->release(trainer->policy_mark);
      throw;
    }
    trainer->policy_active = true;
    trainer->finish();
    return 0;
  } catch (const std::exception& e) {
    return fail(e.what());
  }
}

int frt_policy_prefix_given(frt_trainer* trainer, int64_t batch, const void* keys, const void* values, int64_t layer_stride,
                            const void* hidden, int64_t hidden_rows, const uint8_t* lang_masks, const uint8_t* image_masks) {
  if (!trainer || !keys || !values || !hidden || !lang_masks) return fail("trainer, keys, values, the hidden state and lang_masks are required");
  try {
    trainer->make_current();
    if (batch <= 0) throw std::runtime_error("batch must be positive");
    const int64_t T = trainer->model_config.text_tokens;
    std::vector<uint8_t> lang(lang_masks, lang_masks + batch * T), cams;
    if (image_masks) cams.assign(image_masks, image_masks + batch * trainer->model_config.cameras);
    trainer->policy_release();
    trainer->policy_mark = trainer->arena->mark();
    try {
      trainer->step->policy_prefix_given(batch, keys, values, layer_stride, hidden, hidden_rows, lang, cams, trainer->policy);
    } catch (...) {
      trainer->policy = PolicyState{};
      trainer->arena->release(trainer->policy_mark);
      throw;
    }
    trainer->policy_active = true;
    trainer->finish();
    return 0;
  } catch (const std::exception& e) {
    return fail(e.what());
  }
}

int frt_policy_velocity(frt_trainer* trainer, const float* x, const float* time, float* v) {
  if (!trainer || !x || !time || !v) return fail("trainer, x, time and v are required");
  try {
    trainer->make_current();
    if (!trainer->policy_active) throw std::runtime_error("no prefix: frt_policy_prefix first");
    const int64_t B = trainer->policy.batch, S = trainer->model_config.suffix_len;
    const int64_t A = trainer->weights->get("model.action_out_proj.weight").shape[0];
    const size_t mark = trainer->arena->mark();
    try {
      const DTensor te = trainer->schedule_embeddings(std::vector<float>(time, time + B), 1);
      const bool uniform = std::all_of(time, time + B, [&](float t) { return std::memcmp(&t, time, sizeof(float)) == 0; });
      trainer->schedule_velocity(te, trainer->schedule_conditions(te, 1, uniform), 0, {const_cast<float*>(x), {B, S, A}, DType::F32},
                                 {v, {B, S, A}, DType::F32});
    } catch (...) {
      trainer->arena->release(mark);
      throw;
    }
    trainer->arena->release(mark);
    trainer->finish();
    return 0;
  } catch (const std::exception& e) {
    return fail(e.what());
  }
}

int frt_policy_sample(frt_trainer* trainer, const float* noise, int steps, const float* sigma, const float* step_noise, float* actions,
                      float* trace_x, float* trace_v) {
  if (!trainer || !noise || !actions) return fail("trainer, noise and actions are required");
  try {
    trainer->make_current();
    if (!trainer->policy_active) throw std::runtime_error("no prefix: frt_policy_prefix first");
    if (steps <= 0) throw std::runtime_error("steps must be positive");
    if ((sigma == nullptr) != (step_noise == nullptr)) throw std::runtime_error("sigma and step_noise come together (both, or neither)");
    const int64_t B = trainer->policy.batch, S = trainer->model_config.suffix_len;
    const int64_t A = trainer->weights->get("model.action_out_proj.weight").shape[0], n = B * S * A, nbytes = n * static_cast<int64_t>(sizeof(float));
    for (int s = 0; sigma && s < steps; ++s) {
      if (!(sigma[s] >= 0.0f)) throw std::runtime_error("sigma must be non-negative");
    }
    if (trainer->policy_graph && !profile::enabled() &&
        trainer->sample_graph(noise, steps, sigma, step_noise, actions, trace_x, trace_v)) {
      trainer->finish();
      return 0;
    }
    if (actions != noise) kernels::copy_rows(actions, nbytes, noise, nbytes, nbytes, 1);
    trainer->sample_eager(steps, sigma, step_noise, actions, trace_x, trace_v);
    trainer->finish();
    return 0;
  } catch (const std::exception& e) {
    return fail(e.what());
  }
}

int frt_policy_sample_schedule(frt_trainer* trainer, const float* noise, int steps, const float* times, const float* a, const float* b,
                               const float* sigma, const float* step_noise, float* actions, float* trace_x, float* trace_v) {
  if (!trainer || !noise || !actions || !times || !a || !b) return fail("trainer, noise, actions, times, a and b are required");
  try {
    trainer->make_current();
    if (!trainer->policy_active) throw std::runtime_error("no prefix: frt_policy_prefix first");
    if (steps <= 0) throw std::runtime_error("steps must be positive");
    if ((sigma == nullptr) != (step_noise == nullptr)) throw std::runtime_error("sigma and step_noise come together (both, or neither)");
    const int64_t B = trainer->policy.batch, S = trainer->model_config.suffix_len;
    const int64_t A = trainer->weights->get("model.action_out_proj.weight").shape[0], n = B * S * A, nbytes = n * static_cast<int64_t>(sizeof(float));
    for (int s = 0; sigma && s < steps; ++s) {
      if (!(sigma[s] >= 0.0f)) throw std::runtime_error("sigma must be non-negative");
    }
    if (actions != noise) kernels::copy_rows(actions, nbytes, noise, nbytes, nbytes, 1);
    const size_t mark = trainer->arena->mark();
    try {
      const DTensor x{actions, {B, S, A}, DType::F32};
      const DTensor v{trainer->arena->alloc(static_cast<size_t>(nbytes)), {B, S, A}, DType::F32};
      std::vector<float> all_times(static_cast<size_t>(steps) * static_cast<size_t>(B));
      for (int s = 0; s < steps; ++s) std::fill_n(all_times.begin() + static_cast<int64_t>(s) * B, B, times[s]);
      const DTensor te = trainer->schedule_embeddings(all_times, steps);
      const PolicyConditions conditions = trainer->schedule_conditions(te, steps, true);
      for (int s = 0; s < steps; ++s) {
        trainer->schedule_velocity(te, conditions, s, x, v);
        if (trace_x) kernels::copy_rows(trace_x + static_cast<int64_t>(s) * n, nbytes, actions, nbytes, nbytes, 1);
        if (trace_v) kernels::copy_rows(trace_v + static_cast<int64_t>(s) * n, nbytes, v.data, nbytes, nbytes, 1);
        kernels::policy_step_affine_f32(actions, v.as<float>(), step_noise ? step_noise + static_cast<int64_t>(s) * n : nullptr, a[s], b[s],
                                        sigma ? sigma[s] : 0.0f, actions, n);
      }
    } catch (...) {
      trainer->arena->release(mark);
      throw;
    }
    trainer->arena->release(mark);
    trainer->finish();
    return 0;
  } catch (const std::exception& e) {
    return fail(e.what());
  }
}

int64_t frt_policy_feature_dim(const frt_trainer* trainer) { return trainer ? arch::kVlmDim : 0; }

int frt_policy_prefix_features(frt_trainer* trainer, float* out) {
  if (!trainer || !out) return fail("trainer and out are required");
  try {
    trainer->make_current();
    if (!trainer->policy_active || !trainer->policy.has_feature) {
      throw std::runtime_error("no prefix feature: frt_policy_prefix first (imported records carry none)");
    }
    const int64_t nbytes = static_cast<int64_t>(trainer->policy.feature.nbytes());
    kernels::copy_rows(out, nbytes, trainer->policy.feature.data, nbytes, nbytes, 1);
    trainer->finish();
    return 0;
  } catch (const std::exception& e) {
    return fail(e.what());
  }
}

int frt_policy_set_graph(frt_trainer* trainer, int on) {
  if (!trainer) return fail("trainer is required");
  try {
    trainer->make_current();
    trainer->finish();
    trainer->policy_graph = on != 0;
    if (!on) {
      trainer->sampler.reset();
      trainer->prefix.reset();
    }
    return 0;
  } catch (const std::exception& e) {
    return fail(e.what());
  }
}

int frt_policy_release(frt_trainer* trainer) {
  if (!trainer) return fail("trainer is required");
  try {
    trainer->make_current();
    trainer->finish();
    trainer->policy_release();
    return 0;
  } catch (const std::exception& e) {
    return fail(e.what());
  }
}

int64_t frt_policy_record_bytes(const frt_trainer* trainer) { return trainer ? trainer->step->policy_record_bytes() : 0; }

int frt_policy_export_prefix(frt_trainer* trainer, void* records) {
  if (!trainer || !records) return fail("trainer and records are required");
  try {
    trainer->make_current();
    if (!trainer->policy_active) throw std::runtime_error("no prefix: frt_policy_prefix first");
    trainer->step->policy_export(trainer->policy, records);
    trainer->finish();
    return 0;
  } catch (const std::exception& e) {
    return fail(e.what());
  }
}

namespace {
int policy_import(frt_trainer* trainer, int64_t batch, const void* records, const int64_t* rows) {
  try {
    trainer->make_current();
    trainer->policy_release();
    trainer->policy_mark = trainer->arena->mark();
    try {
      trainer->step->policy_import(batch, records, trainer->policy, rows);
    } catch (...) {
      trainer->policy = PolicyState{};
      trainer->arena->release(trainer->policy_mark);
      throw;
    }
    trainer->policy_active = true;
    trainer->finish();
    return 0;
  } catch (const std::exception& e) {
    return fail(e.what());
  }
}
}  // namespace

int frt_policy_import_prefix(frt_trainer* trainer, int64_t batch, const void* records) {
  if (!trainer || !records) return fail("trainer and records are required");
  return policy_import(trainer, batch, records, nullptr);
}

int frt_policy_import_rows(frt_trainer* trainer, int64_t batch, const void* records, const int64_t* rows) {
  if (!trainer || !records || !rows) return fail("trainer, records and rows are required");
  return policy_import(trainer, batch, records, rows);
}

int frt_policy_forward_kept(frt_trainer* trainer, const float* x, const float* time, float* v) {
  if (!trainer || !x || !time || !v) return fail("trainer, x, time and v are required");
  try {
    trainer->make_current();
    if (trainer->objective_name != "policy") throw std::runtime_error("frt_policy_forward_kept needs a trainer created with objective \"policy\"");
    if (!trainer->policy_active) throw std::runtime_error("no prefix: frt_policy_prefix or frt_policy_import_prefix first");
    trainer->drop_update();
    const int64_t B = trainer->policy.batch, S = trainer->model_config.suffix_len;
    const int64_t A = trainer->weights->get("model.action_out_proj.weight").shape[0];
    trainer->update_inputs = StepInputs{};
    trainer->update_inputs.batch = B;
    trainer->update_inputs.actions = {const_cast<float*>(x), {B, S, A}, DType::F32};
    trainer->update_inputs.time.assign(time, time + B);
    trainer->update_mark = trainer->arena->mark();
    trainer->update_state = StepState{};
    try {
      trainer->step->policy_velocity(trainer->policy, trainer->update_inputs.actions, trainer->update_inputs.time, {v, {B, S, A}, DType::F32},
                                     &trainer->update_state);
    } catch (...) {
      trainer->update_state = StepState{};
      trainer->arena->release(trainer->update_mark);
      throw;
    }
    trainer->update_open = true;
    trainer->finish();
    return 0;
  } catch (const std::exception& e) {
    return fail(e.what());
  }
}

int frt_policy_forward(frt_trainer* trainer, const frt_step_inputs* inputs, float* v) {
  if (!trainer || !inputs || !v) return fail("trainer, inputs and v are required");
  try {
    trainer->make_current();
    if (trainer->objective_name != "policy") throw std::runtime_error("frt_policy_forward needs a trainer created with objective \"policy\"");
    trainer->drop_update();  // a forward whose backward never came
    trainer->update_inputs = trainer->inputs(*inputs, false);
    if (trainer->update_inputs.time.empty()) throw std::runtime_error("the policy update needs the per-sample times");
    trainer->update_mark = trainer->arena->mark();
    trainer->update_state = StepState{};
    trainer->update_state.defer_loss_read = true;
    try {
      trainer->step->forward(trainer->update_inputs, trainer->update_state);
    } catch (...) {
      trainer->update_state = StepState{};
      trainer->arena->release(trainer->update_mark);
      throw;
    }
    trainer->update_open = true;
    const DTensor& pi = trainer->update_state.pi[0];
    if (pi.dtype == DType::F32) {
      kernels::copy_rows(v, static_cast<int64_t>(pi.nbytes()), pi.data, static_cast<int64_t>(pi.nbytes()), static_cast<int64_t>(pi.nbytes()), 1);
    } else {
      kernels::cast_bf16_to_f32(pi.as<uint16_t>(), v, pi.numel());
    }
    trainer->finish();
    return 0;
  } catch (const std::exception& e) {
    return fail(e.what());
  }
}

int frt_policy_backward(frt_trainer* trainer, const float* cotangent, frt_step_result* result) {
  if (!trainer || !cotangent || !result) return fail("trainer, cotangent and result are required");
  try {
    trainer->make_current();
    std::memset(result, 0, sizeof(*result));
    if (!trainer->update_open) throw std::runtime_error("no forward to go back through: frt_policy_forward first");
    trainer->update_inputs.cotangent = {const_cast<float*>(cotangent), trainer->update_state.pi[0].shape, DType::F32};
    try {
      trainer->step->backward(trainer->update_inputs, trainer->update_state, *trainer->grads);
    } catch (...) {
      trainer->drop_update();
      throw;
    }
    trainer->drop_update();
    trainer->unproduced.clear();
    for (const auto& name : trainer->step->unproduced_gradients()) trainer->unproduced += (trainer->unproduced.empty() ? "" : "\n") + name;
    if (trainer->reduces_each_backward()) trainer->finish_reduction();
    trainer->accumulate_backward();
    if (trainer->optimizer) result->optimizer_steps = trainer->optimizer->steps();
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

// ---- a loop without a tensor framework ----

int frt_device_alloc(frt_trainer* trainer, uint64_t nbytes, void** out) {
  if (!trainer || !out) return fail("trainer and out are required");
  try {
    trainer->make_current();
    void* p = nullptr;
    check_cuda(cudaMalloc(&p, std::max<uint64_t>(nbytes, 1)), "cudaMalloc");
    *out = p;
    return 0;
  } catch (const std::exception& e) {
    return fail(e.what());
  }
}

int frt_device_free(frt_trainer* trainer, void* memory) {
  if (!trainer) return fail("trainer is required");
  if (!memory) return 0;
  try {
    trainer->make_current();
    cuda_synchronize();  // nothing queued may still name the memory
    check_cuda(cudaFree(memory), "cudaFree");
    return 0;
  } catch (const std::exception& e) {
    return fail(e.what());
  }
}

int frt_host_alloc(uint64_t nbytes, void** out) {
  if (!out) return fail("out is required");
  try {
    void* p = nullptr;
    check_cuda(cudaMallocHost(&p, std::max<uint64_t>(nbytes, 1)), "cudaMallocHost");
    *out = p;
    return 0;
  } catch (const std::exception& e) {
    return fail(e.what());
  }
}

int frt_host_free(void* memory) {
  if (!memory) return 0;
  try {
    check_cuda(cudaFreeHost(memory), "cudaFreeHost");
    return 0;
  } catch (const std::exception& e) {
    return fail(e.what());
  }
}

int frt_trainer_arena(const frt_trainer* trainer, uint64_t* capacity, uint64_t* peak) {
  if (!trainer || !trainer->arena || !capacity || !peak) return fail("trainer, capacity and peak are required");
  *capacity = trainer->arena->capacity();
  *peak = trainer->arena->peak();
  return 0;
}

int frt_device_memory(frt_trainer* trainer, uint64_t* free_bytes, uint64_t* total_bytes) {
  if (!trainer || !free_bytes || !total_bytes) return fail("trainer, free_bytes and total_bytes are required");
  try {
    trainer->make_current();
    size_t free = 0, total = 0;
    check_cuda(cudaMemGetInfo(&free, &total), "cudaMemGetInfo");
    *free_bytes = free;
    *total_bytes = total;
    return 0;
  } catch (const std::exception& e) {
    return fail(e.what());
  }
}

int frt_copy(frt_trainer* trainer, void* dst, const void* src, uint64_t nbytes) {
  if (!trainer || !dst || !src) return fail("trainer, dst and src are required");
  try {
    trainer->make_current();
    if (nbytes) copy_bytes(dst, src, nbytes);
    return 0;
  } catch (const std::exception& e) {
    return fail(e.what());
  }
}

int frt_zero(frt_trainer* trainer, void* dst, uint64_t nbytes) {
  if (!trainer || !dst) return fail("trainer and dst are required");
  try {
    trainer->make_current();
    if (nbytes) kernels::zero_bytes(dst, static_cast<int64_t>(nbytes));
    trainer->finish();
    return 0;
  } catch (const std::exception& e) {
    return fail(e.what());
  }
}

int frt_gather_rows(frt_trainer* trainer, void* dst, const void* src, const int64_t* rows, int64_t n, uint64_t row_bytes) {
  if (!trainer || !dst || !src || !rows || n < 0) return fail("trainer, dst, src and rows are required");
  try {
    trainer->make_current();
    kernels::gather_rows(dst, src, rows, n, static_cast<int64_t>(row_bytes));
    trainer->finish();
    return 0;
  } catch (const std::exception& e) {
    return fail(e.what());
  }
}

int frt_gather_rows_split(frt_trainer* trainer, void* dst, const void* first, const void* second, int64_t split, const int64_t* rows, int64_t n,
                          uint64_t row_bytes) {
  if (!trainer || !dst || !first || !second || !rows || n < 0 || split < 0) return fail("trainer, dst, both parts and rows are required");
  try {
    trainer->make_current();
    kernels::gather_rows_split(dst, first, second, split, rows, n, static_cast<int64_t>(row_bytes));
    trainer->finish();
    return 0;
  } catch (const std::exception& e) {
    return fail(e.what());
  }
}

int frt_scatter_rows(frt_trainer* trainer, void* dst, const void* src, const int64_t* rows, int64_t n, uint64_t row_bytes) {
  if (!trainer || !dst || !src || !rows || n < 0) return fail("trainer, dst, src and rows are required");
  try {
    trainer->make_current();
    kernels::scatter_rows(dst, src, rows, n, static_cast<int64_t>(row_bytes));
    trainer->finish();
    return 0;
  } catch (const std::exception& e) {
    return fail(e.what());
  }
}

int frt_images_to_model(frt_trainer* trainer, const uint8_t* pixels, void* images, int64_t batch, int64_t height, int64_t width) {
  if (!trainer || !pixels || !images || batch < 0 || height <= 0 || width <= 0) return fail("trainer, pixels, images and a shape are required");
  try {
    trainer->make_current();
    kernels::images_u8_to_bf16(pixels, static_cast<uint16_t*>(images), batch, height, width);
    trainer->finish();
    return 0;
  } catch (const std::exception& e) {
    return fail(e.what());
  }
}

namespace {
// The chunk's shape and the scored part of it, checked.
struct Scored {
  int64_t all_horizon, all_dims;
};
Scored scored_part(const frt_trainer* trainer, int64_t n, int64_t horizon, int64_t dims) {
  const int64_t S = trainer->model_config.suffix_len, A = trainer->weights->get("model.action_out_proj.weight").shape[0];
  if (n < 0 || horizon <= 0 || horizon > S || dims <= 0 || dims > A) {
    throw std::runtime_error("the scored part must lie inside the chunk [" + std::to_string(S) + ", " + std::to_string(A) + "]");
  }
  return {S, A};
}
}  // namespace

int frt_flow_log_prob(frt_trainer* trainer, const float* v, const float* x, const float* x_next, const float* coef, const int64_t* rows, int64_t n,
                      int64_t horizon, int64_t dims, float* elements, float* log_prob) {
  if (!trainer || !v || !x || !x_next || !coef) return fail("trainer, v, x, x_next and coef are required");
  try {
    trainer->make_current();
    const Scored part = scored_part(trainer, n, horizon, dims);
    const int64_t width = horizon * dims;
    const size_t mark = trainer->arena->mark();
    try {
      float* scratch = static_cast<float*>(trainer->arena->alloc(static_cast<size_t>(std::max<int64_t>(n * width, 1)) * sizeof(float)));
      kernels::flow_log_prob_elements_f32(v, x, x_next, coef, rows, scratch, n, part.all_horizon, part.all_dims, horizon, dims);
      const int64_t nbytes = n * width * static_cast<int64_t>(sizeof(float));
      if (elements && nbytes) kernels::copy_rows(elements, nbytes, scratch, nbytes, nbytes, 1);
      if (log_prob) kernels::pairwise_row_sums_f32(scratch, log_prob, n, width);
    } catch (...) {
      trainer->arena->release(mark);
      throw;
    }
    trainer->arena->release(mark);
    trainer->finish();
    return 0;
  } catch (const std::exception& e) {
    return fail(e.what());
  }
}

int frt_flow_ppo_backward(frt_trainer* trainer, const float* v, const float* x, const float* x_next, const float* coef, const float* old_log_prob,
                          const float* advantage, const float* weight, const int64_t* rows, int64_t n, int64_t horizon, int64_t dims, float clip,
                          float scale, float* cotangent, float* stats) {
  if (!trainer || !v || !x || !x_next || !coef || !old_log_prob || !advantage || !weight || !cotangent) {
    return fail("trainer, v, x, x_next, coef, old_log_prob, advantage, weight and cotangent are required");
  }
  try {
    trainer->make_current();
    const Scored part = scored_part(trainer, n, horizon, dims);
    const int64_t width = horizon * dims;
    const size_t mark = trainer->arena->mark();
    try {
      const size_t rows_floats = static_cast<size_t>(std::max<int64_t>(n, 1));
      float* scratch = static_cast<float*>(trainer->arena->alloc(rows_floats * static_cast<size_t>(width) * sizeof(float)));
      float* log_prob = static_cast<float*>(trainer->arena->alloc(rows_floats * sizeof(float)));
      float* g_log_prob = static_cast<float*>(trainer->arena->alloc(rows_floats * sizeof(float)));
      float* own_stats = stats ? stats : static_cast<float*>(trainer->arena->alloc(rows_floats * 3 * sizeof(float)));
      kernels::flow_log_prob_elements_f32(v, x, x_next, coef, rows, scratch, n, part.all_horizon, part.all_dims, horizon, dims);
      kernels::pairwise_row_sums_f32(scratch, log_prob, n, width);
      // the bounds as the host's framework rounds them: 1 - clip and 1 + clip in double, then to fp32
      const float lo = static_cast<float>(1.0 - static_cast<double>(clip)), hi = static_cast<float>(1.0 + static_cast<double>(clip));
      kernels::ppo_surrogate_f32(log_prob, old_log_prob, advantage, weight, rows, lo, hi, scale, g_log_prob, own_stats, n);
      kernels::flow_log_prob_backward_f32(v, x, x_next, coef, rows, g_log_prob, cotangent, n, part.all_horizon, part.all_dims, horizon, dims);
    } catch (...) {
      trainer->arena->release(mark);
      throw;
    }
    trainer->arena->release(mark);
    trainer->finish();
    return 0;
  } catch (const std::exception& e) {
    return fail(e.what());
  }
}

struct frt_value_head {
  frt_trainer* trainer = nullptr;
  std::unique_ptr<rl::ValueHead> head;
};

int frt_value_head_create(frt_trainer* trainer, int64_t in_features, const int64_t* hidden, int hidden_layers, const float* init, double beta1,
                          double beta2, double eps, double weight_decay, double max_grad_norm, frt_value_head** out) {
  if (!trainer || !init || !out || hidden_layers < 0 || (hidden_layers > 0 && !hidden)) return fail("trainer, the widths, init and out are required");
  try {
    trainer->make_current();
    AdamWConfig config;
    config.beta1 = beta1;
    config.beta2 = beta2;
    config.eps = eps;
    config.weight_decay = weight_decay;
    config.max_grad_norm = max_grad_norm;
    auto h = std::make_unique<frt_value_head>();
    h->trainer = trainer;
    h->head = std::make_unique<rl::ValueHead>(in_features, std::vector<int64_t>(hidden, hidden + hidden_layers), init, config);
    *out = h.release();
    return 0;
  } catch (const std::exception& e) {
    return fail(e.what());
  }
}

void frt_value_head_destroy(frt_value_head* head) {
  if (!head) return;
  try {
    head->trainer->make_current();
    cuda_synchronize();
  } catch (...) {
  }
  delete head;
}

int frt_value_head_values(frt_value_head* head, const float* features, const int64_t* rows, int64_t n, float* values) {
  if (!head || !features || !values || n < 0) return fail("head, features and values are required");
  try {
    head->trainer->make_current();
    head->head->values(features, rows, n, values);
    head->trainer->finish();
    return 0;
  } catch (const std::exception& e) {
    return fail(e.what());
  }
}

int frt_value_head_backward(frt_value_head* head, const float* features, const float* old_values, const float* returns, const float* weight,
                            const int64_t* rows, int64_t n, float clip, float delta, float scale, float* stats) {
  if (!head || !features || !old_values || !returns || !weight || n < 0) return fail("head, features, old_values, returns and weight are required");
  try {
    frt_trainer* trainer = head->trainer;
    trainer->make_current();
    const size_t mark = trainer->arena->mark();
    try {
      float* own = stats ? stats : static_cast<float*>(trainer->arena->alloc(static_cast<size_t>(std::max<int64_t>(n, 1)) * sizeof(float)));
      head->head->backward(features, old_values, returns, weight, rows, n, clip, delta, scale, own);
    } catch (...) {
      trainer->arena->release(mark);
      throw;
    }
    trainer->arena->release(mark);
    trainer->finish();
    return 0;
  } catch (const std::exception& e) {
    return fail(e.what());
  }
}

int frt_value_head_zero_gradients(frt_value_head* head) {
  if (!head) return fail("head is required");
  head->head->zero_gradients();
  return 0;
}

int frt_value_head_step(frt_value_head* head, double lr, float* grad_norm) {
  if (!head) return fail("head is required");
  try {
    head->trainer->make_current();
    const float norm = head->head->step(lr);
    if (grad_norm) *grad_norm = norm;
    head->trainer->finish();
    return 0;
  } catch (const std::exception& e) {
    return fail(e.what());
  }
}

int64_t frt_value_head_tensors(const frt_value_head* head) { return head ? head->head->tensors() : 0; }

int64_t frt_value_head_tensor_floats(const frt_value_head* head, int64_t tensor) {
  try {
    return head ? head->head->tensor_floats(tensor) : 0;
  } catch (const std::exception& e) {
    fail(e.what());
    return 0;
  }
}

int frt_value_head_read(const frt_value_head* head, int which, int64_t tensor, void* dst) {
  if (!head || !dst) return fail("head and dst are required");
  try {
    head->trainer->make_current();
    head->head->read(which, tensor, dst);
    return 0;
  } catch (const std::exception& e) {
    return fail(e.what());
  }
}

int frt_value_head_write(frt_value_head* head, int which, int64_t tensor, const void* src) {
  if (!head || !src) return fail("head and src are required");
  try {
    head->trainer->make_current();
    head->head->write(which, tensor, src);
    return 0;
  } catch (const std::exception& e) {
    return fail(e.what());
  }
}

int64_t frt_value_head_steps(const frt_value_head* head) { return head ? head->head->steps() : 0; }

int frt_value_head_set_steps(frt_value_head* head, int64_t steps) {
  if (!head || steps < 0) return fail("head and a step count are required");
  head->head->set_steps(steps);
  return 0;
}

}  // extern "C"
