#pragma once

#include <array>
#include <functional>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

#include "core/cuda_buffer.h"
#include "core/tensor.h"
#include "core/weights.h"

namespace flashrt_train {

// Which torch.optim.AdamW implementation the host runs; the two round differently and are reproduced separately.
enum class AdamWImpl {
  kForeach,          // the default (foreach=True on CUDA): every list op rounds to the parameter dtype; bf16 or f32 parameters
  kFusedBf16,        // fused=True on bf16 parameters: one fp32 pass per element
  kFusedFp32Master,  // DeepSpeed ZeRO over a bf16 model: fp32 master copies and fp32 moments updated by fused=True AdamW,
                     // the bf16 gradients widened, the parameters rewritten as the rounded masters
};

struct AdamWConfig {
  double lr = 2.5e-5;
  double beta1 = 0.9;
  double beta2 = 0.95;
  double eps = 1e-8;
  double weight_decay = 1e-10;
  int64_t warmup_steps = 1000;
  int64_t decay_steps = 30000;
  double decay_lr = 2.5e-6;
  double max_grad_norm = 1.0;  // <= 0: no clipping (the norm is still computed and reported)
  AdamWImpl impl = AdamWImpl::kForeach;
  // ZeRO-style sharding: this optimizer holds the states of, and updates, the `shard`-th of `shards` equal slices of the
  // gradient layout (the host gathers the other ranks' updated parameters). 1 / 0: everything.
  int shards = 1, shard = 0;
  // Explicit ownership instead: sorted, disjoint gradient-layout byte ranges this optimizer holds and updates (a host
  // that reduce-scatters each layer's gradient owns one slice of every layer). Empty: the shards/shard rule.
  std::vector<std::pair<size_t, size_t>> owned;
};

// Cosine decay with linear warmup (LambdaLR factor times the peak lr) for a 0-based step; the schedule the tests use. In
// a host, the learning rate of each step comes from the host.
double lr_at(const AdamWConfig& config, int64_t step);

// Gradient clipping + AdamW over the flat parameter layout, reproducing torch.nn.utils.clip_grad_norm_ (foreach: one
// norm per tensor in its dtype, the total over the stacked norms in their common dtype, f32 when they mix) and
// torch.optim.AdamW in the host's implementation (AdamWConfig::impl) on parameters of mixed dtype (each in its own).
// Parameters outside the training graph (grad None in PyTorch) are skipped.
class FlatAdamW {
 public:
  FlatAdamW(ModelWeights& weights, const AdamWConfig& config);

  struct ClipResult {
    float total_norm = 0.0f;     // as torch reports it (in the stacked norms' dtype)
    double total_norm_fp64 = 0.0;
    float coefficient = 1.0f;    // clamp(max_norm / (total + 1e-6), max=1) in that dtype
  };
  // Computes the clip coefficient. The grads are not modified: the next step() applies the coefficient inside the
  // update, which is identical to scaling the grads in place first and saves a pass over them.
  ClipResult clip(const DeviceBuffer& grads);
  // One optimizer step with the given learning rate (applying and then clearing any pending clip coefficient);
  // increments the step count first (torch semantics).
  void step(DeviceBuffer& grads, double lr);
  // The same step in pieces, so a host can update a parameter range as soon as its gradient is final (overlapping the
  // update with the rest of the backward): step_begin (the count and the learning rate), update_bytes for gradient
  // byte ranges [begin, end) of the layout (each once), step_finish for whatever was not updated. The clip coefficient
  // is applied by every piece, so with clipping the host must call clip() before the first piece.
  void step_begin(double lr);
  void update_bytes(DeviceBuffer& grads, size_t begin, size_t end);
  void step_finish(DeviceBuffer& grads);

  int64_t steps() const { return step_; }
  // For a checkpoint that resumes exactly: the step count (the next step's bias correction follows from it) and, per
  // parameter, its states (0 exp_avg, 1 exp_avg_sq, 2 the fp32 master copy, which exists under kFusedFp32Master only).
  // A state has state_nbytes(p) bytes, and this optimizer holds the bytes state_held(p) of each: all of them, the part
  // inside its owned ranges when a boundary cuts the parameter, or none. state_data points at one held byte of a
  // state (the held bytes are contiguous from there), null where there is none.
  void set_steps(int64_t steps) { step_ = steps; }
  size_t state_nbytes(const ParamView& p) const { return p.in_graph ? p.nbytes * state_factor(p.dtype) : 0; }
  std::pair<size_t, size_t> state_held(const ParamView& p) const;
  void* state_data(int which, const ParamView& p, size_t offset);
  // A new optimizer's state over the parameters as they are now: zero moments, step count 0, the fp32 masters widened
  // from the parameters. Between steps.
  void reset_state();
  // Optimizer states in the state layout: the owned gradient bytes in order, each parameter's state in state_dtype()
  // (the parameter's dtype, or fp32 for every parameter under kFusedFp32Master, where a bf16 parameter's state takes
  // twice its gradient bytes and an fp32 parameter's the same). state_offset() gives a parameter's byte offset.
  const DeviceBuffer& exp_avg() const { return exp_avg_; }
  const DeviceBuffer& exp_avg_sq() const { return exp_avg_sq_; }
  DType state_dtype(DType param_dtype) const { return config_.impl == AdamWImpl::kFusedFp32Master ? DType::F32 : param_dtype; }
  // Byte offset of a parameter's state in exp_avg() / exp_avg_sq() / master(); only for parameters this shard owns.
  size_t state_offset(const ParamView& p) const { return state_byte(p.grad_offset); }
  // Whether this shard holds the whole parameter (a parameter crossing a shard boundary is owned by no single shard).
  bool owns(const ParamView& p) const;
  // The gradient-layout byte ranges this optimizer holds and updates (one, with the shards/shard rule).
  const std::vector<std::pair<size_t, size_t>>& owned() const { return owned_; }
  size_t shard_begin() const { return owned_.front().first; }
  size_t shard_end() const { return owned_.back().second; }
  // clip() sums the gradient squares of the owned bytes only; a sharded host sets this to sum the per-parameter sums
  // over the ranks (in place, one double per in-graph parameter) before the norms are formed.
  void set_norm_reducer(std::function<void(std::vector<double>&)> reducer) { norm_reducer_ = std::move(reducer); }
  // The fp32 master copies (kFusedFp32Master only; same layout as the states), empty otherwise. An fp32 parameter is
  // its own master and is updated in place; its slot here holds an equal copy.
  const DeviceBuffer& master() const { return master_; }
  bool has_master() const { return master_.nbytes() > 0; }

 private:
  // A maximal run of consecutive in-graph parameters of one dtype: one AdamW launch. Spacing inside the run is the same
  // in the parameter and gradient layouts.
  struct UpdateRange {
    DType dtype;
    size_t param_offset, grad_offset, nbytes;
  };
  // Norm reduction plan of one dtype: element tasks (never crossing a parameter), groups of tasks; only the group sums
  // are downloaded.
  struct NormPlan {
    int64_t tasks = 0, groups = 0;
    DeviceBuffer task_begin, task_end, group_first, group_last, task_sums, group_sums;
  };
  // Each in-graph parameter's slice of groups in its dtype's plan (host side).
  struct ParamNorm {
    DType dtype;
    int64_t group_first, group_last;
  };
  static int plan_index(DType dtype);

  ModelWeights& weights_;
  AdamWConfig config_;
  DeviceBuffer exp_avg_, exp_avg_sq_;
  DeviceBuffer master_;  // kFusedFp32Master
  std::vector<std::pair<size_t, size_t>> owned_;  // gradient-layout bytes this optimizer owns, sorted and disjoint
  // The state layout: one segment per (owned range x in-graph parameter) overlap, in gradient order; a segment's state
  // bytes are its gradient bytes times the parameter's state factor (2 for a bf16 parameter under kFusedFp32Master, 1
  // otherwise), so a parameter split by a shard boundary has two segments and any sub-range maps linearly.
  struct StateSegment {
    size_t grad_lo, grad_hi, state_lo, factor;
  };
  std::vector<StateSegment> segments_;
  size_t state_bytes_ = 0;
  // Byte offset in exp_avg() / exp_avg_sq() / master() of a gradient byte this optimizer owns.
  size_t state_byte(size_t grad_offset) const;
  void fill_masters();  // the owned parameters, widened to fp32
  std::function<void(std::vector<double>&)> norm_reducer_;
  size_t state_factor(DType param_dtype) const { return config_.impl == AdamWImpl::kFusedFp32Master && param_dtype == DType::BF16 ? 2 : 1; }
  int64_t step_ = 0;
  float pending_grad_scale_ = 1.0f;
  double lr_ = 0.0, bias_correction1_ = 1.0, bias_correction2_sqrt_ = 1.0;  // of the step in progress
  std::vector<std::pair<size_t, size_t>> updated_;  // gradient byte ranges already updated this step
  void update_range(DeviceBuffer& grads, size_t param_offset, size_t grad_offset, size_t nbytes, DType dtype);
  char* param_base_ = nullptr;
  std::vector<UpdateRange> update_ranges_;
  std::array<NormPlan, 2> norm_plans_;  // bf16, f32
  std::vector<ParamNorm> param_norms_;
  DType stack_dtype_ = DType::BF16;  // dtype of the stacked per-tensor norms (the total norm's)
};

}  // namespace flashrt_train
