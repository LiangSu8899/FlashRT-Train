#pragma once

#include <array>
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
  kForeach,    // the default (foreach=True on CUDA): every list op rounds to the parameter dtype; bf16 or f32 parameters
  kFusedBf16,  // fused=True on bf16 parameters: one fp32 pass per element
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
  double max_grad_norm = 1.0;
  AdamWImpl impl = AdamWImpl::kForeach;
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

  int64_t steps() const { return step_; }
  // Optimizer states in the gradient layout (ParamView::grad_offset, ModelWeights::grad_total_bytes), each parameter's
  // state in the parameter's dtype.
  const DeviceBuffer& exp_avg() const { return exp_avg_; }
  const DeviceBuffer& exp_avg_sq() const { return exp_avg_sq_; }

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
  int64_t step_ = 0;
  float pending_grad_scale_ = 1.0f;
  char* param_base_ = nullptr;
  std::vector<UpdateRange> update_ranges_;
  std::array<NormPlan, 2> norm_plans_;  // bf16, f32
  std::vector<ParamNorm> param_norms_;
  DType stack_dtype_ = DType::BF16;  // dtype of the stacked per-tensor norms (the total norm's)
};

}  // namespace flashrt_train
