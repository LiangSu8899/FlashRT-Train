#pragma once

#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

#include "core/cuda_buffer.h"
#include "core/weights.h"

namespace flashrt_train {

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
};

// Cosine decay with linear warmup (LambdaLR factor times the peak lr) for a 0-based step; the schedule the tests use. In
// a host, the learning rate of each step comes from the host.
double lr_at(const AdamWConfig& config, int64_t step);

// Gradient clipping + fused AdamW over the flat parameter layout, reproducing the eager step's bf16 semantics:
// torch.nn.utils.clip_grad_norm_ (foreach, norms in the gradient dtype) and torch.optim.AdamW(fused=True) on bf16
// parameters. Parameters outside the training graph (grad None in PyTorch) are skipped.
class FlatAdamW {
 public:
  FlatAdamW(ModelWeights& weights, const AdamWConfig& config);

  struct ClipResult {
    float total_norm = 0.0f;     // as torch reports it (bf16)
    double total_norm_fp64 = 0.0;
    float coefficient = 1.0f;    // bf16 clamp(max_norm / (total + 1e-6), max=1)
  };
  // Computes the clip coefficient. The grads are not modified: the next step() applies the coefficient inside the
  // update, which is identical to scaling the bf16 grads in place first and saves a pass over them.
  ClipResult clip(const DeviceBuffer& grads);
  // One optimizer step with the given learning rate (applying and then clearing any pending clip coefficient);
  // increments the step count first (torch semantics).
  void step(DeviceBuffer& grads, double lr);

  int64_t steps() const { return step_; }
  // Optimizer states in the gradient layout (ParamView::grad_offset, ModelWeights::grad_total_bytes).
  const DeviceBuffer& exp_avg() const { return exp_avg_; }
  const DeviceBuffer& exp_avg_sq() const { return exp_avg_sq_; }

 private:
  // A maximal run of consecutive in-graph parameters: one AdamW launch. Spacing inside the run is the same in the
  // parameter and gradient layouts.
  struct UpdateRange {
    size_t param_offset, grad_offset, nbytes;
  };

  ModelWeights& weights_;
  AdamWConfig config_;
  DeviceBuffer exp_avg_, exp_avg_sq_;
  int64_t step_ = 0;
  float pending_grad_scale_ = 1.0f;
  char* param_base_ = nullptr;
  std::vector<UpdateRange> update_ranges_;
  // Norm reduction plan: element tasks (never crossing a parameter), groups of tasks, and each in-graph parameter's
  // slice of groups (host side).
  int64_t norm_tasks_ = 0, norm_groups_ = 0;
  DeviceBuffer task_begin_, task_end_, group_first_, group_last_, task_sums_, group_sums_;
  std::vector<int64_t> param_group_first_, param_group_last_;
};

}  // namespace flashrt_train
