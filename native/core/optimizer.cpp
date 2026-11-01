#include "core/optimizer.h"

#include <algorithm>
#include <cmath>
#include <vector>

#include "kernels/kernels.h"
#include "core/profile.h"
#include "core/tensor.h"

namespace flashrt_train {
namespace {

// Squares accumulate on the device over tasks of kNormChunk elements (never crossing a parameter), task sums over
// groups of kNormGroup tasks; only the group sums are downloaded.
constexpr int64_t kNormChunk = 1 << 12;
constexpr int64_t kNormGroup = 256;

uint16_t* bf16_at(const DeviceBuffer& buffer, size_t offset) {
  return static_cast<uint16_t*>(static_cast<void*>(static_cast<char*>(buffer.data()) + offset));
}

float round_bf16(double value) { return bf16_to_f32(f32_to_bf16(static_cast<float>(value))); }

DeviceBuffer upload(const std::vector<int64_t>& host) {
  DeviceBuffer buffer(std::max<size_t>(host.size(), 1) * sizeof(int64_t));
  copy_host_to_device(buffer.data(), host.data(), host.size() * sizeof(int64_t));
  return buffer;
}

}  // namespace

double lr_at(const AdamWConfig& c, int64_t step) {
  double factor;
  if (step < c.warmup_steps) {
    if (step <= 0) {
      factor = 1.0 / static_cast<double>(c.warmup_steps + 1);
    } else {
      const double frac = 1.0 - static_cast<double>(step) / static_cast<double>(c.warmup_steps);
      factor = (1.0 / static_cast<double>(c.warmup_steps + 1) - 1.0) * frac + 1.0;
    }
  } else {
    const double s = static_cast<double>(std::min(step, c.decay_steps));
    const double cosine = 0.5 * (1.0 + std::cos(M_PI * s / static_cast<double>(c.decay_steps)));
    const double alpha = c.decay_lr / c.lr;
    factor = (1.0 - alpha) * cosine + alpha;
  }
  return c.lr * factor;
}

FlatAdamW::FlatAdamW(ModelWeights& weights, const AdamWConfig& config)
    : weights_(weights), config_(config), exp_avg_(weights.grad_total_bytes()), exp_avg_sq_(weights.grad_total_bytes()) {
  zero_device(exp_avg_.data(), exp_avg_.nbytes());
  zero_device(exp_avg_sq_.data(), exp_avg_sq_.nbytes());
  const ParamView& first = weights_.params().front();
  param_base_ = static_cast<char*>(weights_.device_ptr(first)) - first.offset;

  // AdamW launches: maximal runs of consecutive in-graph parameters (params() is in layout order). Alignment padding
  // inside a run is zero in grads and states and never read as a parameter.
  bool open = false;
  for (const auto& p : weights_.params()) {
    if (!p.in_graph) {
      open = false;
      continue;
    }
    if (!open) update_ranges_.push_back({p.offset, p.grad_offset, 0});
    update_ranges_.back().nbytes = p.offset + p.nbytes - update_ranges_.back().param_offset;
    open = true;
  }

  std::vector<int64_t> begin, end, group_first, group_last;
  for (const auto& p : weights_.params()) {
    if (!p.in_graph) continue;
    const int64_t start = static_cast<int64_t>(p.grad_offset / 2), n = static_cast<int64_t>(p.nbytes / 2);
    const int64_t first_task = static_cast<int64_t>(begin.size());
    for (int64_t s = 0; s < n; s += kNormChunk) {
      begin.push_back(start + s);
      end.push_back(start + std::min(n, s + kNormChunk));
    }
    const int64_t last_task = static_cast<int64_t>(begin.size());
    param_group_first_.push_back(static_cast<int64_t>(group_first.size()));
    for (int64_t g = first_task; g < last_task; g += kNormGroup) {
      group_first.push_back(g);
      group_last.push_back(std::min(last_task, g + kNormGroup));
    }
    param_group_last_.push_back(static_cast<int64_t>(group_first.size()));
  }
  norm_tasks_ = static_cast<int64_t>(begin.size());
  norm_groups_ = static_cast<int64_t>(group_first.size());
  task_begin_ = upload(begin);
  task_end_ = upload(end);
  group_first_ = upload(group_first);
  group_last_ = upload(group_last);
  task_sums_ = DeviceBuffer(static_cast<size_t>(norm_tasks_) * sizeof(double));
  group_sums_ = DeviceBuffer(static_cast<size_t>(norm_groups_) * sizeof(double));
}

FlatAdamW::ClipResult FlatAdamW::clip(const DeviceBuffer& grads) {
  NvtxRange range("optimizer.clip");
  ClipResult result;
  kernels::range_sum_squares_bf16(static_cast<const uint16_t*>(grads.data()), task_begin_.as_int64(), task_end_.as_int64(),
                                  static_cast<double*>(task_sums_.data()), norm_tasks_);
  kernels::range_sum_f64(static_cast<const double*>(task_sums_.data()), group_first_.as_int64(), group_last_.as_int64(),
                         static_cast<double*>(group_sums_.data()), norm_groups_);
  std::vector<double> groups(norm_groups_);
  copy_device_to_host(groups.data(), group_sums_.data(), groups.size() * sizeof(double));
  double sum_of_rounded_norms_sq = 0.0, sum_sq_fp64 = 0.0;
  for (size_t k = 0; k < param_group_first_.size(); ++k) {
    double sq = 0.0;
    for (int64_t g = param_group_first_[k]; g < param_group_last_[k]; ++g) sq += groups[g];
    sum_sq_fp64 += sq;
    // _foreach_norm returns norms in the gradient dtype (bf16).
    const float norm_bf16 = round_bf16(std::sqrt(sq));
    sum_of_rounded_norms_sq += static_cast<double>(norm_bf16) * norm_bf16;
  }
  result.total_norm_fp64 = std::sqrt(sum_sq_fp64);
  result.total_norm = round_bf16(std::sqrt(sum_of_rounded_norms_sq));
  // max_norm / (total + 1e-6) evaluated on a bf16 tensor, then clamp(max=1).
  const float denominator = round_bf16(static_cast<double>(result.total_norm) + 1e-6);
  const float coefficient = round_bf16(config_.max_grad_norm / static_cast<double>(denominator));
  result.coefficient = std::min(coefficient, 1.0f);
  pending_grad_scale_ = result.coefficient;
  return result;
}

void FlatAdamW::step(DeviceBuffer& grads, double lr) {
  NvtxRange range("optimizer.adamw");
  ++step_;
  const double bias_correction1 = 1.0 - std::pow(config_.beta1, static_cast<double>(step_));
  const double bias_correction2_sqrt = std::sqrt(1.0 - std::pow(config_.beta2, static_cast<double>(step_)));
  for (const UpdateRange& r : update_ranges_) {
    kernels::adamw_step_bf16(static_cast<uint16_t*>(static_cast<void*>(param_base_ + r.param_offset)), bf16_at(grads, r.grad_offset),
                             bf16_at(exp_avg_, r.grad_offset), bf16_at(exp_avg_sq_, r.grad_offset), static_cast<int64_t>(r.nbytes / 2),
                             pending_grad_scale_, lr, config_.beta1, config_.beta2, config_.eps, config_.weight_decay, bias_correction1,
                             bias_correction2_sqrt);
  }
  pending_grad_scale_ = 1.0f;
  cuda_synchronize();
}

}  // namespace flashrt_train
