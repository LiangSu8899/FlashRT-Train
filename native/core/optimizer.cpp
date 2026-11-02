#include "core/optimizer.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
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

char* byte_at(const DeviceBuffer& buffer, size_t offset) { return static_cast<char*>(buffer.data()) + offset; }

float round_bf16(double value) { return bf16_to_f32(f32_to_bf16(static_cast<float>(value))); }

// A double as the given dtype holds it (what a torch tensor of that dtype stores).
float round_to(DType dtype, double value) { return dtype == DType::BF16 ? round_bf16(value) : static_cast<float>(value); }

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

int FlatAdamW::plan_index(DType dtype) {
  if (dtype == DType::BF16) return 0;
  if (dtype == DType::F32) return 1;
  throw std::runtime_error("FlatAdamW: parameters must be bf16 or f32");
}

FlatAdamW::FlatAdamW(ModelWeights& weights, const AdamWConfig& config)
    : weights_(weights), config_(config), exp_avg_(weights.grad_total_bytes()), exp_avg_sq_(weights.grad_total_bytes()) {
  zero_device(exp_avg_.data(), exp_avg_.nbytes());
  zero_device(exp_avg_sq_.data(), exp_avg_sq_.nbytes());
  const ParamView& first = weights_.params().front();
  param_base_ = static_cast<char*>(weights_.device_ptr(first)) - first.offset;

  // AdamW launches: maximal runs of consecutive in-graph parameters of one dtype (params() is in layout order).
  // Alignment padding inside a run is zero in grads and states and never read as a parameter.
  bool open = false;
  bool has_bf16 = false, has_f32 = false;
  for (const auto& p : weights_.params()) {
    if (!p.in_graph) {
      open = false;
      continue;
    }
    plan_index(p.dtype);
    (p.dtype == DType::BF16 ? has_bf16 : has_f32) = true;
    if (config_.impl == AdamWImpl::kFusedBf16 && p.dtype != DType::BF16) {
      throw std::runtime_error("FlatAdamW: the fused bf16 implementation needs bf16 parameters (" + p.name + " is " + dtype_name(p.dtype) + ")");
    }
    if (!open || update_ranges_.back().dtype != p.dtype) update_ranges_.push_back({p.dtype, p.offset, p.grad_offset, 0});
    update_ranges_.back().nbytes = p.offset + p.nbytes - update_ranges_.back().param_offset;
    open = true;
  }
  // torch.stack of the per-tensor norms promotes to f32 when dtypes mix.
  stack_dtype_ = has_bf16 && has_f32 ? DType::F32 : has_f32 ? DType::F32 : DType::BF16;

  std::array<std::vector<int64_t>, 2> begin, end, group_first, group_last;
  for (const auto& p : weights_.params()) {
    if (!p.in_graph) continue;
    const int k = plan_index(p.dtype);
    const int64_t elem = static_cast<int64_t>(dtype_size(p.dtype));
    const int64_t start = static_cast<int64_t>(p.grad_offset) / elem, n = static_cast<int64_t>(p.nbytes) / elem;
    const int64_t first_task = static_cast<int64_t>(begin[k].size());
    for (int64_t s = 0; s < n; s += kNormChunk) {
      begin[k].push_back(start + s);
      end[k].push_back(start + std::min(n, s + kNormChunk));
    }
    const int64_t last_task = static_cast<int64_t>(begin[k].size());
    ParamNorm pn{p.dtype, static_cast<int64_t>(group_first[k].size()), 0};
    for (int64_t g = first_task; g < last_task; g += kNormGroup) {
      group_first[k].push_back(g);
      group_last[k].push_back(std::min(last_task, g + kNormGroup));
    }
    pn.group_last = static_cast<int64_t>(group_first[k].size());
    param_norms_.push_back(pn);
  }
  for (int k = 0; k < 2; ++k) {
    NormPlan& plan = norm_plans_[k];
    plan.tasks = static_cast<int64_t>(begin[k].size());
    plan.groups = static_cast<int64_t>(group_first[k].size());
    if (plan.tasks == 0) continue;
    plan.task_begin = upload(begin[k]);
    plan.task_end = upload(end[k]);
    plan.group_first = upload(group_first[k]);
    plan.group_last = upload(group_last[k]);
    plan.task_sums = DeviceBuffer(static_cast<size_t>(plan.tasks) * sizeof(double));
    plan.group_sums = DeviceBuffer(static_cast<size_t>(plan.groups) * sizeof(double));
  }
}

FlatAdamW::ClipResult FlatAdamW::clip(const DeviceBuffer& grads) {
  NvtxRange range("optimizer.clip");
  ClipResult result;
  std::array<std::vector<double>, 2> groups;
  for (int k = 0; k < 2; ++k) {
    const NormPlan& plan = norm_plans_[k];
    if (plan.tasks == 0) continue;
    if (k == 0) {
      kernels::range_sum_squares_bf16(static_cast<const uint16_t*>(grads.data()), plan.task_begin.as_int64(), plan.task_end.as_int64(),
                                      static_cast<double*>(plan.task_sums.data()), plan.tasks);
    } else {
      kernels::range_sum_squares_f32(static_cast<const float*>(grads.data()), plan.task_begin.as_int64(), plan.task_end.as_int64(),
                                     static_cast<double*>(plan.task_sums.data()), plan.tasks);
    }
    kernels::range_sum_f64(static_cast<const double*>(plan.task_sums.data()), plan.group_first.as_int64(), plan.group_last.as_int64(),
                           static_cast<double*>(plan.group_sums.data()), plan.groups);
    groups[k].resize(plan.groups);
    copy_device_to_host(groups[k].data(), plan.group_sums.data(), groups[k].size() * sizeof(double));
  }
  // _foreach_norm returns each tensor's norm in the tensor's dtype; vector_norm over the stacked norms accumulates in
  // fp32 and returns the stack's dtype. The accumulation runs in double here and rounds once (torch's fp32 reduction
  // order is not reproduced; the difference is below the dtype's resolution for bf16 and ~1 ulp for f32).
  double sum_of_rounded_norms_sq = 0.0, sum_sq_fp64 = 0.0;
  for (const ParamNorm& pn : param_norms_) {
    const std::vector<double>& g = groups[plan_index(pn.dtype)];
    double sq = 0.0;
    for (int64_t i = pn.group_first; i < pn.group_last; ++i) sq += g[i];
    sum_sq_fp64 += sq;
    const float norm = round_to(pn.dtype, std::sqrt(sq));
    sum_of_rounded_norms_sq += static_cast<double>(norm) * norm;
  }
  result.total_norm_fp64 = std::sqrt(sum_sq_fp64);
  result.total_norm = round_to(stack_dtype_, std::sqrt(sum_of_rounded_norms_sq));
  // max_norm / (total + 1e-6) on a tensor of the stack's dtype (the python floats enter as fp32), then clamp(max=1).
  const float denominator = round_to(stack_dtype_, static_cast<double>(result.total_norm) + static_cast<double>(static_cast<float>(1e-6)));
  const float coefficient = round_to(stack_dtype_, static_cast<double>(static_cast<float>(config_.max_grad_norm)) / static_cast<double>(denominator));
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
    const int64_t n = static_cast<int64_t>(r.nbytes / dtype_size(r.dtype));
    if (config_.impl == AdamWImpl::kFusedBf16) {
      kernels::adamw_step_bf16(static_cast<uint16_t*>(static_cast<void*>(param_base_ + r.param_offset)),
                               static_cast<const uint16_t*>(static_cast<void*>(byte_at(grads, r.grad_offset))),
                               static_cast<uint16_t*>(static_cast<void*>(byte_at(exp_avg_, r.grad_offset))),
                               static_cast<uint16_t*>(static_cast<void*>(byte_at(exp_avg_sq_, r.grad_offset))), n, pending_grad_scale_, lr,
                               config_.beta1, config_.beta2, config_.eps, config_.weight_decay, bias_correction1, bias_correction2_sqrt);
    } else {
      kernels::adamw_step_foreach(r.dtype, param_base_ + r.param_offset, byte_at(grads, r.grad_offset), byte_at(exp_avg_, r.grad_offset),
                                  byte_at(exp_avg_sq_, r.grad_offset), n, pending_grad_scale_, lr, config_.beta1, config_.beta2, config_.eps,
                                  config_.weight_decay, step_);
    }
  }
  pending_grad_scale_ = 1.0f;
  weights_.refresh_shadows();  // the bf16 operand copies follow the updated fp32 masters (no-op without shadows)
  cuda_synchronize();
}

}  // namespace flashrt_train
