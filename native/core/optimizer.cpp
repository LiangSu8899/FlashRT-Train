#include "core/optimizer.h"

#include <algorithm>
#include <limits>
#include <cmath>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <vector>

#include "core/cuda_buffer.h"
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

namespace {
// The shard-th of `shards` equal slices of `total` bytes, 64-byte aligned (every dtype's element and 16-byte vectors).
std::pair<size_t, size_t> shard_bounds(size_t total, int shards, int shard) {
  if (shards < 1 || shard < 0 || shard >= shards) throw std::runtime_error("FlatAdamW: shard out of range");
  const size_t unit = (total + static_cast<size_t>(shards) - 1) / static_cast<size_t>(shards);
  const size_t aligned = (unit + 63) / 64 * 64;
  const size_t lo = std::min(total, aligned * static_cast<size_t>(shard)), hi = std::min(total, aligned * static_cast<size_t>(shard + 1));
  return {lo, hi};
}
}  // namespace

std::pair<size_t, size_t> FlatAdamW::state_held(const ParamView& p) const {
  if (!p.in_graph) return {0, 0};
  const size_t begin = p.grad_offset, end = p.grad_offset + p.nbytes, factor = state_factor(p.dtype);
  bool any = false;
  size_t lo = 0, hi = 0;
  for (const auto& [olo, ohi] : owned_) {
    const size_t a = std::max(begin, olo), b = std::min(end, ohi);
    if (a >= b) continue;
    if (any && a != hi) throw std::runtime_error("FlatAdamW: the owned ranges hold " + p.name + " in separate pieces");
    if (!any) lo = a;
    hi = b;
    any = true;
  }
  if (!any) return {0, 0};
  return {(lo - begin) * factor, (hi - begin) * factor};
}

void* FlatAdamW::state_data(int which, const ParamView& p, size_t offset) {
  const auto [lo, hi] = state_held(p);
  if (offset < lo || offset >= hi) return nullptr;
  DeviceBuffer* buffer = which == 0 ? &exp_avg_ : which == 1 ? &exp_avg_sq_ : which == 2 && has_master() ? &master_ : nullptr;
  if (!buffer) return nullptr;
  const size_t factor = state_factor(p.dtype);
  return static_cast<char*>(buffer->data()) + state_byte(p.grad_offset + offset / factor) + offset % factor;
}

void FlatAdamW::fill_masters() {
  zero_device(master_.data(), master_.nbytes());
  for (const auto& p : weights_.params()) {
    if (!p.in_graph) continue;
    for (const auto& [olo, ohi] : owned_) {
      const size_t lo = std::max(p.grad_offset, olo), hi = std::min(p.grad_offset + p.nbytes, ohi);
      if (lo >= hi) continue;
      const char* src = static_cast<const char*>(weights_.device_ptr(p)) + (lo - p.grad_offset);
      if (p.dtype == DType::BF16) {
        kernels::cast_bf16_to_f32(static_cast<const uint16_t*>(static_cast<const void*>(src)),
                                  static_cast<float*>(static_cast<void*>(byte_at(master_, state_byte(lo)))), static_cast<int64_t>((hi - lo) / 2));
      } else {
        copy_device_to_device(byte_at(master_, state_byte(lo)), src, hi - lo);  // an fp32 parameter is its own master: a copy
      }
    }
  }
}

void FlatAdamW::reset_state() {
  if (!updated_.empty()) throw std::runtime_error("FlatAdamW::reset_state: a step is in progress");
  zero_device(exp_avg_.data(), exp_avg_.nbytes());
  zero_device(exp_avg_sq_.data(), exp_avg_sq_.nbytes());
  if (has_master()) fill_masters();
  step_ = 0;
}

size_t FlatAdamW::state_byte(size_t grad_offset) const {
  auto it = std::upper_bound(segments_.begin(), segments_.end(), grad_offset,
                             [](size_t g, const StateSegment& seg) { return g < seg.grad_lo; });
  if (it == segments_.begin()) throw std::runtime_error("FlatAdamW: gradient byte not owned by this shard");
  --it;
  if (grad_offset >= it->grad_hi) throw std::runtime_error("FlatAdamW: gradient byte not owned by this shard");
  return it->state_lo + (grad_offset - it->grad_lo) * it->factor;
}

bool FlatAdamW::owns(const ParamView& p) const {
  if (!p.in_graph) return false;
  for (const auto& [lo, hi] : owned_)
    if (p.grad_offset >= lo && p.grad_offset + p.nbytes <= hi) return true;
  return false;
}

FlatAdamW::FlatAdamW(ModelWeights& weights, const AdamWConfig& config) : weights_(weights), config_(config) {
  if (config.owned.empty()) {
    owned_.push_back(shard_bounds(weights.grad_total_bytes(), config.shards, config.shard));
  } else {
    owned_ = config.owned;
    for (size_t i = 0; i < owned_.size(); ++i) {
      if (owned_[i].first > owned_[i].second || owned_[i].second > weights.grad_total_bytes() || (i > 0 && owned_[i].first < owned_[i - 1].second) ||
          owned_[i].first % 64 != 0) {
        throw std::runtime_error("FlatAdamW: owned ranges must be sorted, disjoint, 64-byte aligned and inside the gradient layout");
      }
    }
  }
  // The state layout: every owned byte in gradient order, at the state factor of the in-graph parameter it belongs to.
  // Alignment padding between parameters (zero in the gradients and the states, never read as a parameter) stays with
  // the parameter before it, so that an update run over consecutive parameters of one dtype is one linear range.
  for (const auto& [olo, ohi] : owned_) {
    size_t cursor = olo;
    for (const auto& p : weights_.params()) {  // layout order
      if (!p.in_graph) continue;
      const size_t lo = std::max(p.grad_offset, olo), hi = std::min(p.grad_offset + p.nbytes, ohi);
      if (lo >= hi) continue;
      const size_t factor = state_factor(p.dtype);
      if (lo > cursor) {  // a gap before this parameter
        if (!segments_.empty() && segments_.back().grad_hi == cursor) {
          segments_.back().grad_hi = lo;
          state_bytes_ += (lo - cursor) * segments_.back().factor;
        } else {
          segments_.push_back({cursor, lo, state_bytes_, factor});
          state_bytes_ += (lo - cursor) * factor;
        }
      }
      segments_.push_back({lo, hi, state_bytes_, factor});
      state_bytes_ += (hi - lo) * factor;
      cursor = hi;
    }
    if (cursor < ohi) {  // a gap after the last parameter of the range
      if (!segments_.empty() && segments_.back().grad_hi == cursor) {
        state_bytes_ += (ohi - cursor) * segments_.back().factor;
        segments_.back().grad_hi = ohi;
      } else {
        segments_.push_back({cursor, ohi, state_bytes_, 1});
        state_bytes_ += ohi - cursor;
      }
    }
  }
  exp_avg_ = DeviceBuffer(std::max<size_t>(state_bytes_, 1));
  exp_avg_sq_ = DeviceBuffer(std::max<size_t>(state_bytes_, 1));
  zero_device(exp_avg_.data(), exp_avg_.nbytes());
  zero_device(exp_avg_sq_.data(), exp_avg_sq_.nbytes());
  const ParamView& first = weights_.params().front();
  param_base_ = static_cast<char*>(weights_.device_ptr(first)) - first.offset;
  if (config_.impl == AdamWImpl::kFusedFp32Master) {
    // fp32 masters start as the bf16 parameters widened (DeepSpeed: the bf16 partition cloned and cast to fp32)
    for (const auto& p : weights_.params()) {
      if (p.in_graph && p.dtype != DType::BF16 && p.dtype != DType::F32) {
        throw std::runtime_error("FlatAdamW: the fp32-master implementation needs bf16 or fp32 parameters (" + p.name + " is " + dtype_name(p.dtype) + ")");
      }
    }
    master_ = DeviceBuffer(std::max<size_t>(state_bytes_, 1));
    fill_masters();
  }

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
  {  // this shard's part of every run (the parameter and gradient layouts share their spacing inside a run)
    std::vector<UpdateRange> mine;
    for (const UpdateRange& r : update_ranges_) {
      for (const auto& [olo, ohi] : owned_) {
        const size_t lo = std::max(r.grad_offset, olo), hi = std::min(r.grad_offset + r.nbytes, ohi);
        if (lo < hi) mine.push_back({r.dtype, r.param_offset + (lo - r.grad_offset), lo, hi - lo});
      }
    }
    update_ranges_ = std::move(mine);
  }
  // torch.stack of the per-tensor norms promotes to f32 when dtypes mix.
  stack_dtype_ = has_bf16 && has_f32 ? DType::F32 : has_f32 ? DType::F32 : DType::BF16;

  std::array<std::vector<int64_t>, 2> begin, end, group_first, group_last;
  for (const auto& p : weights_.params()) {
    if (!p.in_graph) continue;
    const int k = plan_index(p.dtype);
    const int64_t elem = static_cast<int64_t>(dtype_size(p.dtype));
    const int64_t first_task = static_cast<int64_t>(begin[k].size());
    for (const auto& [olo, ohi] : owned_) {  // the owned part of the parameter (all of it with one shard)
      const size_t lo = std::max(p.grad_offset, olo), hi = std::min(p.grad_offset + p.nbytes, ohi);
      if (lo >= hi) continue;
      const int64_t start = static_cast<int64_t>(lo) / elem, n = static_cast<int64_t>(hi - lo) / elem;
      for (int64_t s = 0; s < n; s += kNormChunk) {
        begin[k].push_back(start + s);
        end[k].push_back(start + std::min(n, s + kNormChunk));
      }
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
  std::vector<double> param_sq(param_norms_.size(), 0.0);
  for (size_t j = 0; j < param_norms_.size(); ++j) {
    const ParamNorm& pn = param_norms_[j];
    const std::vector<double>& g = groups[plan_index(pn.dtype)];
    for (int64_t i = pn.group_first; i < pn.group_last; ++i) param_sq[j] += g[i];
  }
  if (norm_reducer_) norm_reducer_(param_sq);  // sharded: every rank's part of every parameter
  double sum_of_rounded_norms_sq = 0.0, sum_sq_fp64 = 0.0;
  for (size_t j = 0; j < param_norms_.size(); ++j) {
    const ParamNorm& pn = param_norms_[j];
    const double sq = param_sq[j];
    sum_sq_fp64 += sq;
    const float norm = round_to(pn.dtype, std::sqrt(sq));
    sum_of_rounded_norms_sq += static_cast<double>(norm) * norm;
  }
  result.total_norm_fp64 = std::sqrt(sum_sq_fp64);
  result.total_norm = round_to(stack_dtype_, std::sqrt(sum_of_rounded_norms_sq));
  if (config_.max_grad_norm <= 0.0) {  // no clipping: the norm is reported, the gradients are left alone
    result.coefficient = 1.0f;
    pending_grad_scale_ = 1.0f;
    return result;
  }
  if (config_.impl == AdamWImpl::kFusedFp32Master) {
    // DeepSpeed ZeRO: the total norm over the bf16 gradients in fp32, clip = clamp((total + 1e-6) / max_norm, min=1), the
    // fp32 gradient copies multiplied by 1 / clip.
    const float total = static_cast<float>(result.total_norm_fp64);
    const float clip = std::max((total + 1e-6f) / static_cast<float>(config_.max_grad_norm), 1.0f);
    result.total_norm = total;
    result.coefficient = 1.0f / clip;
    pending_grad_scale_ = result.coefficient;
    return result;
  }
  // max_norm / (total + 1e-6) on a tensor of the stack's dtype (the python floats enter as fp32), then clamp(max=1).
  const float denominator = round_to(stack_dtype_, static_cast<double>(result.total_norm) + static_cast<double>(static_cast<float>(1e-6)));
  const float coefficient = round_to(stack_dtype_, static_cast<double>(static_cast<float>(config_.max_grad_norm)) / static_cast<double>(denominator));
  result.coefficient = std::min(coefficient, 1.0f);
  pending_grad_scale_ = result.coefficient;
  return result;
}

void FlatAdamW::update_range(DeviceBuffer& grads, size_t param_offset, size_t grad_offset, size_t nbytes, DType dtype) {
  const int64_t n = static_cast<int64_t>(nbytes / dtype_size(dtype));
  if (n <= 0) return;
  if (config_.impl == AdamWImpl::kFusedFp32Master && dtype == DType::F32) {
    // an fp32 parameter under the fp32-master optimizer: updated in place with the same fused fp32 math (it is its own
    // master), fp32 moments in the state layout; the master slot is kept equal to it for readers of master()
    float* param = static_cast<float*>(static_cast<void*>(param_base_ + param_offset));
    kernels::adamw_step_fused_master_f32(param, static_cast<const float*>(static_cast<const void*>(byte_at(grads, grad_offset))),
                                         static_cast<float*>(static_cast<void*>(byte_at(exp_avg_, state_byte(grad_offset)))),
                                         static_cast<float*>(static_cast<void*>(byte_at(exp_avg_sq_, state_byte(grad_offset)))), n, pending_grad_scale_, lr_,
                                         config_.beta1, config_.beta2, config_.eps, config_.weight_decay, bias_correction1_, bias_correction2_sqrt_);
    copy_device_to_device(byte_at(master_, state_byte(grad_offset)), param, nbytes);
  } else if (config_.impl == AdamWImpl::kFusedFp32Master) {
    kernels::adamw_step_fused_master(static_cast<uint16_t*>(static_cast<void*>(param_base_ + param_offset)),
                                     static_cast<const uint16_t*>(static_cast<void*>(byte_at(grads, grad_offset))),
                                     static_cast<float*>(static_cast<void*>(byte_at(master_, state_byte(grad_offset)))),
                                     static_cast<float*>(static_cast<void*>(byte_at(exp_avg_, state_byte(grad_offset)))),
                                     static_cast<float*>(static_cast<void*>(byte_at(exp_avg_sq_, state_byte(grad_offset)))), n, pending_grad_scale_, lr_,
                                     config_.beta1, config_.beta2, config_.eps, config_.weight_decay, bias_correction1_, bias_correction2_sqrt_);
  } else if (config_.impl == AdamWImpl::kFusedBf16) {
    kernels::adamw_step_bf16(static_cast<uint16_t*>(static_cast<void*>(param_base_ + param_offset)),
                             static_cast<const uint16_t*>(static_cast<void*>(byte_at(grads, grad_offset))),
                             static_cast<uint16_t*>(static_cast<void*>(byte_at(exp_avg_, state_byte(grad_offset)))),
                             static_cast<uint16_t*>(static_cast<void*>(byte_at(exp_avg_sq_, state_byte(grad_offset)))), n, pending_grad_scale_, lr_, config_.beta1,
                             config_.beta2, config_.eps, config_.weight_decay, bias_correction1_, bias_correction2_sqrt_);
  } else {
    kernels::adamw_step_foreach(dtype, param_base_ + param_offset, byte_at(grads, grad_offset), byte_at(exp_avg_, state_byte(grad_offset)),
                                byte_at(exp_avg_sq_, state_byte(grad_offset)), n, pending_grad_scale_, lr_, config_.beta1, config_.beta2, config_.eps,
                                config_.weight_decay, step_);
  }
}

void FlatAdamW::step_begin(double lr) {
  ++step_;
  lr_ = lr;
  bias_correction1_ = 1.0 - std::pow(config_.beta1, static_cast<double>(step_));
  bias_correction2_sqrt_ = std::sqrt(1.0 - std::pow(config_.beta2, static_cast<double>(step_)));
  updated_.clear();
}

// The update ranges overlapping [begin, end): the parameter and gradient layouts share their spacing inside a run, so a
// sub-range shifts both offsets by the same amount.
void FlatAdamW::update_bytes(DeviceBuffer& grads, size_t begin, size_t end) {
  for (const UpdateRange& r : update_ranges_) {
    const size_t lo = std::max(begin, r.grad_offset), hi = std::min(end, r.grad_offset + r.nbytes);
    if (lo >= hi) continue;
    update_range(grads, r.param_offset + (lo - r.grad_offset), lo, hi - lo, r.dtype);
  }
  updated_.emplace_back(begin, end);
}

void FlatAdamW::step_finish(DeviceBuffer& grads) {
  NvtxRange range("optimizer.adamw");
  std::sort(updated_.begin(), updated_.end());
  for (const UpdateRange& r : update_ranges_) {
    size_t cursor = r.grad_offset;
    const size_t stop = r.grad_offset + r.nbytes;
    for (const auto& [b, e] : updated_) {
      if (e <= cursor || b >= stop) continue;
      if (b > cursor) update_range(grads, r.param_offset + (cursor - r.grad_offset), cursor, b - cursor, r.dtype);
      cursor = std::max(cursor, e);
      if (cursor >= stop) break;
    }
    if (cursor < stop) update_range(grads, r.param_offset + (cursor - r.grad_offset), cursor, stop - cursor, r.dtype);
  }
  updated_.clear();
  pending_grad_scale_ = 1.0f;
  weights_.refresh_shadows();  // the bf16 operand copies follow the updated fp32 masters (no-op without shadows)
  cuda_synchronize();
}

void FlatAdamW::step(DeviceBuffer& grads, double lr) {
  step_begin(lr);
  step_finish(grads);
}

}  // namespace flashrt_train
