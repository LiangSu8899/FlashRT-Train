#include "models/pi05/policy_objective.h"

#include <stdexcept>

#include "kernels/kernels.h"

namespace flashrt_train {
namespace pi05 {

std::vector<float> PolicyObjective::block_times(int, const StepInputs& in) const {
  if (static_cast<int64_t>(in.time.size()) != in.batch) throw std::runtime_error("policy objective: one time per sample (StepInputs::time)");
  return in.time;
}

void PolicyObjective::block_input(int, const StepInputs& in, const DTensor&, const DTensor& x) const {
  // x as the host gives it, in the dtype the action projection computes in
  if (in.actions.numel() != x.numel()) throw std::runtime_error("policy objective: x must be [batch, suffix_len, action_dim]");
  if (in.actions.dtype == x.dtype) {
    kernels::copy_rows(x.data, static_cast<int64_t>(x.nbytes()), in.actions.data, static_cast<int64_t>(x.nbytes()), static_cast<int64_t>(x.nbytes()), 1);
  } else if (x.dtype == DType::F32 && in.actions.dtype == DType::BF16) {
    kernels::cast_bf16_to_f32(in.actions.as<uint16_t>(), x.as<float>(), x.numel());
  } else if (x.dtype == DType::BF16 && in.actions.dtype == DType::F32) {
    kernels::cast_f32_to_bf16(in.actions.as<float>(), x.as<uint16_t>(), x.numel());
  } else {
    throw std::runtime_error("policy objective: x must be bf16 or f32");
  }
}

void PolicyObjective::loss(const StepInputs&, const std::vector<DTensor>&, const DTensor& loss_elements) const {
  kernels::zero_bytes(loss_elements.data, static_cast<int64_t>(loss_elements.nbytes()));  // the loss is the host's
}

void PolicyObjective::loss_backward(const StepInputs& in, const std::vector<DTensor>& pi, const std::vector<DTensor>& d_pi, const DTensor&,
                                    const DTensor&) const {
  if (!in.cotangent.data) throw std::runtime_error("policy objective: the backward needs the host's d loss / d v (StepInputs::cotangent)");
  if (in.cotangent.dtype != DType::F32 || in.cotangent.numel() != pi[0].numel()) throw std::runtime_error("policy objective: cotangent must be f32 [batch, suffix_len, action_dim]");
  if (d_pi[0].dtype == DType::F32) {
    kernels::copy_rows(d_pi[0].data, static_cast<int64_t>(d_pi[0].nbytes()), in.cotangent.data, static_cast<int64_t>(d_pi[0].nbytes()),
                       static_cast<int64_t>(d_pi[0].nbytes()), 1);
  } else {
    kernels::cast_f32_to_bf16(in.cotangent.as<float>(), d_pi[0].as<uint16_t>(), d_pi[0].numel());
  }
}

}  // namespace pi05
}  // namespace flashrt_train
