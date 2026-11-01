#include "models/pi05/flow_matching.h"

#include <stdexcept>

#include "kernels/kernels.h"

namespace flashrt_train {
namespace pi05 {

namespace {
void require_times(const StepInputs& in) {
  if (static_cast<int64_t>(in.time.size()) != in.batch) {
    throw std::runtime_error("flow matching needs one sample time per batch element (StepInputs::time)");
  }
}
}  // namespace

std::vector<float> FlowMatchingObjective::block_times(int, const StepInputs& in) const {
  require_times(in);
  return in.time;
}

void FlowMatchingObjective::block_input(int, const StepInputs& in, const DTensor& time_dev, const DTensor& x) const {
  require_times(in);
  if (!time_dev.data) throw std::runtime_error("flow matching: the step did not upload the sample times");
  // x_t = (1 - t) * actions + t * noise, per sample.
  const int64_t per_sample = x.numel() / in.batch;
  if (in.actions.dtype == DType::F32) {
    kernels::blend_actions_noise_f32(in.actions.as<float>(), in.noise.as<float>(), time_dev.as<float>(), 1.0f, -1.0f, 0.0f, 1.0f,
                                     x.as<uint16_t>(), per_sample, x.numel());
  } else {
    kernels::blend_actions_noise_bf16(in.actions.as<uint16_t>(), in.noise.as<float>(), time_dev.as<float>(), 1.0f, -1.0f, 0.0f, 1.0f,
                                      x.as<uint16_t>(), per_sample, x.numel());
  }
}

void FlowMatchingObjective::loss(const StepInputs& in, const std::vector<DTensor>& pi, const DTensor& loss_elements) const {
  kernels::squared_error_f32(pi[0].as<uint16_t>(), in.actions, in.noise.as<float>(), kernels::Target::kNoiseMinusActions, false,
                             loss_elements.as<float>(), loss_elements.numel());
}

void FlowMatchingObjective::loss_backward(const StepInputs& in, const std::vector<DTensor>& pi, const std::vector<DTensor>& d_pi) const {
  const float scale = 2.0f / static_cast<float>(pi[0].numel());  // d mean(d^2) / d v = 2 d / numel
  kernels::squared_error_backward_bf16(pi[0].as<uint16_t>(), in.actions, in.noise.as<float>(), kernels::Target::kNoiseMinusActions, scale,
                                       d_pi[0].as<uint16_t>(), d_pi[0].numel());
}

}  // namespace pi05
}  // namespace flashrt_train
