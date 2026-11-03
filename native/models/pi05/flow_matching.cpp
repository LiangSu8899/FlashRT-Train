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
  // x_t = t * noise + (1 - t) * actions, per sample, in the dtype the step allocated x in.
  kernels::blend_actions_noise(in.actions, in.noise.as<float>(), time_dev.as<float>(), 1.0f, -1.0f, 0.0f, 1.0f, x, x.numel() / in.batch);
}

void FlowMatchingObjective::loss(const StepInputs& in, const std::vector<DTensor>& pi, const DTensor& loss_elements) const {
  if (loss_elements.numel() != pi[0].numel()) throw std::runtime_error("flow matching: loss_elements must match pi");
  kernels::squared_error_f32(pi[0], in.actions, in.noise.as<float>(), kernels::Target::kNoiseMinusActions, false, loss_elements.as<float>());
}

void FlowMatchingObjective::loss_backward(const StepInputs& in, const std::vector<DTensor>& pi, const std::vector<DTensor>& d_pi,
                                          const DTensor& loss_mask, const DTensor& loss_count) const {
  if (loss_mask.data) {  // d (sum(l * w) / count) / d v = 2 d * w / count
    kernels::squared_error_backward(pi[0], in.actions, in.noise.as<float>(), kernels::Target::kNoiseMinusActions, loss_mask, loss_count.as<float>(),
                                    d_pi[0]);
    return;
  }
  const float scale = 2.0f / static_cast<float>(pi[0].numel());  // d mean(d^2) / d v = 2 d / numel
  kernels::squared_error_backward(pi[0], in.actions, in.noise.as<float>(), kernels::Target::kNoiseMinusActions, scale, d_pi[0]);
}

}  // namespace pi05
}  // namespace flashrt_train
