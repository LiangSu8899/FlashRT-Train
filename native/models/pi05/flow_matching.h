#pragma once

#include "models/pi05/objective.h"

namespace flashrt_train {
namespace pi05 {

// The π0.5 flow-matching objective, as the public training code computes it: one suffix block whose input is
// x_t = t * noise + (1 - t) * actions with a per-sample time t in (0, 1], conditioned on t, predicting the velocity
// u_t = noise - actions; loss = mean((v_t - u_t)^2) over batch, horizon and action dimensions. The host samples t and the
// noise (it owns the RNG) and passes them in StepInputs.
class FlowMatchingObjective final : public Objective {
 public:
  int blocks() const override { return 1; }
  std::vector<float> block_times(int blk, const StepInputs& in) const override;
  void block_input(int blk, const StepInputs& in, const DTensor& time_dev, const DTensor& x) const override;
  void loss(const StepInputs& in, const std::vector<DTensor>& pi, const DTensor& loss_elements) const override;
  void loss_backward(const StepInputs& in, const std::vector<DTensor>& pi, const std::vector<DTensor>& d_pi, const DTensor& loss_mask,
                     const DTensor& loss_count) const override;
};

}  // namespace pi05
}  // namespace flashrt_train
