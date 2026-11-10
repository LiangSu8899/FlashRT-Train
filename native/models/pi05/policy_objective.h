#pragma once

#include "models/pi05/objective.h"

namespace flashrt_train {
namespace pi05 {

// The policy objective: the step as a differentiable velocity, v = pi(observation, x, t), whose loss the host owns
// (a reinforcement-learning objective over a rollout's transitions: the Gaussian log-probability of a flow-SDE step
// around x + dt * v, a PPO surrogate, a value-weighted regression ...). One suffix block; its input is the host's x
// as given (StepInputs::actions), conditioned on the host's per-sample times; the forward's "loss" is zero and the
// velocity is read from the step's action head; the backward starts from the host's d loss / d v
// (StepInputs::cotangent), so every gradient is the chain rule of the host's loss through the same forward the
// rollout ran.
class PolicyObjective final : public Objective {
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
