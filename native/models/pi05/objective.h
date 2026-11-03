#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "core/tensor.h"
#include "models/pi05/inputs.h"

namespace flashrt_train {
namespace pi05 {

// The training objective: how many suffix blocks the action expert runs in one step, what each block's input and
// conditioning time are, and how the loss on the block outputs is formed. The step owns the backbone (vision towers,
// prefix, joint layers, action head); the objective owns everything that depends on the training target.
//
// Every method only queues device work on the compute stream (graph capture replays the step), except block_times,
// which runs on the host before the step's uploads.
class Objective {
 public:
  virtual ~Objective() = default;

  // Suffix blocks per step. Each block is `suffix_len` tokens through the action expert with its own adaptive-norm
  // condition; block b attends the prefix and itself.
  virtual int blocks() const = 0;

  // Conditioning time of every sample for block `blk` (what the sinusoidal time embedding sees), host side.
  virtual std::vector<float> block_times(int blk, const StepInputs& in) const = 0;

  // Fills x ([B, S, A], allocated by the step in the action projection's dtype: bf16 or f32), the action-expert input of
  // block `blk`, from the actions, noise and times. `time_dev` is the step's device copy of StepInputs::time (f32 [B];
  // empty when the host passed no times).
  virtual void block_input(int blk, const StepInputs& in, const DTensor& time_dev, const DTensor& x) const = 0;

  // Per-element loss (f32 [B, S, A]) from the block outputs pi[blk] ([B, S, A] in the action head's dtype); the step
  // reports its mean.
  virtual void loss(const StepInputs& in, const std::vector<DTensor>& pi, const DTensor& loss_elements) const = 0;

  // d loss / d pi[blk] into d_pi[blk] ([B, S, A], the dtype of pi[blk]). The loss is the mean of the per-element losses,
  // or, with `loss_mask` (StepInputs::loss_mask, else empty), sum(loss * w) / count where `loss_count` is the step's
  // device f32 [1] holding max(bf16(sum(w)), 1).
  virtual void loss_backward(const StepInputs& in, const std::vector<DTensor>& pi, const std::vector<DTensor>& d_pi, const DTensor& loss_mask,
                             const DTensor& loss_count) const = 0;

  // Parameters this objective's host leaves out of the training graph (their gradient is None there) beyond the
  // architecture's own (config.h out_of_graph): the step computes no gradient for them, the optimizer skips them.
  virtual bool out_of_graph(const std::string& name) const {
    (void)name;
    return false;
  }
  // Config::soft_prompt_tokens, told before the weights load: an objective whose host leaves the soft prompt untrained
  // when it is off keeps it out of the graph only then.
  virtual void set_soft_prompt(int64_t tokens) { (void)tokens; }
};

}  // namespace pi05
}  // namespace flashrt_train
