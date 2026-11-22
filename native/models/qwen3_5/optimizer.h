#pragma once

#include <cstdint>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include "models/qwen3_5/rollout.h"

// The update's optimizer: torch.optim.AdamW's step (the foreach implementation, decoupled weight decay) on fp32
// master copies of the decoder's parameters, after the gradients' global norm is clipped as
// torch.nn.utils.clip_grad_norm_ clips it; then the weights the rollout computes with are rewritten as the masters
// rounded, so that the next rollout runs the updated policy.
//
// The parameters are the rollout's, in its layout (a share's slice of a cut parameter, a share's copy of a whole one,
// a layer's projections stacked as the rollout stacks them): the update is elementwise, and the states line up with
// the gradients the update gives. A whole parameter has one state; its gradient is the sum of what the shares give
// (each share adds the part of its heads), and its new values go to every share that holds it. The masters start as
// the checkpoint's values (a bf16 tensor widened, an fp32 one as it is), read through the parameters' pieces
// (Rollout's provenance of every parameter). The draft head's parameters are not trained.
//
// What a step does with a parameter: torch's sequence of foreach operations, each rounded to fp32
// (kernels::adamw_step_foreach, compared with torch in tests/native/test_adamw_torch.cpp), on the device that holds the
// parameter, a slice of at most kSlice elements at a time; the states and the gradients live in host memory.
namespace flashrt_train::qwen3_5 {

class Optimizer {
 public:
  struct Config {
    double beta1 = 0.9, beta2 = 0.999, eps = 1e-8, weight_decay = 0.01;
    double max_grad_norm = 1.0;  // <= 0: no clipping
  };
  static constexpr int64_t kSlice = int64_t{1} << 25;  // elements of a parameter on the device at a time

  Optimizer(Rollout& rollout, const Config& config);

  // A share's gradient of a parameter (`count` fp32 on the share's device), added to the step's. A parameter the
  // optimizer does not train (the draft head's) is an error.
  void accumulate(int64_t share, const std::string& name, const float* gradient, int64_t count);
  // The same from host memory.
  void accumulate_host(int64_t share, const std::string& name, const float* gradient, int64_t count);

  struct Result {
    double norm = 0.0;         // the accumulated gradients' global norm (fp64)
    float coefficient = 1.0f;  // the clip coefficient the gradients were multiplied by
    bool skipped = false;      // a norm that is not finite: no update (verl's rule)
    int64_t parameters = 0;    // the states updated
  };
  // One step with the learning rate over every parameter that has a gradient, then the accumulated gradients are
  // cleared (torch: a parameter without a gradient is not stepped).
  Result step(double lr);
  int64_t steps() const { return steps_; }

  // The masters as a checkpoint: every tensor of the rollout's checkpoint files (model*.safetensors) into one
  // dir/model.safetensors, a trained one assembled from the masters and rounded to the tensor's dtype (bf16 to
  // nearest even; fp32 as it is), the others as they were; the checkpoint's other files copied. A rollout made from
  // it computes with the weights this one computes with after the step.
  void save(const std::string& dir) const;

  // Tests: a parameter's master, moments and accumulated gradient (share: any share that holds it).
  struct View {
    const std::vector<float>* master = nullptr;
    const std::vector<float>* exp_avg = nullptr;
    const std::vector<float>* exp_avg_sq = nullptr;
    const std::vector<float>* grad = nullptr;
    int64_t step = 0;
    bool has_grad = false;
  };
  View view(int64_t share, const std::string& name) const;
  std::vector<std::pair<int64_t, std::string>> parameters() const;  // (first holder share, name) of every state, in order

 private:
  struct State {
    std::string name;
    std::vector<int64_t> holders;  // the shares that hold the parameter (a cut one: its share)
    int64_t count = 0;
    std::vector<Piece> pieces;     // of the first holder's parameter
    std::vector<float> master, exp_avg, exp_avg_sq, grad;
    bool has_grad = false;
    int64_t step = 0;
  };
  State& state(int64_t share, const std::string& name);
  void add(State& s, const float* host, int64_t count);
  void write_back(State& s, const float* master_device, int64_t first, int64_t n, int device);

  Rollout& rollout_;
  Config config_;
  std::vector<State> states_;                                // by name, then share
  std::map<std::pair<std::string, int64_t>, size_t> index_;  // (name, any holder share) -> state
  int64_t steps_ = 0;
};

}  // namespace flashrt_train::qwen3_5
