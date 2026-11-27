#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "core/blas.h"
#include "core/cuda_buffer.h"
#include "core/optimizer.h"
#include "core/weights.h"

namespace flashrt_train {
namespace rl {

// A critic head: an fp32 MLP from a feature to a scalar (linear layers with ReLU between, a last linear to one
// output), its clipped Huber loss, its gradients accumulated over micro-batches, and AdamW with clipping in the host
// framework's default implementation (FlatAdamW, foreach).
//
// A row's value does not depend on the rows it is computed with: the linears run one algorithm per layer whatever the
// call's row count (Blas::set_invariant). The weight gradients are sums over a call's rows and take the algorithm of
// the call's shape; a micro-batch's gradient is formed on its own and then added to the running sum, the host's
// `.grad = new` on the first backward after zero_gradients and `.grad += new` on the following ones.
class ValueHead {
 public:
  // `init`: host fp32, per layer the weight [out, in] then the bias [out], back to back (tensor_floats() of each).
  ValueHead(int64_t in_features, const std::vector<int64_t>& hidden, const float* init, const AdamWConfig& adamw);

  int64_t in_features() const { return widths_.front(); }
  int64_t tensors() const { return static_cast<int64_t>(weights_->params().size()); }  // weight, bias per layer
  int64_t tensor_floats(int64_t tensor) const;

  // values [n] of the features [*, in_features] at rows[r] (null: at r); every pointer is device memory.
  void values(const float* features, const int64_t* rows, int64_t n, float* values);
  // One micro-batch of the loss: forward, kernels::clipped_huber_f32 against old_values / returns / weight (stores read
  // at rows[r], like the features), backward. stats [n]: every decision's loss.
  void backward(const float* features, const float* old_values, const float* returns, const float* weight, const int64_t* rows, int64_t n, float clip,
                float delta, float scale, float* stats);
  void zero_gradients() { accumulated_ = 0; }
  // Clip and AdamW on the accumulated gradients; returns the norm before clipping.
  float step(double lr);

  // A tensor's values (which 0), first moment (1) or second moment (2), to or from host or device memory; 3, read
  // only: its accumulated gradient.
  void read(int which, int64_t tensor, void* dst) const;
  void write(int which, int64_t tensor, const void* src);
  int64_t steps() const { return optimizer_->steps(); }
  void set_steps(int64_t steps) { optimizer_->set_steps(steps); }

 private:
  void forward(const float* features, const int64_t* rows, int64_t n);
  void reserve(int64_t n);
  void* state_ptr(int which, int64_t tensor) const;
  float* weight(int layer) const;
  float* bias(int layer) const;
  float* grad(DeviceBuffer& buffer, int layer, bool bias) const;

  std::vector<int64_t> widths_;  // in_features, the hidden widths, 1
  std::unique_ptr<ModelWeights> weights_;
  std::unique_ptr<FlatAdamW> optimizer_;
  Blas blas_;
  DeviceBuffer grads_, fresh_;   // the running sum and one backward's gradient, in the gradient layout
  int64_t accumulated_ = 0;
  int64_t capacity_ = 0;         // rows the scratch below holds
  DeviceBuffer input_, g_value_, sums_;
  std::vector<DeviceBuffer> out_, d_out_;  // per layer [capacity, widths_[l + 1]]
};

}  // namespace rl
}  // namespace flashrt_train
