#include "rl/value_head.h"

#include <algorithm>
#include <stdexcept>
#include <string>

#include "kernels/kernels.h"

namespace flashrt_train {
namespace rl {

namespace {
int64_t layers_of(const std::vector<int64_t>& widths) { return static_cast<int64_t>(widths.size()) - 1; }
}  // namespace

ValueHead::ValueHead(int64_t in_features, const std::vector<int64_t>& hidden, const float* init, const AdamWConfig& adamw) {
  if (in_features <= 0 || !init) throw std::runtime_error("value head: a feature width and initial values are required");
  widths_.push_back(in_features);
  for (int64_t w : hidden) {
    if (w <= 0) throw std::runtime_error("value head: hidden widths must be positive");
    widths_.push_back(w);
  }
  widths_.push_back(1);
  std::vector<HostTensor> tensors;
  const float* at = init;
  for (int64_t l = 0; l < layers_of(widths_); ++l) {
    const int64_t in = widths_[l], out = widths_[l + 1];
    tensors.push_back({"net." + std::to_string(2 * l) + ".weight", {out, in}, at});
    at += out * in;
    tensors.push_back({"net." + std::to_string(2 * l) + ".bias", {out}, at});
    at += out;
  }
  weights_ = std::make_unique<ModelWeights>(ModelWeights::from_host(tensors));
  AdamWConfig config = adamw;
  config.impl = AdamWImpl::kForeach;
  optimizer_ = std::make_unique<FlatAdamW>(*weights_, config);
  grads_ = DeviceBuffer(weights_->grad_total_bytes());
  fresh_ = DeviceBuffer(weights_->grad_total_bytes());
  zero_device(grads_.data(), grads_.nbytes());
  zero_device(fresh_.data(), fresh_.nbytes());
  blas_.set_invariant(true);
  out_.resize(static_cast<size_t>(layers_of(widths_)));
  d_out_.resize(static_cast<size_t>(layers_of(widths_)));
}

int64_t ValueHead::tensor_floats(int64_t tensor) const {
  if (tensor < 0 || tensor >= tensors()) throw std::runtime_error("value head: no such tensor");
  return static_cast<int64_t>(weights_->params()[static_cast<size_t>(tensor)].nbytes / sizeof(float));
}

float* ValueHead::weight(int layer) const { return static_cast<float*>(weights_->device_ptr(weights_->params()[static_cast<size_t>(2 * layer)])); }
float* ValueHead::bias(int layer) const { return static_cast<float*>(weights_->device_ptr(weights_->params()[static_cast<size_t>(2 * layer + 1)])); }
float* ValueHead::grad(DeviceBuffer& buffer, int layer, bool bias) const {
  const ParamView& p = weights_->params()[static_cast<size_t>(2 * layer + (bias ? 1 : 0))];
  return reinterpret_cast<float*>(static_cast<char*>(buffer.data()) + p.grad_offset);
}

void ValueHead::reserve(int64_t n) {
  if (n <= capacity_) return;
  capacity_ = std::max<int64_t>(n, 64);
  const size_t rows = static_cast<size_t>(capacity_);
  input_ = DeviceBuffer(rows * static_cast<size_t>(widths_.front()) * sizeof(float));
  g_value_ = DeviceBuffer(rows * sizeof(float));
  int64_t widest = 0;
  for (size_t l = 0; l < out_.size(); ++l) {
    out_[l] = DeviceBuffer(rows * static_cast<size_t>(widths_[l + 1]) * sizeof(float));
    d_out_[l] = DeviceBuffer(rows * static_cast<size_t>(widths_[l + 1]) * sizeof(float));
    widest = std::max(widest, widths_[l + 1]);
  }
  sums_ = DeviceBuffer(static_cast<size_t>(kernels::column_sums_scratch_floats(capacity_, widest)) * sizeof(float));
}

void ValueHead::forward(const float* features, const int64_t* rows, int64_t n) {
  reserve(n);
  const float* x = features;
  if (rows) {
    kernels::gather_rows(input_.data(), features, rows, n, widths_.front() * static_cast<int64_t>(sizeof(float)));
    x = static_cast<const float*>(input_.data());
  }
  Blas::SampleScope scope(blas_, n);  // one row per sample: the layers' algorithms are those of the reference width
  const int64_t layers = layers_of(widths_);
  for (int64_t l = 0; l < layers; ++l) {
    float* y = static_cast<float*>(out_[static_cast<size_t>(l)].data());
    blas_.linear(DType::F32, x, weight(static_cast<int>(l)), bias(static_cast<int>(l)), y, n, widths_[l], widths_[l + 1]);
    if (l + 1 < layers) kernels::relu_f32(y, y, n * widths_[l + 1]);
    x = y;
  }
}

void ValueHead::values(const float* features, const int64_t* rows, int64_t n, float* values) {
  if (n <= 0) return;
  forward(features, rows, n);
  const int64_t nbytes = n * static_cast<int64_t>(sizeof(float));
  kernels::copy_rows(values, nbytes, out_.back().data(), nbytes, nbytes, 1);
}

void ValueHead::backward(const float* features, const float* old_values, const float* returns, const float* weight_of, const int64_t* rows, int64_t n,
                         float clip, float delta, float scale, float* stats) {
  if (n <= 0) return;
  forward(features, rows, n);
  const int64_t layers = layers_of(widths_);
  float* d_last = static_cast<float*>(d_out_.back().data());
  kernels::clipped_huber_f32(static_cast<const float*>(out_.back().data()), old_values, returns, weight_of, rows, clip, delta, 0.5f * delta, scale, d_last,
                             stats, n);
  DeviceBuffer& into = accumulated_ == 0 ? grads_ : fresh_;
  Blas::SampleScope scope(blas_, n);
  for (int64_t l = layers - 1; l >= 0; --l) {
    const int64_t in = widths_[l], out = widths_[l + 1];
    const float* x = l == 0 ? (rows ? static_cast<const float*>(input_.data()) : features) : static_cast<const float*>(out_[static_cast<size_t>(l - 1)].data());
    const float* dy = static_cast<const float*>(d_out_[static_cast<size_t>(l)].data());
    // d weight [out, in] = dy^T x: a sum over the call's rows
    blas_.matmul(DType::F32, true, dy, n, out, false, x, n, in, grad(into, static_cast<int>(l), false), 1);
    float* d_bias = grad(into, static_cast<int>(l), true);
    kernels::zero_bytes(d_bias, out * static_cast<int64_t>(sizeof(float)));
    kernels::column_sums_f32(dy, d_bias, n, out, static_cast<float*>(sums_.data()));
    if (l > 0) {
      float* dx = static_cast<float*>(d_out_[static_cast<size_t>(l - 1)].data());
      blas_.linear_input_grad(DType::F32, dy, weight(static_cast<int>(l)), dx, n, in, out);
      kernels::relu_backward_f32(static_cast<const float*>(out_[static_cast<size_t>(l - 1)].data()), dx, dx, n * in);
    }
  }
  if (accumulated_ > 0) {
    const int64_t floats = static_cast<int64_t>(grads_.nbytes() / sizeof(float));
    kernels::add_f32(static_cast<const float*>(grads_.data()), static_cast<const float*>(fresh_.data()), static_cast<float*>(grads_.data()), floats);
  }
  ++accumulated_;
}

float ValueHead::step(double lr) {
  if (accumulated_ == 0) throw std::runtime_error("value head: no gradient to step on (backward first)");
  const FlatAdamW::ClipResult clip = optimizer_->clip(grads_);
  optimizer_->step(grads_, lr);
  return clip.total_norm;
}

void* ValueHead::state_ptr(int which, int64_t tensor) const {
  if (tensor < 0 || tensor >= tensors()) throw std::runtime_error("value head: no such tensor");
  const ParamView& p = weights_->params()[static_cast<size_t>(tensor)];
  if (which == 0) return weights_->device_ptr(p);
  if (which == 1 || which == 2) return optimizer_->state_data(which - 1, p, 0);
  if (which == 3) return static_cast<char*>(grads_.data()) + p.grad_offset;
  throw std::runtime_error("value head: state 0 (values), 1 (first moment), 2 (second moment) or 3 (the accumulated gradient)");
}

void ValueHead::read(int which, int64_t tensor, void* dst) const {
  copy_bytes(dst, state_ptr(which, tensor), static_cast<size_t>(tensor_floats(tensor)) * sizeof(float));
}

void ValueHead::write(int which, int64_t tensor, const void* src) {
  if (which == 3) throw std::runtime_error("value head: the accumulated gradient is read, not written");
  copy_bytes(state_ptr(which, tensor), src, static_cast<size_t>(tensor_floats(tensor)) * sizeof(float));
}

}  // namespace rl
}  // namespace flashrt_train
