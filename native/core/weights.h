#pragma once

#include <cstddef>
#include <functional>
#include <string>
#include <unordered_map>
#include <vector>

#include "core/cuda_buffer.h"
#include "core/tensor.h"

namespace flashrt_train {

struct ParamView {
  static constexpr size_t kNoGrad = static_cast<size_t>(-1);

  std::string name;
  DType dtype;         // on the device (ParamDTypeFn)
  DType stored_dtype;  // in the checkpoint
  std::vector<int64_t> shape;
  size_t offset;       // byte offset into the flat device buffer
  size_t nbytes;
  bool in_graph;       // false for tensors the training step never touches (their grad stays None in PyTorch)
  size_t grad_offset;  // byte offset in the gradient / optimizer-state layout, kNoGrad when !in_graph
};

// Every tensor of the checkpoint names a parameter that stays outside the training graph (PyTorch leaves its grad None).
using OutOfGraphFn = std::function<bool(const std::string& name)>;
// The dtype a parameter is held in on the device, given its name and the dtype the checkpoint stores it in (the host's
// precision profile: e.g. a checkpoint stored in f32 loaded into a bf16 model keeps a few parameters in f32). Values are
// converted on the host, f32 -> bf16 with round-to-nearest-even like `Tensor.to(bfloat16)`.
using ParamDTypeFn = std::function<DType(const std::string& name, DType stored)>;

// All parameters of a checkpoint in one contiguous device allocation, in file order: one gradient buffer and one
// optimizer-state buffer of the same layout serve every parameter, so the clip and the optimizer run as a few launches.
class ModelWeights {
 public:
  static ModelWeights load(const std::string& safetensors_path, const OutOfGraphFn& out_of_graph = {}, const ParamDTypeFn& dtype_for = {},
                           size_t alignment = 64);

  const ParamView& get(const std::string& name) const;  // resolves checkpoint aliases
  bool contains(const std::string& name) const;
  void* device_ptr(const ParamView& param) const { return static_cast<char*>(buffer_.data()) + param.offset; }
  const std::vector<ParamView>& params() const { return params_; }
  size_t total_bytes() const { return buffer_.nbytes(); }
  // Size of the gradient / optimizer-state layout: the parameter layout with out-of-graph tensors cut out. Offsets
  // within a run of consecutive in-graph tensors keep their spacing, so one kernel launch covers the run in both.
  size_t grad_total_bytes() const { return grad_bytes_; }
  const std::unordered_map<std::string, std::string>& aliases() const { return aliases_; }

 private:
  const ParamView* find(const std::string& name) const;

  size_t grad_bytes_ = 0;
  std::vector<ParamView> params_;
  std::unordered_map<std::string, size_t> index_;
  std::unordered_map<std::string, std::string> aliases_;  // alias name -> stored name
  DeviceBuffer buffer_;
};

}  // namespace flashrt_train
