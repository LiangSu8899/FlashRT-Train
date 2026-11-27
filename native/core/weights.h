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
  bool shadow = false; // has a bf16 copy (ModelWeights::shadow_ptr)
};

// Every tensor of the checkpoint names a parameter that stays outside the training graph (PyTorch leaves its grad None).
using OutOfGraphFn = std::function<bool(const std::string& name)>;
// The dtype a parameter is held in on the device, given its name and the dtype the checkpoint stores it in (the host's
// precision profile: e.g. a checkpoint stored in f32 loaded into a bf16 model keeps a few parameters in f32). Values are
// converted on the host, f32 -> bf16 with round-to-nearest-even like `Tensor.to(bfloat16)`.
using ParamDTypeFn = std::function<DType(const std::string& name, DType stored)>;
// Parameters that also get a bf16 copy (a host that trains fp32 parameters under bf16 autocast feeds its linears bf16
// casts of them); the copies live in a second buffer with the fp32 layout halved and are refreshed with the fp32 values.
using ShadowFn = std::function<bool(const std::string& name)>;

// A parameter given in host memory rather than read from a checkpoint (ModelWeights::from_host).
struct HostTensor {
  std::string name;
  std::vector<int64_t> shape;
  const float* data = nullptr;  // fp32, numel(shape) values
};

// All parameters of a checkpoint in one contiguous device allocation, in file order: one gradient buffer and one
// optimizer-state buffer of the same layout serve every parameter, so the clip and the optimizer run as a few launches.
class ModelWeights {
 public:
  // `adapters`: further safetensors files whose tensors follow the checkpoint's in the layout (a PEFT LoRA adapter's
  // low-rank pairs), under their engine names (core/adapter.h adapter_param_name).
  static ModelWeights load(const std::string& safetensors_path, const OutOfGraphFn& out_of_graph = {}, const ParamDTypeFn& dtype_for = {},
                           size_t alignment = 64, const ShadowFn& shadow_for = {}, const std::vector<std::string>& adapters = {});

  // The same layout over fp32 tensors handed over in host memory, in the order given, every one in the training graph
  // (a small head that has no checkpoint of its own).
  static ModelWeights from_host(const std::vector<HostTensor>& tensors, size_t alignment = 64);

  const ParamView& get(const std::string& name) const;  // resolves checkpoint aliases
  bool contains(const std::string& name) const;
  void* device_ptr(const ParamView& param) const { return static_cast<char*>(buffer_.data()) + param.offset; }
  // The parameter's bf16 shadow (null when it has none). Every shadowed parameter is fp32.
  const uint16_t* shadow_ptr(const ParamView& param) const {
    return param.shadow ? reinterpret_cast<const uint16_t*>(static_cast<char*>(shadow_.data()) + param.offset / 2) : nullptr;
  }
  bool has_shadows() const { return shadow_.nbytes() > 0; }
  // Recomputes every shadow from the fp32 values (after an optimizer step), on the compute stream.
  void refresh_shadows();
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
  DeviceBuffer shadow_;                      // bf16 copies, fp32 layout halved
  DeviceBuffer shadow_begin_, shadow_end_;   // element ranges of the shadowed parameters (device, for refresh_shadows)
  int64_t shadow_tasks_ = 0;
};

}  // namespace flashrt_train
