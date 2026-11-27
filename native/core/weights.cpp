#include "core/weights.h"

#include "kernels/kernels.h"

#include <memory>
#include <stdexcept>
#include <vector>

#include "core/adapter.h"
#include "core/safetensors.h"

namespace flashrt_train {

void ModelWeights::refresh_shadows() {
  if (shadow_tasks_ == 0) return;
  kernels::cast_ranges_f32_to_bf16(static_cast<const float*>(buffer_.data()), static_cast<uint16_t*>(shadow_.data()),
                                   static_cast<const int64_t*>(shadow_begin_.data()), static_cast<const int64_t*>(shadow_end_.data()), shadow_tasks_);
}

ModelWeights ModelWeights::load(const std::string& safetensors_path, const OutOfGraphFn& out_of_graph, const ParamDTypeFn& dtype_for,
                                size_t alignment, const ShadowFn& shadow_for, const std::vector<std::string>& adapters) {
  std::vector<std::unique_ptr<SafetensorsFile>> files;
  files.push_back(std::make_unique<SafetensorsFile>(safetensors_path));
  for (const std::string& path : adapters) files.push_back(std::make_unique<SafetensorsFile>(path));
  const SafetensorsFile& file = *files.front();
  ModelWeights weights;
  // (file, entry) of every parameter in layout order: the checkpoint's tensors, then each adapter's under its engine names
  struct Source {
    const SafetensorsFile* file;
    const SafetensorsEntry* entry;
  };
  std::vector<Source> sources;

  size_t cursor = 0;
  for (size_t fi = 0; fi < files.size(); ++fi) {
    for (const auto& entry : files[fi]->entries()) {
      const std::string name = fi == 0 ? entry.name : adapter_param_name(entry.name);
      if (fi > 0 && !is_adapter_param(name)) throw std::runtime_error("ModelWeights: adapter tensor is not a LoRA factor: " + entry.name);
      if (weights.index_.count(name)) throw std::runtime_error("ModelWeights: duplicate parameter " + name);
      const DType dtype = dtype_for ? dtype_for(name, entry.dtype) : entry.dtype;
      if (dtype != entry.dtype && !((dtype == DType::BF16 && entry.dtype == DType::F32) || (dtype == DType::F32 && entry.dtype == DType::BF16))) {
        throw std::runtime_error("ModelWeights: can only convert between f32 and bf16 at load (" + name + ")");
      }
      const size_t nbytes = static_cast<size_t>(numel(entry.shape)) * dtype_size(dtype);
      cursor = (cursor + alignment - 1) / alignment * alignment;
      weights.index_[name] = weights.params_.size();
      const bool in_graph = !(out_of_graph && out_of_graph(name));
      weights.params_.push_back({name, dtype, entry.dtype, entry.shape, cursor, nbytes, in_graph, ParamView::kNoGrad});
      sources.push_back({files[fi].get(), &entry});
      cursor += nbytes;
    }
  }
  // Gradient layout: cut each out-of-graph tensor together with the padding up to the next tensor.
  size_t removed = 0;
  for (size_t i = 0; i < weights.params_.size(); ++i) {
    ParamView& p = weights.params_[i];
    const size_t next = i + 1 < weights.params_.size() ? weights.params_[i + 1].offset : cursor;
    if (p.in_graph) {
      p.grad_offset = p.offset - removed;
    } else {
      removed += next - p.offset;
    }
  }
  weights.grad_bytes_ = cursor - removed;
  // safetensors metadata stores tied parameters as {alias: stored_name}.
  for (const auto& [alias, stored] : file.metadata()) {
    if (weights.index_.count(stored) && !weights.index_.count(alias)) weights.aliases_[alias] = stored;
  }

  weights.buffer_ = DeviceBuffer(cursor);
  std::vector<uint8_t> converted;
  for (size_t i = 0; i < weights.params_.size(); ++i) {
    const ParamView& param = weights.params_[i];
    const SafetensorsFile& src_file = *sources[i].file;
    const SafetensorsEntry* entry = sources[i].entry;
    if (param.dtype == param.stored_dtype) {
      copy_host_to_device(weights.device_ptr(param), src_file.data(*entry), param.nbytes);
      continue;
    }
    const int64_t n = numel(param.shape);
    converted.resize(param.nbytes);
    if (param.dtype == DType::BF16) {  // f32 -> bf16, round to nearest even
      const auto* src = reinterpret_cast<const float*>(src_file.data(*entry));
      auto* dst = reinterpret_cast<uint16_t*>(converted.data());
      for (int64_t k = 0; k < n; ++k) dst[k] = f32_to_bf16(src[k]);
    } else {  // bf16 -> f32, exact
      const auto* src = reinterpret_cast<const uint16_t*>(src_file.data(*entry));
      auto* dst = reinterpret_cast<float*>(converted.data());
      for (int64_t k = 0; k < n; ++k) dst[k] = bf16_to_f32(src[k]);
    }
    copy_host_to_device(weights.device_ptr(param), converted.data(), param.nbytes);
  }
  cuda_synchronize();
  if (shadow_for) {
    std::vector<int64_t> begin, end;
    for (ParamView& p : weights.params_) {
      if (!shadow_for(p.name)) continue;
      if (p.dtype != DType::F32) throw std::runtime_error("ModelWeights: only fp32 parameters take a bf16 shadow (" + p.name + ")");
      p.shadow = true;
      begin.push_back(static_cast<int64_t>(p.offset / 4));
      end.push_back(static_cast<int64_t>((p.offset + p.nbytes) / 4));
    }
    if (!begin.empty()) {
      weights.shadow_ = DeviceBuffer(weights.buffer_.nbytes() / 2);
      weights.shadow_begin_ = DeviceBuffer(begin.size() * sizeof(int64_t));
      weights.shadow_end_ = DeviceBuffer(end.size() * sizeof(int64_t));
      copy_host_to_device(weights.shadow_begin_.data(), begin.data(), begin.size() * sizeof(int64_t));
      copy_host_to_device(weights.shadow_end_.data(), end.data(), end.size() * sizeof(int64_t));
      weights.shadow_tasks_ = static_cast<int64_t>(begin.size());
      weights.refresh_shadows();
      cuda_synchronize();
    }
  }
  return weights;
}

ModelWeights ModelWeights::from_host(const std::vector<HostTensor>& tensors, size_t alignment) {
  if (tensors.empty()) throw std::runtime_error("ModelWeights: no tensors");
  ModelWeights weights;
  size_t cursor = 0;
  for (const HostTensor& t : tensors) {
    if (!t.data) throw std::runtime_error("ModelWeights: tensor without values: " + t.name);
    if (weights.index_.count(t.name)) throw std::runtime_error("ModelWeights: duplicate parameter " + t.name);
    cursor = (cursor + alignment - 1) / alignment * alignment;
    const size_t nbytes = static_cast<size_t>(numel(t.shape)) * sizeof(float);
    weights.index_[t.name] = weights.params_.size();
    weights.params_.push_back({t.name, DType::F32, DType::F32, t.shape, cursor, nbytes, true, cursor});
    cursor += nbytes;
  }
  weights.grad_bytes_ = cursor;
  weights.buffer_ = DeviceBuffer(cursor);
  zero_device(weights.buffer_.data(), cursor);  // the padding between tensors
  for (size_t i = 0; i < tensors.size(); ++i) copy_host_to_device(weights.device_ptr(weights.params_[i]), tensors[i].data, weights.params_[i].nbytes);
  cuda_synchronize();
  return weights;
}

// Resolves a name against the stored names: as given, through the checkpoint's tied-parameter aliases, and without a
// leading "model." (checkpoints exported without the policy wrapper store the same tensors under the shorter names).
const ParamView* ModelWeights::find(const std::string& name) const {
  for (const std::string& candidate : {name, name.starts_with("model.") ? name.substr(6) : std::string()}) {
    if (candidate.empty()) continue;
    auto it = index_.find(candidate);
    if (it == index_.end()) {
      const auto alias = aliases_.find(candidate);
      if (alias != aliases_.end()) it = index_.find(alias->second);
    }
    if (it != index_.end()) return &params_[it->second];
  }
  return nullptr;
}

bool ModelWeights::contains(const std::string& name) const { return find(name) != nullptr; }

const ParamView& ModelWeights::get(const std::string& name) const {
  const ParamView* p = find(name);
  if (!p) throw std::runtime_error("unknown parameter: " + name);
  return *p;
}

}  // namespace flashrt_train
