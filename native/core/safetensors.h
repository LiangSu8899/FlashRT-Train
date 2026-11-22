#pragma once

#include <cstdint>
#include <functional>
#include <map>
#include <string>
#include <unordered_map>
#include <vector>

#include "core/tensor.h"

namespace flashrt_train {

struct SafetensorsEntry {
  std::string name;
  DType dtype;
  std::vector<int64_t> shape;
  uint64_t begin;  // offset relative to the data section
  uint64_t end;
};

// Read-only, mmap-backed safetensors file.
class SafetensorsFile {
 public:
  explicit SafetensorsFile(const std::string& path);
  ~SafetensorsFile();
  SafetensorsFile(const SafetensorsFile&) = delete;
  SafetensorsFile& operator=(const SafetensorsFile&) = delete;

  const std::string& path() const { return path_; }
  const std::vector<SafetensorsEntry>& entries() const { return entries_; }
  const std::map<std::string, std::string>& metadata() const { return metadata_; }
  const SafetensorsEntry* find(const std::string& name) const;
  const uint8_t* data(const SafetensorsEntry& entry) const { return map_ + data_start_ + entry.begin; }

 private:
  std::string path_;
  int fd_ = -1;
  size_t size_ = 0;
  uint8_t* map_ = nullptr;
  uint64_t data_start_ = 0;
  std::vector<SafetensorsEntry> entries_;
  std::unordered_map<std::string, size_t> index_;
  std::map<std::string, std::string> metadata_;
};

// A tensor to write: its bytes are read from `data` (host memory) when the file is written.
struct SafetensorsTensor {
  std::string name;
  DType dtype;
  std::vector<int64_t> shape;
  const void* data = nullptr;
};
// Writes a safetensors file: the header (tensors in the order given, data 8-byte aligned, `metadata` under
// "__metadata__") and the tensors' bytes. The tensors are written one after the other, so a caller may produce a
// tensor's bytes just before (write_safetensors with `produce` set: called with each tensor's index before its bytes
// are read, the tensor's data then valid until the next call).
void write_safetensors(const std::string& path, const std::vector<SafetensorsTensor>& tensors, const std::map<std::string, std::string>& metadata = {},
                       const std::function<void(size_t)>& produce = nullptr);

}  // namespace flashrt_train
