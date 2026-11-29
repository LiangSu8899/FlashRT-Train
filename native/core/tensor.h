#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace flashrt_train {

enum class DType : uint8_t { BF16, F16, F32, F64, I64, I32, U8, BOOL };

size_t dtype_size(DType dtype);
const char* dtype_name(DType dtype);
DType dtype_from_safetensors(const std::string& name);

int64_t numel(const std::vector<int64_t>& shape);
std::string shape_str(const std::vector<int64_t>& shape);

// Non-owning view of a device tensor (storage lives in an Arena or a DeviceBuffer).
struct DTensor {
  void* data = nullptr;
  std::vector<int64_t> shape;
  DType dtype = DType::BF16;

  int64_t numel() const { return flashrt_train::numel(shape); }
  size_t nbytes() const { return static_cast<size_t>(numel()) * dtype_size(dtype); }
  template <typename T>
  T* as() const { return static_cast<T*>(data); }
};

// Host-side bfloat16 conversions (round-to-nearest-even on the dropped float32 mantissa bits).
uint16_t f32_to_bf16(float value);
// The bf16 code nearest to a double, ties to even: one rounding (through fp32 it would be two).
uint16_t f64_to_bf16(double value);
float bf16_to_f32(uint16_t value);

}  // namespace flashrt_train
