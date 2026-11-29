#include "core/tensor.h"

#include <cmath>
#include <cstring>
#include <stdexcept>

namespace flashrt_train {

size_t dtype_size(DType dtype) {
  switch (dtype) {
    case DType::BF16:
    case DType::F16:
      return 2;
    case DType::F32:
    case DType::I32:
      return 4;
    case DType::F64:
    case DType::I64:
      return 8;
    case DType::U8:
    case DType::BOOL:
      return 1;
  }
  throw std::runtime_error("unknown dtype");
}

const char* dtype_name(DType dtype) {
  switch (dtype) {
    case DType::BF16: return "BF16";
    case DType::F16: return "F16";
    case DType::F32: return "F32";
    case DType::F64: return "F64";
    case DType::I64: return "I64";
    case DType::I32: return "I32";
    case DType::U8: return "U8";
    case DType::BOOL: return "BOOL";
  }
  return "?";
}

DType dtype_from_safetensors(const std::string& name) {
  if (name == "BF16") return DType::BF16;
  if (name == "F16") return DType::F16;
  if (name == "F32") return DType::F32;
  if (name == "F64") return DType::F64;
  if (name == "I64") return DType::I64;
  if (name == "I32") return DType::I32;
  if (name == "U8") return DType::U8;
  if (name == "BOOL") return DType::BOOL;
  throw std::runtime_error("unsupported safetensors dtype: " + name);
}

int64_t numel(const std::vector<int64_t>& shape) {
  int64_t n = 1;
  for (int64_t d : shape) n *= d;
  return n;
}

std::string shape_str(const std::vector<int64_t>& shape) {
  std::string out = "[";
  for (size_t i = 0; i < shape.size(); ++i) {
    if (i) out += ", ";
    out += std::to_string(shape[i]);
  }
  return out + "]";
}

uint16_t f64_to_bf16(double value) {
  const uint16_t near = f32_to_bf16(static_cast<float>(value));
  if (!std::isfinite(value) || (near & 0x7f80u) == 0x7f80u) return near;  // not finite, or beyond the largest bf16
  // The fp32 rounding can sit on a bf16 tie the double is not on: the nearest code is `near` or one of its neighbours.
  // A bf16 value and the midpoint of two adjacent ones are exact in double, and so is the distance to a neighbour.
  const auto value_of = [](uint16_t code) { return static_cast<double>(bf16_to_f32(code)); };
  uint16_t best = near;
  double best_distance = std::fabs(value - value_of(near));
  for (const int step : {-1, 1}) {
    const int magnitude = (near & 0x7fff) + step;
    if (magnitude < 0 || magnitude >= 0x7f80) continue;
    const uint16_t code = static_cast<uint16_t>((near & 0x8000u) | static_cast<uint16_t>(magnitude));
    const double distance = std::fabs(value - value_of(code));
    if (distance < best_distance || (distance == best_distance && (code & 1u) == 0)) {
      best = code;
      best_distance = distance;
    }
  }
  return best;
}

uint16_t f32_to_bf16(float value) {
  uint32_t bits;
  std::memcpy(&bits, &value, sizeof(bits));
  const uint32_t sign = bits >> 31;
  const uint32_t exponent = (bits >> 23) & 0xff;
  const uint32_t mantissa = bits & 0x7fffff;
  uint32_t out = (sign << 15) | (exponent << 7) | (mantissa >> 16);
  if (exponent != 0xff) {
    const uint32_t remainder = mantissa & 0xffff;
    if (remainder > 0x8000 || (remainder == 0x8000 && (out & 1u))) {
      ++out;  // carry propagates into the exponent; 0xff exponent yields inf
    }
  }
  return static_cast<uint16_t>(out);
}

float bf16_to_f32(uint16_t value) {
  const uint32_t bits = static_cast<uint32_t>(value) << 16;
  float out;
  std::memcpy(&out, &bits, sizeof(out));
  return out;
}

}  // namespace flashrt_train
