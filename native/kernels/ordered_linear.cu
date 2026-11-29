// The kernels of stated arithmetic (kernels/shared_arith) behind the engine's launch conventions.
#include "kernels/kernels.h"

#include "core/cuda_buffer.h"
#include "core/profile.h"
#include "kernels/shared_arith/linear.cuh"

#include <stdexcept>
#include <string>

namespace flashrt_train::kernels {

namespace {

cudaStream_t stream() { return static_cast<cudaStream_t>(::flashrt_train::compute_stream()); }

void check(cudaError_t err, const char* name) {
  if (err != cudaSuccess) throw std::runtime_error(std::string(name) + " launch failed: " + cudaGetErrorName(err));
}

}  // namespace

void linear_ordered_f32(const DTensor& x, const float* weight, const float* bias, float* out, int64_t rows, int64_t in_features, int64_t out_features,
                        int lanes) {
  if (x.numel() != rows * in_features) throw std::runtime_error("linear_ordered_f32: x must be [rows, in_features]");
  const ::flashrt_train::profile::Scope scope("op:", "linear_ordered_f32", rows * out_features);
  if (x.dtype == DType::F32) {
    check(shared_arith::linear_ordered(x.as<float>(), weight, bias, out, rows, static_cast<int>(in_features), static_cast<int>(out_features), lanes,
                                       stream()),
          "linear_ordered_f32");
  } else if (x.dtype == DType::BF16) {
    check(shared_arith::linear_ordered(x.as<uint16_t>(), weight, bias, out, rows, static_cast<int>(in_features), static_cast<int>(out_features),
                                       lanes, stream()),
          "linear_ordered_f32");
  } else {
    throw std::runtime_error("linear_ordered_f32: x must be f32 or bf16");
  }
}

}  // namespace flashrt_train::kernels
