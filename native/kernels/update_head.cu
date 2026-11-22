// The head of an update: a row's logits to the gradient of a loss at them, when the gradient is a multiple of the
// row's distribution plus a few entries (a policy-gradient loss on a sampled token, with or without a centering term
// over a short list of tokens).
#include "kernels/kernels.h"

#include <cuda_bf16.h>
#include <cuda_runtime_api.h>

#include <cstdint>
#include <stdexcept>
#include <string>

#include "core/cuda_buffer.h"

namespace flashrt_train {
namespace kernels {
namespace {

constexpr int kThreads = 256;

void check_launch(const char* name) {
  const cudaError err = cudaGetLastError();
  if (err != cudaSuccess) throw std::runtime_error(std::string(name) + " launch failed: " + cudaGetErrorName(err));
}

dim3 grid_for(int64_t count) {
  const int64_t blocks = (count + kThreads - 1) / kThreads;
  if (blocks <= 65535) return dim3(static_cast<unsigned>(blocks));
  return dim3(65535u, static_cast<unsigned>((blocks + 65534) / 65535));
}

__device__ __forceinline__ int64_t index_of() {
  return (static_cast<int64_t>(blockIdx.y) * gridDim.x + blockIdx.x) * kThreads + threadIdx.x;
}

__global__ void scaled_softmax_kernel(const float* z, const float* lse, const float* coef, uint16_t* out, int64_t width, int64_t count) {
  const int64_t i = index_of();
  if (i >= count) return;
  const int64_t row = i / width;
  out[i] = __bfloat16_as_ushort(__float2bfloat16_rn(coef[row] * expf(z[i] - lse[row])));
}

__global__ void put_values_kernel(uint16_t* out, const int64_t* at, const uint16_t* values, int64_t count) {
  const int64_t i = index_of();
  if (i < count) out[at[i]] = values[i];
}

}  // namespace

void scaled_softmax_rows_f32_to_bf16(const float* z, const float* lse, const float* coef, uint16_t* out, int64_t rows, int64_t width) {
  const int64_t count = rows * width;
  if (count == 0) return;
  scaled_softmax_kernel<<<grid_for(count), kThreads, 0, static_cast<cudaStream_t>(compute_stream())>>>(z, lse, coef, out, width, count);
  check_launch("scaled_softmax_rows_f32_to_bf16");
}

void put_values_bf16(uint16_t* out, const int64_t* at, const uint16_t* values, int64_t n) {
  if (n == 0) return;
  put_values_kernel<<<grid_for(n), kThreads, 0, static_cast<cudaStream_t>(compute_stream())>>>(out, at, values, n);
  check_launch("put_values_bf16");
}

}  // namespace kernels
}  // namespace flashrt_train
