// Where the AdamW step's time goes on bf16 state: the production kernel (exact ATen math with fp64 hyperparameters)
// vs the same update in float-only math vs the memory traffic alone (load and store the same four streams).
// Usage: bench_adamw [elements=1000000000] [reps=5]
#include <cuda_runtime_api.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

#include "core/cuda_buffer.h"
#include "kernels/kernels.h"

using namespace flashrt_train;

namespace {

constexpr int kBlock = 256;
constexpr int64_t kMaxGrid = 65535;

inline __host__ __device__ float load(uint16_t value) {
  union {
    uint32_t u;
    float f;
  } bits;
  bits.u = static_cast<uint32_t>(value) << 16;
  return bits.f;
}

inline __host__ __device__ uint16_t store(float value) {
  union {
    float f;
    uint32_t u;
  } bits;
  bits.f = value;
  const uint32_t exponent = (bits.u >> 23) & 0xff, mantissa = bits.u & 0x7fffff;
  const uint32_t out = ((bits.u >> 31) << 15) | (exponent << 7) | (mantissa >> 16);
  const uint32_t remainder = mantissa & 0xffff;
  const uint32_t round_up = (static_cast<uint32_t>(remainder > 0x8000) | (static_cast<uint32_t>(remainder == 0x8000) & (out & 1u))) &
                            static_cast<uint32_t>(exponent != 0xff);
  return static_cast<uint16_t>(out + round_up);
}

inline __host__ __device__ int64_t index(dim3 b, dim3 g, dim3 d, dim3 t) {
  return (static_cast<int64_t>(b.y) * g.x + b.x) * static_cast<int64_t>(d.x) + t.x;
}

template <typename Fn>
void launch(int64_t n, Fn&& fn) {
  const int64_t blocks = (n + kBlock - 1) / kBlock;
  const dim3 grid = blocks <= kMaxGrid ? dim3(static_cast<unsigned>(blocks))
                                       : dim3(static_cast<unsigned>(kMaxGrid), static_cast<unsigned>((blocks + kMaxGrid - 1) / kMaxGrid));
  fn(grid, dim3(kBlock));
  if (cudaGetLastError() != cudaSuccess) throw std::runtime_error("launch failed");
}

// Deterministic hash fill: symmetric values of the given scale, or non-negative ones for exp_avg_sq.
__global__ void k_fill(uint16_t* out, float scale, uint32_t seed, bool positive, int64_t n) {
  const int64_t i = index(blockIdx, gridDim, blockDim, threadIdx);
  if (i >= n) return;
  uint32_t h = static_cast<uint32_t>(i) * 2654435761u ^ seed;
  h ^= h >> 13;
  h *= 0x5bd1e995u;
  h ^= h >> 15;
  const float u = static_cast<float>(h & 0xffffff) / 16777216.0f;
  out[i] = store((positive ? u : u - 0.5f) * scale);
}

__global__ void k_float_math(uint16_t* param, const uint16_t* grad, uint16_t* exp_avg, uint16_t* exp_avg_sq, float grad_scale, float lr_wd,
                             float beta1, float one_minus_beta1, float beta2, float one_minus_beta2, float eps, float step_size, float bc2_sqrt,
                             int64_t n) {
  const int64_t i = index(blockIdx, gridDim, blockDim, threadIdx);
  if (i >= n) return;
  float p = load(param[i]);
  const float g = load(store(load(grad[i]) * grad_scale));
  float m = load(exp_avg[i]), v = load(exp_avg_sq[i]);
  p -= lr_wd * p;
  m = beta1 * m + one_minus_beta1 * g;
  v = beta2 * v + one_minus_beta2 * g * g;
  p -= step_size * m / (std::sqrt(v) / bc2_sqrt + eps);
  param[i] = store(p);
  exp_avg[i] = store(m);
  exp_avg_sq[i] = store(v);
}

__global__ void k_touch(uint16_t* param, const uint16_t* grad, uint16_t* exp_avg, uint16_t* exp_avg_sq, int64_t n) {
  const int64_t i = index(blockIdx, gridDim, blockDim, threadIdx);
  if (i >= n) return;
  const float g = load(grad[i]);
  param[i] = store(load(param[i]) + 0.0f * g);
  exp_avg[i] = store(load(exp_avg[i]) + 0.0f * g);
  exp_avg_sq[i] = store(load(exp_avg_sq[i]) + 0.0f * g);
}

}  // namespace

int main(int argc, char** argv) {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  const int64_t n = argc > 1 ? std::atoll(argv[1]) : 1000000000;
  const int reps = argc > 2 ? std::atoi(argv[2]) : 5;
  DeviceBuffer param(n * 2), grad(n * 2), m(n * 2), v(n * 2);
  auto* p16 = static_cast<uint16_t*>(param.data());
  auto* g16 = static_cast<uint16_t*>(grad.data());
  auto* m16 = static_cast<uint16_t*>(m.data());
  auto* v16 = static_cast<uint16_t*>(v.data());
  launch(n, [&](dim3 gr, dim3 bl) { k_fill<<<gr, bl>>>(p16, 0.05f, 1u, false, n); });
  launch(n, [&](dim3 gr, dim3 bl) { k_fill<<<gr, bl>>>(g16, 2e-3f, 2u, false, n); });
  launch(n, [&](dim3 gr, dim3 bl) { k_fill<<<gr, bl>>>(m16, 2e-4f, 3u, false, n); });
  launch(n, [&](dim3 gr, dim3 bl) { k_fill<<<gr, bl>>>(v16, 4e-8f, 4u, true, n); });
  cuda_synchronize();

  const double lr = 2.5e-5, beta1 = 0.9, beta2 = 0.95, eps = 1e-8, wd = 1e-10;
  const double bc1 = 1.0 - beta1, bc2_sqrt = std::sqrt(1.0 - beta2);
  const float scale = 0.140625f;
  auto time = [&](const char* name, auto&& run) {
    std::vector<double> ms;
    for (int r = 0; r < reps; ++r) {
      cuda_synchronize();
      const auto t0 = std::chrono::steady_clock::now();
      run();
      cuda_synchronize();
      ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    }
    std::sort(ms.begin(), ms.end());
    const double med = ms[ms.size() / 2];
    std::printf("%-34s median %8.2f ms  (%.2f ns/element, %.0f GB/s of state traffic)\n", name, med, med * 1e6 / n,
                14.0 * n / 1e9 / (med / 1e3));
  };
  std::printf("elements %lld (4 x %.2f GB bf16 streams), reps %d\n", static_cast<long long>(n), n * 2 / 1e9, reps);
  time("exact (production kernel)", [&] { kernels::adamw_step_bf16(p16, g16, m16, v16, n, scale, lr, beta1, beta2, eps, wd, bc1, bc2_sqrt); });
  time("float-only math", [&] {
    launch(n, [&](dim3 gr, dim3 bl) {
      k_float_math<<<gr, bl>>>(p16, g16, m16, v16, scale, float(lr * wd), float(beta1), float(1 - beta1), float(beta2), float(1 - beta2),
                                float(eps), float(lr / bc1), float(bc2_sqrt), n);
    });
  });
  time("memory traffic only", [&] { launch(n, [&](dim3 gr, dim3 bl) { k_touch<<<gr, bl>>>(p16, g16, m16, v16, n); }); });
  return 0;
}
