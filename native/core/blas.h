#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <tuple>

#include "core/cuda_buffer.h"

struct cublasLtContext;

namespace flashrt_train {

// cuBLASLt wrapper. All shapes are row-major (PyTorch layout). Descriptors, layouts and heuristic algorithms are
// cached per call signature.
class Blas {
 public:
  explicit Blas(size_t workspace_bytes = 64u << 20);
  ~Blas();
  Blas(const Blas&) = delete;
  Blas& operator=(const Blas&) = delete;

  // y[n, out] = x[n, in] * weight[out, in]^T (+ bias[out]); bf16 operands, fp32 compute (torch semantics).
  void linear_bf16(const void* x, const void* weight, const void* bias, void* y, int64_t n, int64_t in_features,
                   int64_t out_features);

  // Strided-batched row-major C[i] = alpha * op(A[i]) * op(B[i]) + beta * C[i], bf16 operands, fp32 compute.
  // a_rows/a_cols and b_rows/b_cols are the stored (untransposed) shapes of one batch element.
  void matmul_bf16(bool transpose_a, const void* a, int64_t a_rows, int64_t a_cols, bool transpose_b, const void* b,
                   int64_t b_rows, int64_t b_cols, void* c, int64_t batch, float alpha = 1.0f, float beta = 0.0f);

  size_t cached_plans() const { return plans_.size(); }

  // Use the rank-th heuristic algorithm (0 = best) for subsequent calls. Different algorithms compute the same product
  // with a different fp32 accumulation order; tests use this to measure that source of rounding noise.
  void set_algo_rank(int rank);
  int algo_rank() const { return algo_rank_; }

 private:
  struct Plan;
  // (kind, transpose first, transpose second, first rows, first cols, second rows, second cols, out rows, out cols,
  //  batch, has bias) in cuBLAS column-major terms.
  using PlanKey = std::tuple<int, bool, bool, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, bool>;

  Plan& plan(const PlanKey& key);

  cublasLtContext* handle_ = nullptr;
  int algo_rank_ = 0;
  DeviceBuffer workspace_;
  std::map<PlanKey, std::unique_ptr<Plan>> plans_;
};

}  // namespace flashrt_train
