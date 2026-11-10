#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <tuple>

#include "core/cuda_buffer.h"
#include "core/tensor.h"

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

  // y[n, out] = x[n, in] * weight[out, in]^T (+ bias[out]). Operands, bias and output share `dtype` (BF16 or F32); the
  // accumulation is fp32 in both cases (torch semantics; F32 runs as true fp32, never TF32).
  void linear(DType dtype, const void* x, const void* weight, const void* bias, void* y, int64_t n, int64_t in_features,
              int64_t out_features);
  void linear_bf16(const void* x, const void* weight, const void* bias, void* y, int64_t n, int64_t in_features,
                   int64_t out_features) {
    linear(DType::BF16, x, weight, bias, y, n, in_features, out_features);
  }

  // Strided-batched row-major C[i] = alpha * op(A[i]) * op(B[i]) + beta * C[i]; operands and C in `dtype`, fp32 compute.
  // a_rows/a_cols and b_rows/b_cols are the stored (untransposed) shapes of one batch element.
  void matmul(DType dtype, bool transpose_a, const void* a, int64_t a_rows, int64_t a_cols, bool transpose_b, const void* b,
              int64_t b_rows, int64_t b_cols, void* c, int64_t batch, float alpha = 1.0f, float beta = 0.0f);
  // The same with explicit row pitches (elements between consecutive rows of a stored matrix) and batch strides
  // (elements between consecutive batch elements): the packed form has pitch = cols and stride = rows * cols. A pitch
  // that keeps every row 16-byte aligned lets cuBLASLt use its aligned kernels where the packed shape would not.
  void matmul(DType dtype, bool transpose_a, const void* a, int64_t a_rows, int64_t a_cols, int64_t a_pitch, int64_t a_stride,
              bool transpose_b, const void* b, int64_t b_rows, int64_t b_cols, int64_t b_pitch, int64_t b_stride, void* c,
              int64_t c_pitch, int64_t c_stride, int64_t batch, float alpha = 1.0f, float beta = 0.0f) {
    matmul(dtype, dtype, transpose_a, a, a_rows, a_cols, a_pitch, a_stride, transpose_b, b, b_rows, b_cols, b_pitch, b_stride, c, c_pitch, c_stride,
           batch, alpha, beta);
  }
  // The same with C in `out_dtype` (BF16 operands with F32 output: the fp32 accumulator stored unrounded, the same
  // kernels as the bf16 output); beta scales an fp32 C.
  void matmul(DType dtype, DType out_dtype, bool transpose_a, const void* a, int64_t a_rows, int64_t a_cols, int64_t a_pitch, int64_t a_stride,
              bool transpose_b, const void* b, int64_t b_rows, int64_t b_cols, int64_t b_pitch, int64_t b_stride, void* c, int64_t c_pitch,
              int64_t c_stride, int64_t batch, float alpha = 1.0f, float beta = 0.0f);
  void matmul_bf16(bool transpose_a, const void* a, int64_t a_rows, int64_t a_cols, bool transpose_b, const void* b,
                   int64_t b_rows, int64_t b_cols, void* c, int64_t batch, float alpha = 1.0f, float beta = 0.0f) {
    matmul(DType::BF16, transpose_a, a, a_rows, a_cols, transpose_b, b, b_rows, b_cols, c, batch, alpha, beta);
  }

  size_t cached_plans() const { return plans_.size(); }

  // Use the rank-th heuristic algorithm (0 = best) for subsequent calls. Different algorithms compute the same product
  // with a different fp32 accumulation order; tests use this to measure that source of rounding noise.
  void set_algo_rank(int rank);
  int algo_rank() const { return algo_rank_; }
  // Autotune: the first call of each shape times the heuristic's candidate algorithms and keeps the fastest (a different
  // fp32 accumulation order than the heuristic's first choice, the same way an algo-rank swap is; the choice can differ
  // between processes). Off by default; FRT_TRAIN_GEMM_ALGO=autotune turns it on at construction,
  // FRT_TRAIN_GEMM_ALGO_LOG=1 prints every choice.
  void set_autotune(bool on) { autotune_ = on; }
  bool autotune() const { return autotune_; }
  // Width invariance: every call runs the algorithm the heuristic picks for its operator at a reference width (a
  // linear's row count; a batched product's row count and batch), whatever the call's own width. cuBLASLt's first
  // choice changes with the row count (tile, split-K), and with it the fp32 accumulation order of every row; one
  // algorithm computes a row the same way in any GEMM (tests/native/probe_row_invariance.cpp), so a sample's result
  // no longer depends on the batch it is computed in: a rollout at one width and a training batch at another are the
  // same bits. It covers the calls that compute a row from a row (every forward product, the backward's input
  // gradients); the backward's sums over rows (weight gradients) belong to a batch and keep the per-shape choice.
  // A call the reference algorithm cannot run is an error, never a fallback. Off by default (the training
  // step's digests are those of the heuristic); FRT_TRAIN_GEMM_ALGO=invariant turns it on at construction.
  void set_invariant(bool on, int64_t reference_rows = kReferenceRows, int64_t reference_batch = kReferenceBatch);
  bool invariant() const { return invariant_; }
  static constexpr int64_t kReferenceRows = 2048, kReferenceBatch = 8;

 private:
  struct Plan;
  // (kind, dtype, transpose first, transpose second, first rows, first cols, second rows, second cols, out rows, out cols,
  //  batch, has bias) in cuBLAS column-major terms.
  // kind, dtype, transposes, shapes (first, second, out), batch, bias, pitches (first, second, out), batch strides
  using PlanKey = std::tuple<int, int, bool, bool, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, bool, int64_t, int64_t, int64_t,
                             int64_t, int64_t, int64_t>;

  Plan& plan(const PlanKey& key);
  // The plan after its first-call autotune (a no-op unless autotune is on): times the candidates with these operands.
  Plan& tuned(Plan& p, const void* first, const void* second, void* out, const float* alpha, const float* beta);

  // The reference algorithm of a plan's operator family (the plan's key with the width fields cleared).
  void pin_reference(Plan& p, const PlanKey& key);

  cublasLtContext* handle_ = nullptr;
  int algo_rank_ = 0;
  bool autotune_ = false, autotune_log_ = false;
  bool invariant_ = false;
  int64_t reference_rows_ = kReferenceRows, reference_batch_ = kReferenceBatch;
  struct Family;
  std::map<PlanKey, std::unique_ptr<Family>> families_;
  DeviceBuffer workspace_;
  DeviceBuffer tune_out_;  // autotune: scratch output when the call accumulates into its output
  std::map<PlanKey, std::unique_ptr<Plan>> plans_;
};

}  // namespace flashrt_train
