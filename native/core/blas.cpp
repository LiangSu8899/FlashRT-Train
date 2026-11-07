#include "core/blas.h"

#include <cublasLt.h>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

#include "core/profile.h"

namespace flashrt_train {
namespace {

void check_cublas(cublasStatus_t status, const char* what) {
  if (status != CUBLAS_STATUS_SUCCESS) {
    throw std::runtime_error(std::string(what) + " failed: cublas status " + std::to_string(static_cast<int>(status)));
  }
}

}  // namespace

// A cached cuBLASLt plan: descriptor, layouts, preference and the heuristic's algorithm for one call signature.
// The heuristic is deterministic for a given descriptor, so reusing its answer does not change results.
struct Blas::Plan {
  cublasLtMatmulDescOpaque_t* desc = nullptr;
  cublasLtMatrixLayoutOpaque_t* first = nullptr;
  cublasLtMatrixLayoutOpaque_t* second = nullptr;
  cublasLtMatrixLayoutOpaque_t* out = nullptr;
  cublasLtMatmulAlgo_t algo{};
  std::vector<cublasLtMatmulAlgo_t> candidates;  // the heuristic's ranked algorithms (autotune)
  bool tuned = false;
  size_t out_bytes = 0;  // the output layout's extent
  char label[96] = "";
  ~Plan() {
    if (desc) cublasLtMatmulDescDestroy(desc);
    if (first) cublasLtMatrixLayoutDestroy(first);
    if (second) cublasLtMatrixLayoutDestroy(second);
    if (out) cublasLtMatrixLayoutDestroy(out);
  }
};

namespace {

cudaDataType cuda_type(DType dtype) {
  switch (dtype) {
    case DType::BF16: return CUDA_R_16BF;
    case DType::F32: return CUDA_R_32F;
    default: throw std::runtime_error("Blas: operands must be bf16 or f32");
  }
}

// Column-major layout of rows x cols with leading dimension ld (the row pitch of the row-major matrix it views).
// PlanKey's dtype code: the operands' DType in the low bits, kOutF32Flag set when C is fp32 over bf16 operands.
constexpr int kDTypeMask = 0xff;
constexpr int kOutF32Flag = 0x100;

cublasLtMatrixLayoutOpaque_t* make_layout(DType dtype, int64_t rows, int64_t cols, int64_t ld, int64_t stride, int64_t batch) {
  cublasLtMatrixLayoutOpaque_t* layout = nullptr;
  check_cublas(cublasLtMatrixLayoutCreate(&layout, cuda_type(dtype), rows, cols, ld), "cublasLtMatrixLayoutCreate");
  if (batch > 1) {
    const int batch_count = static_cast<int>(batch);
    check_cublas(cublasLtMatrixLayoutSetAttribute(layout, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch_count, sizeof(batch_count)),
                 "batch count");
    check_cublas(cublasLtMatrixLayoutSetAttribute(layout, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stride, sizeof(stride)),
                 "batch stride");
  }
  return layout;
}

}  // namespace

Blas::Blas(size_t workspace_bytes) : workspace_(workspace_bytes) {
  check_cublas(cublasLtCreate(&handle_), "cublasLtCreate");
  if (const char* mode = std::getenv("FRT_TRAIN_GEMM_ALGO")) {
    if (std::strcmp(mode, "autotune") == 0) {
      autotune_ = true;
    } else if (std::strcmp(mode, "heuristic") != 0) {
      throw std::runtime_error("FRT_TRAIN_GEMM_ALGO must be heuristic or autotune");
    }
  }
  if (const char* log = std::getenv("FRT_TRAIN_GEMM_ALGO_LOG")) autotune_log_ = std::atoi(log) != 0;
}

Blas::~Blas() {
  plans_.clear();
  if (handle_) cublasLtDestroy(handle_);
}

Blas::Plan& Blas::plan(const PlanKey& key) {
  auto it = plans_.find(key);
  if (it != plans_.end()) return *it->second;
  const auto [kind, dtype_code, transpose_first, transpose_second, first_rows, first_cols, second_rows, second_cols, out_rows, out_cols,
              batch, has_bias, first_ld, second_ld, out_ld, first_stride, second_stride, out_stride] = key;
  (void)kind;
  // dtype_code: the operands' DType, plus kOutF32Flag when C is fp32 over bf16 operands
  const DType dtype = static_cast<DType>(dtype_code & kDTypeMask);
  const DType out_dtype = (dtype_code & kOutF32Flag) ? DType::F32 : dtype;
  auto plan = std::make_unique<Plan>();
  // CUBLAS_COMPUTE_32F accumulates in fp32 and, for f32 operands, computes in true fp32 (TF32 would be the _FAST_TF32 mode).
  check_cublas(cublasLtMatmulDescCreate(&plan->desc, CUBLAS_COMPUTE_32F, CUDA_R_32F), "cublasLtMatmulDescCreate");
  const cublasOperation_t op_first = transpose_first ? CUBLAS_OP_T : CUBLAS_OP_N;
  const cublasOperation_t op_second = transpose_second ? CUBLAS_OP_T : CUBLAS_OP_N;
  check_cublas(cublasLtMatmulDescSetAttribute(plan->desc, CUBLASLT_MATMUL_DESC_TRANSA, &op_first, sizeof(op_first)), "transa");
  check_cublas(cublasLtMatmulDescSetAttribute(plan->desc, CUBLASLT_MATMUL_DESC_TRANSB, &op_second, sizeof(op_second)), "transb");
  if (has_bias) {
    const cublasLtEpilogue_t epilogue = CUBLASLT_EPILOGUE_BIAS;
    check_cublas(cublasLtMatmulDescSetAttribute(plan->desc, CUBLASLT_MATMUL_DESC_EPILOGUE, &epilogue, sizeof(epilogue)), "epilogue");
    const cudaDataType bias_type = cuda_type(dtype);
    check_cublas(cublasLtMatmulDescSetAttribute(plan->desc, CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE, &bias_type, sizeof(bias_type)),
                 "bias dtype");
  }
  plan->first = make_layout(dtype, first_rows, first_cols, first_ld, first_stride, batch);
  plan->second = make_layout(dtype, second_rows, second_cols, second_ld, second_stride, batch);
  plan->out = make_layout(out_dtype, out_rows, out_cols, out_ld, out_stride, batch);

  cublasLtMatmulPreferenceOpaque_t* preference = nullptr;
  check_cublas(cublasLtMatmulPreferenceCreate(&preference), "cublasLtMatmulPreferenceCreate");
  const size_t workspace_bytes = workspace_.nbytes();
  check_cublas(cublasLtMatmulPreferenceSetAttribute(preference, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &workspace_bytes,
                                                    sizeof(workspace_bytes)),
               "set max workspace");
  constexpr int kAutotuneCandidates = 8;
  const bool tune = autotune_ && algo_rank_ == 0;
  const int requested = tune ? kAutotuneCandidates : algo_rank_ + 1;
  std::vector<cublasLtMatmulHeuristicResult_t> heuristics(requested);
  int found = 0;
  const cublasStatus_t status = cublasLtMatmulAlgoGetHeuristic(handle_, plan->desc, plan->first, plan->second, plan->out, plan->out,
                                                                preference, requested, heuristics.data(), &found);
  cublasLtMatmulPreferenceDestroy(preference);
  check_cublas(status, "cublasLtMatmulAlgoGetHeuristic");
  if (found == 0) throw std::runtime_error(std::string("no cublasLt algorithm for ") + dtype_name(dtype) + " matmul");
  plan->algo = heuristics[std::min(algo_rank_, found - 1)].algo;
  if (tune) {
    for (int i = 0; i < found; ++i) plan->candidates.push_back(heuristics[i].algo);
    const size_t elem = dtype_size(dtype);
    plan->out_bytes = static_cast<size_t>(std::max<int64_t>(out_ld * out_cols, batch > 1 ? out_stride * batch : 0)) * elem;
    std::snprintf(plan->label, sizeof(plan->label), "%s %c%c %lldx%lldx%lld batch %lld%s", dtype_name(dtype), transpose_first ? 'T' : 'N',
                  transpose_second ? 'T' : 'N', static_cast<long long>(out_rows), static_cast<long long>(out_cols),
                  static_cast<long long>(transpose_first ? first_rows : first_cols), static_cast<long long>(batch), has_bias ? " bias" : "");
  } else {
    plan->tuned = true;
  }
  auto& ref = *plan;
  plans_.emplace(key, std::move(plan));
  return ref;
}

void Blas::set_algo_rank(int rank) {
  if (rank == algo_rank_) return;
  algo_rank_ = rank;
  plans_.clear();
}

// Times every candidate on the call's own operands (three launches each, device events) and keeps the fastest. A call
// that accumulates into its output (beta != 0) is timed into scratch so the output is untouched; when no scratch can
// be had, such a shape keeps the heuristic's first choice.
Blas::Plan& Blas::tuned(Plan& p, const void* first, const void* second, void* out, const float* alpha, const float* beta) {
  if (p.tuned) return p;
  p.tuned = true;
  if (p.candidates.size() <= 1) return p;
  void* target = out;
  if (*beta != 0.0f) {
    if (tune_out_.nbytes() < p.out_bytes) {
      try {
        tune_out_ = DeviceBuffer(p.out_bytes);
      } catch (const std::exception&) {
        if (autotune_log_) std::fprintf(stderr, "frt gemm autotune: %s: no scratch for an accumulating call, heuristic kept\n", p.label);
        return p;
      }
    }
    target = tune_out_.data();
  }
  cudaStream_t stream = static_cast<cudaStream_t>(compute_stream());
  cudaEvent_t begin = nullptr, end = nullptr;
  cudaEventCreate(&begin);
  cudaEventCreate(&end);
  constexpr int kReps = 3;
  int best = -1;
  float best_ms = 0.0f, first_ms = 0.0f;
  for (size_t i = 0; i < p.candidates.size(); ++i) {
    const cublasLtMatmulAlgo_t& algo = p.candidates[i];
    if (cublasLtMatmul(handle_, p.desc, alpha, first, p.first, second, p.second, beta, target, p.out, target, p.out, &algo, workspace_.data(),
                       workspace_.nbytes(), stream) != CUBLAS_STATUS_SUCCESS) {
      continue;  // a candidate the heuristic ranked but this call cannot run
    }
    cudaEventRecord(begin, stream);
    for (int r = 0; r < kReps; ++r) {
      cublasLtMatmul(handle_, p.desc, alpha, first, p.first, second, p.second, beta, target, p.out, target, p.out, &algo, workspace_.data(),
                     workspace_.nbytes(), stream);
    }
    cudaEventRecord(end, stream);
    if (cudaEventSynchronize(end) != cudaSuccess) break;
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, begin, end);
    ms /= kReps;
    if (i == 0) first_ms = ms;
    if (best < 0 || ms < best_ms) {
      best = static_cast<int>(i);
      best_ms = ms;
    }
  }
  cudaEventDestroy(begin);
  cudaEventDestroy(end);
  if (best >= 0) p.algo = p.candidates[best];
  if (autotune_log_) {
    std::fprintf(stderr, "frt gemm autotune: %-40s rank %d  %.3f ms (rank 0: %.3f ms)\n", p.label, best, best_ms, first_ms);
  }
  return p;
}

void Blas::linear(DType dtype, const void* x, const void* weight, const void* bias, void* y, int64_t n, int64_t in_features,
                  int64_t out_features) {
  // Column-major view: W_cm = W^T (in x out), X_cm = x^T (in x n), Y_cm = y^T (out x n) = W_cm^T * X_cm.
  char label[96] = "";
  if (profile::enabled()) {
    std::snprintf(label, sizeof(label), "gemm.linear %lldx%lld rows=%lld%s%s", static_cast<long long>(in_features),
                  static_cast<long long>(out_features), static_cast<long long>(n), bias ? " bias" : "", dtype == DType::F32 ? " f32" : "");
  }
  const profile::Scope scope("op:", label);
  Plan& p = plan({0, static_cast<int>(dtype), true, false, in_features, out_features, in_features, n, out_features, n, 1, bias != nullptr,
                  in_features, in_features, out_features, in_features * out_features, in_features * n, out_features * n});
  if (bias) {
    check_cublas(cublasLtMatmulDescSetAttribute(p.desc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias, sizeof(bias)), "bias pointer");
  }
  const float alpha = 1.0f, beta = 0.0f;
  tuned(p, weight, x, y, &alpha, &beta);
  check_cublas(cublasLtMatmul(handle_, p.desc, &alpha, weight, p.first, x, p.second, &beta, y, p.out, y, p.out, &p.algo,
                              workspace_.data(), workspace_.nbytes(), static_cast<cudaStream_t>(compute_stream())),
               "cublasLtMatmul");
}

void Blas::matmul(DType dtype, bool transpose_a, const void* a, int64_t a_rows, int64_t a_cols, bool transpose_b, const void* b,
                  int64_t b_rows, int64_t b_cols, void* c, int64_t batch, float alpha, float beta) {
  const int64_t n = transpose_b ? b_rows : b_cols, m = transpose_a ? a_cols : a_rows;
  matmul(dtype, transpose_a, a, a_rows, a_cols, a_cols, a_rows * a_cols, transpose_b, b, b_rows, b_cols, b_cols, b_rows * b_cols, c, n, m * n,
         batch, alpha, beta);
}

void Blas::matmul(DType dtype, DType out_dtype, bool transpose_a, const void* a, int64_t a_rows, int64_t a_cols, int64_t a_pitch, int64_t a_stride,
                  bool transpose_b, const void* b, int64_t b_rows, int64_t b_cols, int64_t b_pitch, int64_t b_stride, void* c, int64_t c_pitch,
                  int64_t c_stride, int64_t batch, float alpha, float beta) {
  if (out_dtype != dtype && !(dtype == DType::BF16 && out_dtype == DType::F32)) throw std::runtime_error("matmul: unsupported output dtype");
  const int dtype_code = static_cast<int>(dtype) | (out_dtype != dtype ? kOutF32Flag : 0);
  const int64_t m = transpose_a ? a_cols : a_rows;
  const int64_t k = transpose_a ? a_rows : a_cols;
  const int64_t kb = transpose_b ? b_cols : b_rows;
  const int64_t n = transpose_b ? b_rows : b_cols;
  if (k != kb) throw std::runtime_error("matmul inner dimension mismatch");
  if (a_pitch < a_cols || b_pitch < b_cols || c_pitch < n) throw std::runtime_error("matmul pitch smaller than the row");
  const bool pitched = a_pitch != a_cols || b_pitch != b_cols || c_pitch != n;
  char label[96] = "";
  if (profile::enabled()) {
    std::snprintf(label, sizeof(label), "gemm.matmul %lldx%lldx%lld batch=%lld%s%s%s", static_cast<long long>(m),
                  static_cast<long long>(k), static_cast<long long>(n), static_cast<long long>(batch), beta != 0.0f ? " acc" : "",
                  dtype == DType::F32 ? " f32" : out_dtype == DType::F32 ? " f32out" : "", pitched ? " pitched" : "");
  }
  const profile::Scope scope("op:", label);
  // Column-major: C_cm (n x m) = op(B_cm) * op(A_cm), where X_cm = X^T and op flags carry over unchanged; a row-major
  // matrix's row pitch is its column-major view's leading dimension.
  Plan& p = plan({1, dtype_code, transpose_b, transpose_a, b_cols, b_rows, a_cols, a_rows, n, m, batch, false, b_pitch, a_pitch,
                  c_pitch, b_stride, a_stride, c_stride});
  tuned(p, b, a, c, &alpha, &beta);
  check_cublas(cublasLtMatmul(handle_, p.desc, &alpha, b, p.first, a, p.second, &beta, c, p.out, c, p.out, &p.algo,
                              workspace_.data(), workspace_.nbytes(), static_cast<cudaStream_t>(compute_stream())),
               "cublasLtMatmul");
}

}  // namespace flashrt_train
