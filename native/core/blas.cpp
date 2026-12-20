#include "core/blas.h"

#include "kernels/kernels.h"

#include <cublasLt.h>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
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
  // same sums (Blas::set_same_sums): the family's reference algorithm, and whether the plan's first call is to come
  cublasLtMatmulAlgo_t reference{};
  bool verify = false;
  // few rows (Blas::set_few_rows): 0 the first call is to come, 1 the kernel's, -1 the library's
  int few = 0;
  int few_order = 0;  // the kernel's order of sums that gives the pinned algorithm's bytes
  int few_shape = 0;  // its launch shape, the fastest timed at the first call
  // the call's shape in cuBLAS's column-major terms, for the check of the first rows
  int dtype_code = 0;
  int64_t second_rows = 0, out_rows = 0, out_cols = 0, second_ld = 0, out_ld = 0;
  char label[96] = "";
  ~Plan() {
    if (desc) cublasLtMatmulDescDestroy(desc);
    if (first) cublasLtMatrixLayoutDestroy(first);
    if (second) cublasLtMatrixLayoutDestroy(second);
    if (out) cublasLtMatrixLayoutDestroy(out);
  }
};

// The algorithm of an operator family at the reference width (Blas::set_invariant).
struct Blas::Family {
  cublasLtMatmulAlgo_t algo{};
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

namespace {
constexpr size_t kMaxWorkspaceBytes = size_t{1} << 30;  // past this a pinned algorithm's workspace is refused
}  // namespace

void Blas::grow_workspace(size_t bytes) {
  const size_t rounded = (bytes + (size_t{16} << 20) - 1) / (size_t{16} << 20) * (size_t{16} << 20);
  DeviceBuffer larger(rounded);
  retired_workspaces_.push_back(std::move(workspace_));
  workspace_ = std::move(larger);
}

Blas::Blas(size_t workspace_bytes) : selection_workspace_bytes_(workspace_bytes), workspace_(workspace_bytes) {
  check_cublas(cublasLtCreate(&handle_), "cublasLtCreate");
  if (const char* mode = std::getenv("FRT_TRAIN_GEMM_ALGO")) {
    if (std::strcmp(mode, "autotune") == 0) {
      autotune_ = true;
    } else if (std::strcmp(mode, "invariant") == 0) {
      invariant_ = true;
    } else if (std::strcmp(mode, "heuristic") != 0) {
      throw std::runtime_error("FRT_TRAIN_GEMM_ALGO must be heuristic, autotune or invariant");
    }
  }
  if (const char* log = std::getenv("FRT_TRAIN_GEMM_ALGO_LOG")) autotune_log_ = std::atoi(log) != 0;
  if (const char* rows = std::getenv("FRT_TRAIN_GEMM_FEW_ROWS")) {
    few_rows_ = std::atoll(rows);
    if (few_rows_ < 0) throw std::runtime_error("FRT_TRAIN_GEMM_FEW_ROWS must not be negative");
  }
  if (const char* width = std::getenv("FRT_TRAIN_GEMM_REFERENCE_WIDTH")) {
    reference_width_ = std::atoll(width);
    if (reference_width_ < 0) throw std::runtime_error("FRT_TRAIN_GEMM_REFERENCE_WIDTH must not be negative");
  }
  if (const char* rows = std::getenv("FRT_TRAIN_GEMM_PRODUCT_REFERENCE_ROWS")) {
    product_reference_rows_ = std::atoll(rows);
    if (product_reference_rows_ <= 0) throw std::runtime_error("FRT_TRAIN_GEMM_PRODUCT_REFERENCE_ROWS must be positive");
  }
  if (const char* rows = std::getenv("FRT_TRAIN_GEMM_MIN_REFERENCE_ROWS")) {
    min_reference_rows_ = std::atoll(rows);
    if (min_reference_rows_ <= 0) throw std::runtime_error("FRT_TRAIN_GEMM_MIN_REFERENCE_ROWS must be positive");
  }
}

Blas::~Blas() {
  plans_.clear();
  families_.clear();
  if (handle_) cublasLtDestroy(handle_);
}

namespace {

// An algorithm's configuration: cuBLASLt's id, tile, stages, split-K, reduction scheme, swizzle, custom option, inner
// shape and cluster (each attribute read at the size cuBLASLt reports for it)
long long algo_attribute(const cublasLtMatmulAlgo_t& algo, cublasLtMatmulAlgoConfigAttributes_t which) {
  size_t size = 0;
  cublasLtMatmulAlgoConfigGetAttribute(&algo, which, nullptr, 0, &size);
  uint64_t value = 0;
  if (size == 0 || size > sizeof(value) || cublasLtMatmulAlgoConfigGetAttribute(&algo, which, &value, size, &size) != CUBLAS_STATUS_SUCCESS) return -1;
  return size == 2 ? static_cast<int16_t>(value) : size == 4 ? static_cast<int32_t>(value) : static_cast<long long>(value);
}

// Whether two algorithms sum along the inner dimension in the same order (Blas::set_same_sums)
bool same_sums(const cublasLtMatmulAlgo_t& a, const cublasLtMatmulAlgo_t& b) {
  for (const auto which : {CUBLASLT_ALGO_CONFIG_ID, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, CUBLASLT_ALGO_CONFIG_INNER_SHAPE_ID,
                           CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION, CUBLASLT_ALGO_CONFIG_CLUSTER_SHAPE_ID})
    if (algo_attribute(a, which) != algo_attribute(b, which)) return false;
  if (algo_attribute(a, CUBLASLT_ALGO_CONFIG_SPLITK_NUM) > 1)  // (where the inner dimension is cut may follow the tile)
    for (const auto which : {CUBLASLT_ALGO_CONFIG_TILE_ID, CUBLASLT_ALGO_CONFIG_STAGES_ID})
      if (algo_attribute(a, which) != algo_attribute(b, which)) return false;
  return true;
}

std::string describe_algo(const cublasLtMatmulAlgo_t& algo) {
  auto attribute = [&](cublasLtMatmulAlgoConfigAttributes_t which) { return algo_attribute(algo, which); };
  char line[160];
  std::snprintf(line, sizeof(line), "id %lld tile %lld stages %lld split-k %lld reduction %lld swizzle %lld custom %lld inner %lld cluster %lld",
                attribute(CUBLASLT_ALGO_CONFIG_ID), attribute(CUBLASLT_ALGO_CONFIG_TILE_ID), attribute(CUBLASLT_ALGO_CONFIG_STAGES_ID),
                attribute(CUBLASLT_ALGO_CONFIG_SPLITK_NUM), attribute(CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME), attribute(CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING),
                attribute(CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION), attribute(CUBLASLT_ALGO_CONFIG_INNER_SHAPE_ID), attribute(CUBLASLT_ALGO_CONFIG_CLUSTER_SHAPE_ID));
  return line;
}

}  // namespace

std::string Blas::describe_references() const {
  std::string text;
  for (const auto& [key, family] : families_) {
    const auto [kind, dtype_code, transpose_first, transpose_second, first_rows, first_cols, second_rows, unit, out_rows, unused_cols, unused_batch,
                has_bias, first_ld, second_ld, out_ld, unused_a, unused_b, unused_c] = key;
    (void)unused_cols, (void)unused_batch, (void)unused_a, (void)unused_b, (void)unused_c, (void)first_ld, (void)second_ld, (void)out_ld;
    char line[160];
    std::snprintf(line, sizeof(line), "%s %s%s %c%c %lldx%lld * %lld (out %lld%s%s): ",
                  kind == kLinear ? "linear" : kind == kProduct ? "product" : kind == kLinearInputGrad ? "input-grad" : "packed",
                  (dtype_code & kDTypeMask) == static_cast<int>(DType::BF16) ? "bf16" : "f32", (dtype_code & kOutF32Flag) ? "->f32" : "",
                  transpose_first ? 'T' : 'N', transpose_second ? 'T' : 'N', static_cast<long long>(first_rows), static_cast<long long>(first_cols),
                  static_cast<long long>(second_rows), static_cast<long long>(out_rows), unit > 0 ? (", unit " + std::to_string(unit)).c_str() : "",
                  has_bias ? ", bias" : "");
    text += line + describe_algo(family->algo) + "\n";
  }
  return text;
}

std::string Blas::describe_plans() const {
  std::string text;
  for (const auto& [signature, plan] : plans_) {
    const auto& [key, unit] = signature;
    const int kind = std::get<0>(key), dtype_code = std::get<1>(key);
    char line[160];
    std::snprintf(line, sizeof(line), "%s %s%s %c%c %lldx%lld * %lldx%lld (out %lldx%lld, batch %lld%s): ",
                  kind == kLinear ? "linear" : kind == kProduct ? "product" : kind == kLinearInputGrad ? "input-grad" : "packed",
                  (dtype_code & kDTypeMask) == static_cast<int>(DType::BF16) ? "bf16" : "f32", (dtype_code & kOutF32Flag) ? "->f32" : "",
                  std::get<2>(key) ? 'T' : 'N', std::get<3>(key) ? 'T' : 'N', static_cast<long long>(std::get<4>(key)), static_cast<long long>(std::get<5>(key)),
                  static_cast<long long>(std::get<6>(key)), static_cast<long long>(std::get<7>(key)), static_cast<long long>(std::get<8>(key)),
                  static_cast<long long>(std::get<9>(key)), static_cast<long long>(std::get<10>(key)), unit > 0 ? (", unit " + std::to_string(unit)).c_str() : "");
    text += line + describe_algo(plan->algo) + "\n";
  }
  return text;
}

void Blas::set_invariant(bool on) {
  if (on == invariant_) return;
  invariant_ = on;
  plans_.clear();
  families_.clear();
}

void Blas::set_invariant(bool on, int64_t reference_rows, int64_t reference_batch) {
  if (reference_rows <= 0 || reference_batch <= 0) throw std::runtime_error("Blas::set_invariant: the reference width must be positive");
  if (on == invariant_ && reference_rows == reference_rows_ && reference_rows == product_reference_rows_ && reference_batch == reference_batch_) return;
  invariant_ = on;
  reference_rows_ = product_reference_rows_ = reference_rows;
  reference_batch_ = reference_batch;
  plans_.clear();
  families_.clear();
}

void Blas::set_same_sums(int64_t from_rows, SameSums control) {
  if (from_rows < 0) throw std::runtime_error("Blas::set_same_sums: the row count must not be negative");
  if (from_rows == same_sums_from_ && control == same_sums_control_) return;
  same_sums_from_ = from_rows;
  same_sums_control_ = control;
  plans_.clear();  // (the families stay: the reference algorithms do not change)
}

void Blas::set_reference_width(int64_t samples) {
  if (samples < 0) throw std::runtime_error("Blas::set_reference_width: the width must not be negative");
  if (samples == reference_width_) return;
  reference_width_ = samples;
  plans_.clear();
  families_.clear();
}

// A linear's rows per sample under a reference width; 0: the fixed reference (not invariant, no reference width, a
// batched product, the sample count unknown or not dividing the rows).
int64_t Blas::width_unit(const PlanKey& key) const {
  if (!invariant_ || reference_width_ <= 0 || samples_ <= 0 || std::get<0>(key) == kProduct || std::get<0>(key) == kPackedProduct) return 0;
  if (unit_rows_ > 0) return unit_rows_;  // declared (UnitScope)
  const int64_t rows = std::get<9>(key);
  return rows % samples_ == 0 ? rows / samples_ : 0;
}

// The plan's algorithm becomes its family's: the heuristic's choice for the same operator at the reference. For a
// linear with a unit that is its own layout at `reference_width_` samples (unit * width rows); else `reference_rows_`
// rows (the column count of the second operand and of the output in cuBLAS's column-major terms: a linear's rows, a
// batched product's query rows) and, for a batched product, `reference_batch_` elements on packed strides.
void Blas::pin_reference(Plan& p, const PlanKey& key, int64_t unit) {
  const auto [kind, dtype_code, transpose_first, transpose_second, first_rows, first_cols, second_rows, second_cols, out_rows, out_cols,
              batch, has_bias, first_ld, second_ld, out_ld, first_stride, second_stride, out_stride] = key;
  (void)transpose_first, (void)transpose_second;
  // the family: the operator, that is the call without its width (row count, batch, strides), and a linear's unit (one
  // weight shape can serve two row structures, e.g. one row per sample and the action tokens: two families)
  const PlanKey family_key{kind, dtype_code, transpose_first, transpose_second, first_rows, first_cols, second_rows, unit, out_rows, 0,
                           0, has_bias, first_ld, second_ld, out_ld, 0, 0, 0};
  (void)second_cols, (void)first_stride, (void)second_stride, (void)out_stride;
  auto it = families_.find(family_key);
  if (it == families_.end()) {
    const DType dtype = static_cast<DType>(dtype_code & kDTypeMask);
    const DType out_dtype = (dtype_code & kOutF32Flag) ? DType::F32 : dtype;
    // a linear under the unit rule: its own layout at the reference width; else the fixed reference rows (and, for a
    // batched product, the fixed reference batch: its row count is not one number per operator, a joint attention
    // and its two halves are the same operator)
    const int64_t ref_rows = unit > 0 ? std::max(unit * reference_width_, min_reference_rows_) : kind == kProduct ? product_reference_rows_ : reference_rows_;
    const int64_t ref_batch = kind == kProduct || kind == kPackedProduct ? reference_batch_ : 1;
    cublasLtMatrixLayoutOpaque_t* first = make_layout(dtype, first_rows, first_cols, first_ld, first_ld * first_cols, ref_batch);
    cublasLtMatrixLayoutOpaque_t* second = make_layout(dtype, second_rows, ref_rows, second_ld, second_ld * ref_rows, ref_batch);
    cublasLtMatrixLayoutOpaque_t* out = make_layout(out_dtype, out_rows, ref_rows, out_ld, out_ld * ref_rows, ref_batch);
    cublasLtMatmulPreferenceOpaque_t* preference = nullptr;
    check_cublas(cublasLtMatmulPreferenceCreate(&preference), "cublasLtMatmulPreferenceCreate");
    const size_t workspace_bytes = selection_workspace_bytes_;
    check_cublas(cublasLtMatmulPreferenceSetAttribute(preference, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &workspace_bytes, sizeof(workspace_bytes)),
                 "set max workspace");
    std::vector<cublasLtMatmulHeuristicResult_t> heuristics(algo_rank_ + 1);
    int found = 0;
    const cublasStatus_t status =
        cublasLtMatmulAlgoGetHeuristic(handle_, p.desc, first, second, out, out, preference, algo_rank_ + 1, heuristics.data(), &found);
    cublasLtMatmulPreferenceDestroy(preference);
    cublasLtMatrixLayoutDestroy(first);
    cublasLtMatrixLayoutDestroy(second);
    cublasLtMatrixLayoutDestroy(out);
    check_cublas(status, "cublasLtMatmulAlgoGetHeuristic (reference width)");
    if (found == 0) throw std::runtime_error("invariant GEMM: no cublasLt algorithm at the reference width");
    auto family = std::make_unique<Family>();
    family->algo = heuristics[std::min(algo_rank_, found - 1)].algo;
    it = families_.emplace(family_key, std::move(family)).first;
  }
  cublasLtMatmulHeuristicResult_t check{};
  const cublasStatus_t status = cublasLtMatmulAlgoCheck(handle_, p.desc, p.first, p.second, p.out, p.out, &it->second->algo, &check);
  if (status != CUBLAS_STATUS_SUCCESS || check.workspaceSize > kMaxWorkspaceBytes) {
    throw std::runtime_error("invariant GEMM: the reference algorithm cannot run a call of " + std::to_string(out_cols) + " rows, batch " +
                             std::to_string(batch) + " (" + std::to_string(out_rows) + " outputs per row, cublas status " +
                             std::to_string(static_cast<int>(status)) + ", workspace " + std::to_string(check.workspaceSize) + " of at most " +
                             std::to_string(kMaxWorkspaceBytes) + " bytes); no fallback");
  }
  // the pinned algorithm is the call's whatever it needs: a long call's workspace can exceed the one it was chosen under
  if (check.workspaceSize > workspace_.nbytes()) grow_workspace(check.workspaceSize);
  p.algo = it->second->algo;
  p.candidates.clear();
  p.tuned = true;
  // same sums: a long call's own ranked algorithms, the first that sums as the reference does (checked at its first call)
  if (same_sums_from_ > 0 && out_cols >= same_sums_from_ && batch == 1 && !transpose_second) {
    constexpr int kCandidates = 16;
    cublasLtMatmulPreferenceOpaque_t* preference = nullptr;
    check_cublas(cublasLtMatmulPreferenceCreate(&preference), "cublasLtMatmulPreferenceCreate");
    const size_t workspace_bytes = selection_workspace_bytes_;
    check_cublas(cublasLtMatmulPreferenceSetAttribute(preference, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &workspace_bytes, sizeof(workspace_bytes)),
                 "set max workspace");
    std::vector<cublasLtMatmulHeuristicResult_t> ranked(kCandidates);
    int found = 0;
    const cublasStatus_t ranked_status = cublasLtMatmulAlgoGetHeuristic(handle_, p.desc, p.first, p.second, p.out, p.out, preference, kCandidates, ranked.data(), &found);
    cublasLtMatmulPreferenceDestroy(preference);
    for (int i = 0; ranked_status == CUBLAS_STATUS_SUCCESS && i < found; ++i) {
      const cublasLtMatmulHeuristicResult_t& r = ranked[static_cast<size_t>(i)];
      if (r.state != CUBLAS_STATUS_SUCCESS || r.workspaceSize > selection_workspace_bytes_) continue;
      if (same_sums_control_ == SameSums::kChecked && !same_sums(r.algo, it->second->algo)) continue;
      if (describe_algo(r.algo) != describe_algo(it->second->algo)) {  // (the same configuration: nothing to change)
        p.reference = it->second->algo;
        p.algo = r.algo;
        p.verify = same_sums_control_ != SameSums::kUnchecked;
        if (autotune_log_)
          std::fprintf(stderr, "frt gemm same sums: %lld outputs a row, %lld rows: %s for the reference's %s\n", static_cast<long long>(out_rows),
                       static_cast<long long>(out_cols), describe_algo(r.algo).c_str(), describe_algo(it->second->algo).c_str());
        p.dtype_code = dtype_code;
        p.second_rows = second_rows;
        p.out_rows = out_rows;
        p.out_cols = out_cols;
        p.second_ld = second_ld;
        p.out_ld = out_ld;
      }
      break;
    }
  }
}

void Blas::verify_same_sums(Plan& p, const void* first, const void* second, void* out, const float* alpha, const float* beta) {
  p.verify = false;
  cudaStream_t stream = static_cast<cudaStream_t>(compute_stream());
  cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
  if (*beta != 0.0f || cudaStreamIsCapturing(stream, &capture) != cudaSuccess || capture != cudaStreamCaptureStatusNone) {
    p.algo = p.reference;  // (no check here: the reference's algorithm for good)
    check_cublas(cublasLtMatmul(handle_, p.desc, alpha, first, p.first, second, p.second, beta, out, p.out, out, p.out, &p.algo, workspace_.data(),
                                workspace_.nbytes(), stream),
                 "cublasLtMatmul");
    return;
  }
  const DType dtype = static_cast<DType>(p.dtype_code & kDTypeMask);
  const DType out_dtype = (p.dtype_code & kOutF32Flag) ? DType::F32 : dtype;
  const size_t elem = dtype_size(out_dtype);
  const int64_t k = std::min<int64_t>(p.out_cols, 64);
  check_cublas(cublasLtMatmul(handle_, p.desc, alpha, first, p.first, second, p.second, beta, out, p.out, out, p.out, &p.algo, workspace_.data(),
                              workspace_.nbytes(), stream),
               "cublasLtMatmul (same sums)");
  // the first k rows with the reference's algorithm, into scratch
  DeviceBuffer scratch(static_cast<size_t>(p.out_ld * k) * elem);
  cublasLtMatrixLayoutOpaque_t* second_k = make_layout(dtype, p.second_rows, k, p.second_ld, p.second_ld * k, 1);
  cublasLtMatrixLayoutOpaque_t* out_k = make_layout(out_dtype, p.out_rows, k, p.out_ld, p.out_ld * k, 1);
  const cublasStatus_t status = cublasLtMatmul(handle_, p.desc, alpha, first, p.first, second, second_k, beta, scratch.data(), out_k, scratch.data(), out_k,
                                               &p.reference, workspace_.data(), workspace_.nbytes(), stream);
  cublasLtMatrixLayoutDestroy(second_k);
  cublasLtMatrixLayoutDestroy(out_k);
  check_cublas(status, "cublasLtMatmul (same sums, the reference's first rows)");
  std::vector<uint8_t> got(static_cast<size_t>((k - 1) * p.out_ld + p.out_rows) * elem), want(got.size());  // (the last column without its pitch)
  if (cudaStreamSynchronize(stream) != cudaSuccess || cudaMemcpy(got.data(), out, got.size(), cudaMemcpyDeviceToHost) != cudaSuccess ||
      cudaMemcpy(want.data(), scratch.data(), want.size(), cudaMemcpyDeviceToHost) != cudaSuccess)
    throw std::runtime_error("Blas: the same-sums check's copies failed");
  bool same = true;
  for (int64_t c = 0; c < k && same; ++c)  // (a column's first out_rows elements: the rest of the pitch is not the call's)
    same = std::memcmp(got.data() + static_cast<size_t>(c * p.out_ld) * elem, want.data() + static_cast<size_t>(c * p.out_ld) * elem,
                       static_cast<size_t>(p.out_rows) * elem) == 0;
  if (!same) {
    std::fprintf(stderr, "frt gemm same sums: %lld outputs a row, %lld rows: the ranked algorithm's bits are not the reference's; the reference's kept\n",
                 static_cast<long long>(p.out_rows), static_cast<long long>(p.out_cols));
    p.algo = p.reference;
    check_cublas(cublasLtMatmul(handle_, p.desc, alpha, first, p.first, second, p.second, beta, out, p.out, out, p.out, &p.algo, workspace_.data(),
                                workspace_.nbytes(), stream),
                 "cublasLtMatmul (same sums, the reference again)");
  }
}

bool Blas::few_rows_call(Plan& p, const void* weight, const void* x, void* y, int64_t rows, int64_t in, int64_t out, bool f32_out) {
  if (few_rows_ <= 0 || rows > few_rows_ || !invariant_ || p.few < 0 || p.verify) return false;
  if ((reinterpret_cast<uintptr_t>(weight) | reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(y)) % 16 != 0) return false;
  if (p.few == 1) {
    kernels::few_rows_linear_bf16(static_cast<const uint16_t*>(x), static_cast<const uint16_t*>(weight), y, rows, in, out, f32_out, p.few_order, p.few_shape);
    return true;
  }
  // the first call: the shape and the pinned algorithm's family (id 6 sums along the inner dimension in one chain, the
  // kernel's order 0; id 31 slices it over two warps, order 1; no other family is taken), then the bytes
  const long long family = algo_attribute(p.algo, CUBLASLT_ALGO_CONFIG_ID);
  const int order = family == 6 ? 0 : family == 31 ? 1 : -1;
  if (!kernels::few_rows_linear_fits(rows, in, out) || algo_attribute(p.algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM) > 1 || order < 0) {
    p.few = -1;
    return false;
  }
  cudaStream_t stream = static_cast<cudaStream_t>(compute_stream());
  cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
  if (cudaStreamIsCapturing(stream, &capture) != cudaSuccess || capture != cudaStreamCaptureStatusNone) return false;  // (checked at a later call)
  const size_t bytes = static_cast<size_t>(rows * out) * (f32_out ? 4 : 2);
  DeviceBuffer scratch(bytes), mine(bytes);
  const float alpha = 1.0f, beta = 0.0f;
  // the kernel's bytes against the library's for the call's rows and for two sets of rows of a wide range of magnitudes
  // (where the call's own may round alike in another order of sums)
  auto same_bytes = [&](const void* rows_in) {
    check_cublas(cublasLtMatmul(handle_, p.desc, &alpha, weight, p.first, rows_in, p.second, &beta, scratch.data(), p.out, scratch.data(), p.out, &p.algo,
                                workspace_.data(), workspace_.nbytes(), stream),
                 "cublasLtMatmul (few rows, the pinned algorithm)");
    kernels::few_rows_linear_bf16(static_cast<const uint16_t*>(rows_in), static_cast<const uint16_t*>(weight), mine.data(), rows, in, out, f32_out, order);
    std::vector<uint8_t> a(bytes), b(bytes);
    if (cudaStreamSynchronize(stream) != cudaSuccess || cudaMemcpy(a.data(), scratch.data(), bytes, cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(b.data(), mine.data(), bytes, cudaMemcpyDeviceToHost) != cudaSuccess)
      throw std::runtime_error("Blas: the few rows check's copies failed");
    return std::memcmp(a.data(), b.data(), bytes) == 0;
  };
  bool same = same_bytes(x);
  for (uint64_t seed = 1; same && seed <= 2; ++seed) {
    std::vector<uint16_t> host(static_cast<size_t>(rows * in));
    uint64_t state = 0x2545f4914f6cdd1dull * seed ^ static_cast<uint64_t>(rows * 131 + in * 7 + out);
    for (uint16_t& v : host) {
      state ^= state << 13;
      state ^= state >> 7;
      state ^= state << 17;
      const float e = static_cast<float>((state >> 20) & 0xffff) / 65536.0f * 16.0f - 8.0f;  // magnitudes 2^-8 .. 2^8
      v = f32_to_bf16(((state >> 63) ? -1.0f : 1.0f) * std::exp2(e));
    }
    DeviceBuffer wide(host.size() * 2);
    copy_host_to_device(wide.data(), host.data(), host.size() * 2);
    same = same_bytes(wide.data());
  }
  if (same) {
    // the same bits: the faster of the library and the kernel's launch shapes, each timed with the cache emptied before
    // (a decode step reads every weight from memory), and kept for the plan; y holds the kernel's output, the same bytes
    DeviceBuffer flush(size_t{96} << 20);
    void* start = nullptr;
    void* end = nullptr;
    check_cuda(cudaEventCreate(reinterpret_cast<cudaEvent_t*>(&start)), "cudaEventCreate");
    check_cuda(cudaEventCreate(reinterpret_cast<cudaEvent_t*>(&end)), "cudaEventCreate");
    auto time_us = [&](const std::function<void()>& call) {
      double total = 0.0;
      for (int rep = 0; rep < 6; ++rep) {
        check_cuda(cudaMemsetAsync(flush.data(), rep, flush.nbytes(), stream), "cudaMemsetAsync (few rows, the cache emptied)");
        check_cuda(cudaEventRecord(static_cast<cudaEvent_t>(start), stream), "cudaEventRecord");
        call();
        check_cuda(cudaEventRecord(static_cast<cudaEvent_t>(end), stream), "cudaEventRecord");
        check_cuda(cudaEventSynchronize(static_cast<cudaEvent_t>(end)), "cudaEventSynchronize");
        float ms = 0.0f;
        check_cuda(cudaEventElapsedTime(&ms, static_cast<cudaEvent_t>(start), static_cast<cudaEvent_t>(end)), "cudaEventElapsedTime");
        if (rep > 0) total += ms * 1000.0;  // (the first a warm-up)
      }
      return total / 5;
    };
    const double library = time_us([&] {
      check_cublas(cublasLtMatmul(handle_, p.desc, &alpha, weight, p.first, x, p.second, &beta, scratch.data(), p.out, scratch.data(), p.out, &p.algo,
                                  workspace_.data(), workspace_.nbytes(), stream),
                   "cublasLtMatmul (few rows, timed)");
    });
    double best = library;
    int best_shape = -1;
    const char* forced = std::getenv("FRT_TRAIN_GEMM_FEW_SHAPE");
    for (int shape = 0; shape < kernels::kFewRowsShapes; ++shape) {
      if (order == 0 && shape >= 4) continue;
      if (forced != nullptr && std::atoi(forced) != shape) continue;
      double t = 0.0;
      try {
        t = time_us([&] {
          kernels::few_rows_linear_bf16(static_cast<const uint16_t*>(x), static_cast<const uint16_t*>(weight), y, rows, in, out, f32_out, order, shape);
        });
      } catch (const kernels::FewRowsShapeDoesNotFit&) {
        continue;
      }
      if (t < best || forced != nullptr) best = t, best_shape = shape;
    }
    cudaEventDestroy(static_cast<cudaEvent_t>(start));
    cudaEventDestroy(static_cast<cudaEvent_t>(end));
    if (best_shape < 0) {
      p.few = -1;
      check_cuda(cudaMemcpyAsync(y, scratch.data(), bytes, cudaMemcpyDeviceToDevice, stream), "cudaMemcpyAsync (few rows, the library's)");
      check_cuda(cudaStreamSynchronize(stream), "cudaStreamSynchronize");
    } else {
      p.few = 1;
      p.few_order = order;
      p.few_shape = best_shape;
      kernels::few_rows_linear_bf16(static_cast<const uint16_t*>(x), static_cast<const uint16_t*>(weight), y, rows, in, out, f32_out, order, best_shape);
      check_cuda(cudaStreamSynchronize(stream), "cudaStreamSynchronize");
    }
    if (autotune_log_)
      std::fprintf(stderr, "frt gemm few rows: %lld rows, %lld -> %lld%s: the kernel's bits in order %d are the pinned algorithm's (%s); library %.1f us, %s\n",
                   static_cast<long long>(rows), static_cast<long long>(in), static_cast<long long>(out), f32_out ? " f32" : "", order, describe_algo(p.algo).c_str(),
                   library, best_shape < 0 ? "the library kept" : ("the kernel's shape " + std::to_string(best_shape) + " " + std::to_string(best) + " us").c_str());
    return true;
  }
  p.few = -1;
  if (autotune_log_)
    std::fprintf(stderr, "frt gemm few rows: %lld rows, %lld -> %lld%s: the kernel's bits are not the pinned algorithm's (%s); the library's kept\n",
                 static_cast<long long>(rows), static_cast<long long>(in), static_cast<long long>(out), f32_out ? " f32" : "", describe_algo(p.algo).c_str());
  check_cublas(cublasLtMatmul(handle_, p.desc, &alpha, weight, p.first, x, p.second, &beta, y, p.out, y, p.out, &p.algo, workspace_.data(), workspace_.nbytes(), stream),
               "cublasLtMatmul (few rows, the library's)");  // (the call's own rows: the checks' last may have been the wide ones)
  check_cuda(cudaStreamSynchronize(stream), "cudaStreamSynchronize");  // (the buffers go)
  return true;
}

Blas::Plan& Blas::plan(const PlanKey& key) {
  // a plan belongs to its call shape and, under a reference width, to its rows per sample: one shape can be two row
  // structures (r rows of one sample each, or one sample's r rows), and they are different families
  const int64_t unit = width_unit(key);
  auto it = plans_.find({key, unit});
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
  const size_t workspace_bytes = selection_workspace_bytes_;
  check_cublas(cublasLtMatmulPreferenceSetAttribute(preference, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &workspace_bytes,
                                                    sizeof(workspace_bytes)),
               "set max workspace");
  // Row families: a linear, or a product whose first operand is not transposed, computes every row of its output from
  // one row of that operand. A product with the first operand transposed (the backward's sums over rows: weight and
  // key/value gradients) contracts the rows instead; its result is a batch's by nature and it keeps its own choice.
  if (invariant_ && !((kind == kProduct || kind == kPackedProduct) && transpose_second)) {
    if (autotune_) throw std::runtime_error("Blas: invariant and autotune are exclusive (autotune picks per shape and per process)");
    pin_reference(*plan, key, unit);
    auto& pinned = *plan;
    plans_.emplace(std::make_pair(key, unit), std::move(plan));
    return pinned;
  }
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
  plans_.emplace(std::make_pair(key, unit), std::move(plan));
  return ref;
}

void Blas::set_algo_rank(int rank) {
  if (rank == algo_rank_) return;
  algo_rank_ = rank;
  plans_.clear();
  families_.clear();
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
  if (profile::labels()) {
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
  if (bias == nullptr && dtype == DType::BF16 && few_rows_call(p, weight, x, y, n, in_features, out_features, false)) return;
  if (p.verify) return verify_same_sums(p, weight, x, y, &alpha, &beta);
  check_cublas(cublasLtMatmul(handle_, p.desc, &alpha, weight, p.first, x, p.second, &beta, y, p.out, y, p.out, &p.algo,
                              workspace_.data(), workspace_.nbytes(), static_cast<cudaStream_t>(compute_stream())),
               "cublasLtMatmul");
}

void Blas::matmul(DType dtype, bool transpose_a, const void* a, int64_t a_rows, int64_t a_cols, bool transpose_b, const void* b,
                  int64_t b_rows, int64_t b_cols, void* c, int64_t batch, float alpha, float beta) {
  const int64_t n = transpose_b ? b_rows : b_cols, m = transpose_a ? a_cols : a_rows;
  product(kPackedProduct, dtype, dtype, transpose_a, a, a_rows, a_cols, a_cols, a_rows * a_cols, transpose_b, b, b_rows, b_cols, b_cols, b_rows * b_cols,
          c, n, m * n, batch, alpha, beta);
}

void Blas::matmul(DType dtype, DType out_dtype, bool transpose_a, const void* a, int64_t a_rows, int64_t a_cols, int64_t a_pitch, int64_t a_stride,
                  bool transpose_b, const void* b, int64_t b_rows, int64_t b_cols, int64_t b_pitch, int64_t b_stride, void* c, int64_t c_pitch,
                  int64_t c_stride, int64_t batch, float alpha, float beta) {
  product(kProduct, dtype, out_dtype, transpose_a, a, a_rows, a_cols, a_pitch, a_stride, transpose_b, b, b_rows, b_cols, b_pitch, b_stride, c, c_pitch,
          c_stride, batch, alpha, beta);
}

void Blas::linear_input_grad(DType dtype, const void* dy, const void* weight, void* dx, int64_t n, int64_t in_features, int64_t out_features,
                             float beta) {
  product(kLinearInputGrad, dtype, dtype, false, dy, n, out_features, out_features, n * out_features, false, weight, out_features, in_features,
          in_features, out_features * in_features, dx, in_features, n * in_features, 1, 1.0f, beta);
}

void Blas::product(int kind, DType dtype, DType out_dtype, bool transpose_a, const void* a, int64_t a_rows, int64_t a_cols, int64_t a_pitch,
                   int64_t a_stride, bool transpose_b, const void* b, int64_t b_rows, int64_t b_cols, int64_t b_pitch, int64_t b_stride, void* c,
                   int64_t c_pitch, int64_t c_stride, int64_t batch, float alpha, float beta) {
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
  if (profile::labels()) {
    std::snprintf(label, sizeof(label), "%s %lldx%lldx%lld batch=%lld%s%s%s", kind == kLinearInputGrad ? "gemm.linear_dx" : "gemm.matmul", static_cast<long long>(m),
                  static_cast<long long>(k), static_cast<long long>(n), static_cast<long long>(batch), beta != 0.0f ? " acc" : "",
                  dtype == DType::F32 ? " f32" : out_dtype == DType::F32 ? " f32out" : "", pitched ? " pitched" : "");
  }
  const profile::Scope scope("op:", label);
  // Column-major: C_cm (n x m) = op(B_cm) * op(A_cm), where X_cm = X^T and op flags carry over unchanged; a row-major
  // matrix's row pitch is its column-major view's leading dimension.
  Plan& p = plan({kind, dtype_code, transpose_b, transpose_a, b_cols, b_rows, a_cols, a_rows, n, m, batch, false, b_pitch, a_pitch,
                  c_pitch, b_stride, a_stride, c_stride});
  tuned(p, b, a, c, &alpha, &beta);
  // y = x w^T of one batch, packed: a row of y from a row of x (the rollout's products kept as fp32 sums)
  if (kind == kProduct && batch == 1 && !transpose_a && transpose_b && dtype == DType::BF16 && alpha == 1.0f && beta == 0.0f && a_pitch == a_cols &&
      b_pitch == b_cols && c_pitch == n && few_rows_call(p, b, a, c, m, k, n, out_dtype == DType::F32))
    return;
  if (p.verify) return verify_same_sums(p, b, a, c, &alpha, &beta);
  check_cublas(cublasLtMatmul(handle_, p.desc, &alpha, b, p.first, a, p.second, &beta, c, p.out, c, p.out, &p.algo,
                              workspace_.data(), workspace_.nbytes(), static_cast<cudaStream_t>(compute_stream())),
               "cublasLtMatmul");
}

}  // namespace flashrt_train
