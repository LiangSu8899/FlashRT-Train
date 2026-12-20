#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "core/cuda_buffer.h"
#include "core/tensor.h"
#include "targets/target.h"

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

  // dx[n, in] = dy[n, out] * weight[out, in] + beta * dx: a linear's input gradient. A row of it comes from a row of
  // dy alone, like the linear's own rows, and its row count is the linear's: under a reference width it is pinned the
  // way the linear is (its rows per sample at that width), not at the batched products' fixed reference, which is a
  // shape of thousands of rows in batches and a poor choice for the few rows of a per-sample conditioning.
  void linear_input_grad(DType dtype, const void* dy, const void* weight, void* dx, int64_t n, int64_t in_features, int64_t out_features,
                         float beta = 0.0f);

  size_t cached_plans() const { return plans_.size(); }
  // The pinned algorithms (set_invariant), a line each: the operator (kind, operands' shapes in cuBLAS's column-major
  // terms, a linear's unit) and its algorithm's configuration (cuBLASLt's id, tile, stages, split-K, reduction scheme,
  // swizzle, custom option, inner shape, cluster). For probes and logs.
  std::string describe_references() const;
  // The cached plans the same way: each call signature's label and the algorithm it runs.
  std::string describe_plans() const;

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
  // algorithm computes a row the same way in any GEMM (benchmarks/native/probe_row_invariance.cpp), so a sample's result
  // no longer depends on the batch it is computed in: a rollout at one width and a training batch at another are the
  // same bits. It covers the calls that compute a row from a row (every forward product, the backward's input
  // gradients); the backward's sums over rows (weight gradients) belong to a batch and keep the per-shape choice.
  // A call the reference algorithm cannot run is an error, never a fallback. Off by default (the training
  // step's digests are those of the heuristic); FRT_TRAIN_GEMM_ALGO=invariant turns it on at construction.
  void set_invariant(bool on);
  // The same with the fixed reference given: `reference_rows` for every call pinned at it (a batched product's rows,
  // and a linear's when it has no unit) and `reference_batch` for the batched products.
  void set_invariant(bool on, int64_t reference_rows, int64_t reference_batch);
  bool invariant() const { return invariant_; }
  // Same sums (with invariance): a call of at least `from_rows` rows (of batch 1, its rows the second operand's
  // columns) runs, instead of its family's reference algorithm, the first of cuBLASLt's ranked algorithms for the call
  // itself whose sums along the inner dimension are the reference's: the same algorithm id, split-K, reduction
  // scheme, inner shape, custom option and cluster, and with split-K the same tile and stages too. A row's bits follow
  // that order, not the tile of outputs a block computes (benchmarks/native/probe_lm_reference_bits). The plan's first
  // call computes its first rows (up to 64) with the reference's algorithm as well and keeps the other only if they
  // are the same bits (else the reference's, with a line on stderr); a first call being captured into a graph, or
  // accumulating into its output, keeps the reference's. 0: off (the default). The controls are for tests: kAnySums
  // takes the first ranked algorithm whatever its sums (its first call's check then keeps the reference's where the
  // bits differ), kUnchecked the same without the check (the bits then differ where the sums do).
  enum class SameSums { kChecked, kAnySums, kUnchecked };
  void set_same_sums(int64_t from_rows, SameSums control = SameSums::kChecked);
  int64_t same_sums_from() const { return same_sums_from_; }
  // Few rows (with invariance): a call of at most `rows` rows that computes its rows from rows (a linear without bias,
  // or a product y = x w^T of one batch, packed, bf16 operands, alpha 1 and beta 0) whose pinned algorithm is of split-K
  // 1 and of a family whose order of sums the kernel takes (id 6: one chain along the inner dimension; id 31: two, the
  // dimension sliced over two warps) may run kernels::few_rows_linear_bf16 in that order. The plan's first call computes
  // the call both ways, on its own rows and on two sets of rows of a wide range of magnitudes (where its own may round
  // alike in another order), and takes the kernel only if every byte is the same, then the faster of the two by time
  // (lines on stderr under FRT_TRAIN_GEMM_ALGO_LOG); a first call being captured into a graph runs the library's and
  // leaves the check to a later call. 0: off. The default is the target's (kGemmFewRows; FRT_TRAIN_GEMM_FEW_ROWS).
  void set_few_rows(int64_t rows) { few_rows_ = rows; }
  int64_t few_rows() const { return few_rows_; }
  static constexpr int64_t kFewRows = target::kGemmFewRows;
  static constexpr int64_t kReferenceRows = target::kGemmReferenceRows, kReferenceBatch = target::kGemmReferenceBatch;
  // The reference rows of the strided-batch products (the matmuls with pitches: the language model's and the action
  // expert's attention). Their operators (Q K^T, P V and their gradients) run at very different row counts
  // under one algorithm: a training batch's joint rows, a rollout's prefix rows, and the action tokens' few rows of
  // every velocity evaluation, which is where most of the calls are. The algorithm picked for a few hundred rows runs
  // those at about the speed of their own choice and costs the long shapes some; the one picked for thousands of
  // rows does the opposite (benchmarks/native/bench_policy_attention times both by shape).
  // FRT_TRAIN_GEMM_PRODUCT_REFERENCE_ROWS sets it at construction.
  static constexpr int64_t kProductReferenceRows = target::kGemmProductReferenceRows;
  static constexpr int64_t kReferenceWidth = target::kGemmReferenceWidth;  // samples
  static constexpr int64_t kMinReferenceRows = target::kGemmMinReferenceRows;  // under a reference width: algorithms picked for fewer rows are
                                                   // special cases that do not run other row counts
  // The reference as a width in samples. With a reference width W and the sample count of the running step known
  // (set_samples), a linear over r rows per sample is pinned at r * W rows: the time conditioning (one row per
  // sample), the action expert (the action tokens) and the language model (the prefix) each get the algorithm of
  // their own row count at W samples instead of one fixed row count for all. A batched product keeps the fixed
  // reference: its row count is not one number per operator (a joint attention and its two halves are the same
  // operator and must stay one family). The rule assumes what holds for a model's forward: a linear's row count is
  // its rows per sample times the samples (a row count the sample count does not divide falls back to the fixed
  // reference). W = 0 is the fixed reference everywhere; the default is kReferenceWidth, and
  // FRT_TRAIN_GEMM_REFERENCE_WIDTH sets W at construction.
  void set_reference_width(int64_t samples);
  int64_t reference_width() const { return reference_width_; }
  // The number of samples the calls that follow compute (a step sets it on entry; 0: unknown).
  void set_samples(int64_t samples) { samples_ = samples; }
  // The sample count of the calls inside a scope, restored on exit: a loop that runs a product over a few samples at a
  // time declares each chunk's count, or the chunk's rows would be read as a batch's.
  class SampleScope {
   public:
    SampleScope(Blas& blas, int64_t samples) : blas_(blas), saved_(blas.samples_) { blas.samples_ = samples; }
    ~SampleScope() { blas_.samples_ = saved_; }
    SampleScope(const SampleScope&) = delete;
    SampleScope& operator=(const SampleScope&) = delete;

   private:
    Blas& blas_;
    int64_t saved_;
  };
  // The rows per sample the linears inside a scope are declared at, whatever row count they are called with: a pass
  // over part of a layout's rows (the policy schedule's prefix over the rows that hold tokens) runs the algorithms of
  // the whole layout, so what it computes for a row is what the whole pass computes for it. Without the declaration
  // the unit would be the rows computed, and with it the reference shape and the algorithm picked there.
  class UnitScope {
   public:
    UnitScope(Blas& blas, int64_t rows_per_sample) : blas_(blas), saved_(blas.unit_rows_) { blas.unit_rows_ = rows_per_sample; }
    ~UnitScope() { blas_.unit_rows_ = saved_; }
    UnitScope(const UnitScope&) = delete;
    UnitScope& operator=(const UnitScope&) = delete;

   private:
    Blas& blas_;
    int64_t saved_;
  };

 private:
  struct Plan;
  // (kind, dtype, transpose first, transpose second, first rows, first cols, second rows, second cols, out rows, out cols,
  //  batch, has bias) in cuBLAS column-major terms.
  // kind, dtype, transposes, shapes (first, second, out), batch, bias, pitches (first, second, out), batch strides
  using PlanKey = std::tuple<int, int, bool, bool, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, bool, int64_t, int64_t, int64_t,
                             int64_t, int64_t, int64_t>;

  // kinds of a plan: a linear, a (batched) product, a linear's input gradient (a product pinned as a linear)
  // and a packed product (the first matmul above: products that are not the strided-batch attention's, pinned at the
  // fixed reference rows like a linear without a unit; the pitched matmuls are pinned at the products' own)
  static constexpr int kLinear = 0, kProduct = 1, kLinearInputGrad = 2, kPackedProduct = 3;
  void product(int kind, DType dtype, DType out_dtype, bool transpose_a, const void* a, int64_t a_rows, int64_t a_cols, int64_t a_pitch,
               int64_t a_stride, bool transpose_b, const void* b, int64_t b_rows, int64_t b_cols, int64_t b_pitch, int64_t b_stride, void* c,
               int64_t c_pitch, int64_t c_stride, int64_t batch, float alpha, float beta);
  Plan& plan(const PlanKey& key);
  // The plan after its first-call autotune (a no-op unless autotune is on): times the candidates with these operands.
  Plan& tuned(Plan& p, const void* first, const void* second, void* out, const float* alpha, const float* beta);
  // A same-sums plan's first call (see set_same_sums), made here: the call with its algorithm, its first rows with the
  // reference's into scratch, compared; the reference's kept (and the call made again with it) when they differ.
  void verify_same_sums(Plan& p, const void* first, const void* second, void* out, const float* alpha, const float* beta);
  // A call of few rows by the kernel when its plan takes it (see set_few_rows); false: the caller runs the library's.
  // weight: the plan's first operand, x the second (cuBLAS's order).
  bool few_rows_call(Plan& p, const void* weight, const void* x, void* y, int64_t rows, int64_t in, int64_t out, bool f32_out);

  // The reference algorithm of a plan's operator family (the plan's key with the width fields cleared, and a linear's
  // rows per sample under a reference width).
  void pin_reference(Plan& p, const PlanKey& key, int64_t unit);
  int64_t width_unit(const PlanKey& key) const;

  cublasLtContext* handle_ = nullptr;
  int algo_rank_ = 0;
  bool autotune_ = false, autotune_log_ = false;
  bool invariant_ = false;
  int64_t reference_rows_ = kReferenceRows, reference_batch_ = kReferenceBatch, product_reference_rows_ = kProductReferenceRows;
  int64_t reference_width_ = kReferenceWidth, samples_ = 0;
  int64_t unit_rows_ = 0;  // UnitScope: the declared rows per sample (0: the rows computed over the samples)
  int64_t min_reference_rows_ = kMinReferenceRows;
  int64_t same_sums_from_ = 0;
  SameSums same_sums_control_ = SameSums::kChecked;
  int64_t few_rows_ = kFewRows;
  struct Family;
  std::map<PlanKey, std::unique_ptr<Family>> families_;
  // The library's workspace. An algorithm is chosen under the size the engine was made with (so a choice does not
  // follow the buffer); a call whose pinned algorithm needs more gets a larger buffer, and the buffers it replaces
  // stay allocated for the calls already queued or captured with them.
  void grow_workspace(size_t bytes);
  size_t selection_workspace_bytes_ = 0;
  DeviceBuffer workspace_;
  std::vector<DeviceBuffer> retired_workspaces_;
  DeviceBuffer tune_out_;  // autotune: scratch output when the call accumulates into its output
  std::map<std::pair<PlanKey, int64_t>, std::unique_ptr<Plan>> plans_;  // by call shape and rows per sample
};

}  // namespace flashrt_train
