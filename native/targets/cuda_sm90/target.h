// cuda_sm90: the H100 / H800 class (132 multiprocessors on the SXM board, 114 on the PCIe board; 227 KB of shared memory
// a block may take).
//
// What the model-agnostic machinery takes from the card class. A model's own choices are its bundle
// (native/models/<model>/targets/cuda_sm90/bundle.h). Every value is a default; the environment variable named beside
// it overrides it for an experiment.
#pragma once

#include <cstdint>

namespace flashrt_train::target {

inline constexpr char kName[] = "cuda_sm90";

// ---- pinned GEMM algorithms (core/blas.h, `invariant`) ----
// Arithmetic: the algorithm a call runs is the one cuBLASLt ranks first at a reference shape, and a row's sums follow
// the algorithm. A change of any of these changes bits. The shapes are cuda_sm80's: the library ranks its own (Hopper)
// algorithms at them on this class, so the bits are this class's, not cuda_sm80's.
inline constexpr int64_t kGemmReferenceWidth = 8;            // samples: a linear over r rows per sample is pinned at r * 8 rows (FRT_TRAIN_GEMM_REFERENCE_WIDTH)
inline constexpr int64_t kGemmMinReferenceRows = 32;         // under a reference width, no reference of fewer rows (FRT_TRAIN_GEMM_MIN_REFERENCE_ROWS)
inline constexpr int64_t kGemmProductReferenceRows = 256;    // the strided-batch products' reference rows (FRT_TRAIN_GEMM_PRODUCT_REFERENCE_ROWS)
inline constexpr int64_t kGemmReferenceRows = 2048;          // the fixed reference, where a call has no unit or the width is 0
inline constexpr int64_t kGemmReferenceBatch = 8;            // and its batch, for the batched products
// Speed, the same bits: a pinned linear (or a product computing rows) of at most so many rows, whose pinned algorithm
// sums as split-K 1 does, runs kernels::few_rows_linear_bf16 instead, once its plan's first call has given the pinned
// algorithm's bytes (core/blas.h; FRT_TRAIN_GEMM_FEW_ROWS, 0: off; not timed on this class: off).
inline constexpr int64_t kGemmFewRows = 0;

// ---- kernels whose launch reads the device ----
// Speed only, the same bits: these kernels pick their block shape from the device's multiprocessor count and the
// shared memory a block may take, by rules timed on this class. Each has a switch that forces a shape:
//   attention.cu          64- or 128-row blocks (FRT_ATTN_ROWS)
//   causal_attention.cu   the large tiles where a block may take their shared memory (FRT_TRAIN_ATTENTION_TILES=small)
//   paged_attention.cu    the block's rows, buffers and warps a group, the chunks' order (FRT_PAGED_ROWS, FRT_PAGED_BUFFERS,
//                         FRT_PAGED_PAIR, FRT_PAGED_ORDER)
//   stream_linear.cu      the layout by the call's rows (FRT_STREAM_LINEAR_LAYOUT)
//   gated_delta.cu        the rows prepared together and a column's threads (FRT_TRAIN_LM_SCAN_AHEAD, FRT_TRAIN_LM_SCAN_COLUMN);
//                         the partial sums of a scan are arithmetic (FRT_TRAIN_LM_SCAN_PARTS)
// The rules are the shared kernels' and run on this class's counts.

// ---- the reductions' and the normalizations' schedules (kernels/common.cuh, kernels/norm.cu) ----
// Speed only, the same bits: each value is another schedule of the same operations in the same order.
inline constexpr bool kNormVectors = true;      // the normalizations' elementwise halves (the applies from the statistics in both forms, the adaptive norm's gate in its apply's launch, the input gradients) 8 elements a thread where the shapes allow (FRT_TRAIN_NORM_VECTORS=8|1)
inline constexpr bool kColCombineBlock = true;  // a column reduction's chunk partials combined by a block per 32 columns from shared memory, or a thread per column (FRT_TRAIN_COL_COMBINE=block|thread)
inline constexpr bool kRowReduceLane = true;     // the cooperative row reductions a lane per chunk, or four lanes a chunk (FRT_TRAIN_ROW_REDUCE=lane|coop)
inline constexpr bool kRowNormOneLaunch = false;   // a row normalization's statistics and apply in one launch, or in two (FRT_TRAIN_ROW_NORM=one|two; with kRowReduceLane: on an H100 at batch 32 lane and two launches was the fastest of the four combinations, by ~1%)

inline constexpr bool kTreeRowWarp = true;       // LayerNorm's tree-ordered row sums (the tree form) a warp per row in calls of 4096 rows or more, the block's 256 lanes held 8 a thread, or a block per row (FRT_TRAIN_TREE_ROWS=warp|block)
inline constexpr bool kOrderedSchedules = true;  // the ordered linears (kernels::linear_ordered_f32) by the engine's tiled schedules where they take the shapes, or shared_arith's launches (FRT_TRAIN_ORDERED_SCHEDULE=own|shared)

// ---- the warp softmax's register budget (kernels/softmax.cu) ----
// A compile-time choice, the same instructions: the blocks per SM the warp softmax kernels are bounded for at rows of up
// to four 256-key segments, forward and backward (rows of more segments: 2). On an H100 at batch 32 the backward from the
// kept probabilities read 1.36 / 1.55 / 1.23 TB/s at 2 / 3 / 4.
inline constexpr int kWarpSoftmaxShortBlocks = 4;
inline constexpr int kWarpSoftmaxShortBackwardBlocks = 3;
inline constexpr bool kSumVectors = true;  // the bias and table sums (add_broadcast_rows_bf16 / _f32, add_rows_bias_bf16) 8 bf16 or 4 fp32 elements a thread where the shapes and alignment allow, or one an element: a launch choice, the same bits
}  // namespace flashrt_train::target
