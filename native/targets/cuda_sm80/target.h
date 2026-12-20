// cuda_sm80: the A100 / A800 class (108 multiprocessors, 164 KB of shared memory a block may take).
//
// What the model-agnostic machinery takes from the card class. A model's own choices are its bundle
// (native/models/<model>/targets/cuda_sm80/bundle.h). Every value is a default; the environment variable named beside
// it overrides it for an experiment.
#pragma once

#include <cstdint>

namespace flashrt_train::target {

inline constexpr char kName[] = "cuda_sm80";

// ---- pinned GEMM algorithms (core/blas.h, `invariant`) ----
// Arithmetic: the algorithm a call runs is the one cuBLASLt ranks first at a reference shape, and a row's sums follow
// the algorithm. A change of any of these changes bits; the reference shapes below are the ones every digest of the
// policy schedule was taken at.
inline constexpr int64_t kGemmReferenceWidth = 8;            // samples: a linear over r rows per sample is pinned at r * 8 rows (FRT_TRAIN_GEMM_REFERENCE_WIDTH)
inline constexpr int64_t kGemmMinReferenceRows = 32;         // under a reference width, no reference of fewer rows (FRT_TRAIN_GEMM_MIN_REFERENCE_ROWS)
inline constexpr int64_t kGemmProductReferenceRows = 256;    // the strided-batch products' reference rows (FRT_TRAIN_GEMM_PRODUCT_REFERENCE_ROWS)
inline constexpr int64_t kGemmReferenceRows = 2048;          // the fixed reference, where a call has no unit or the width is 0
inline constexpr int64_t kGemmReferenceBatch = 8;            // and its batch, for the batched products
// Speed, the same bits: a pinned linear (or a product computing rows) of at most so many rows, whose pinned algorithm
// sums as split-K 1 does, may run kernels::few_rows_linear_bf16 instead: its plan's first call finds the kernel's order
// that gives the pinned algorithm's bytes and keeps the faster of the two by time (core/blas.h; FRT_TRAIN_GEMM_FEW_ROWS,
// 0: off). On the A800 the kernel wins up to 16 rows on the fp32-output products and the head (a four-share decode step
// of one stream 17.05 -> 16.50 ms); at 32 rows and more the library's held its own in the step.
inline constexpr int64_t kGemmFewRows = 16;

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
// A card of another class runs the same rules on its own counts; what it should run instead is that target's to time.

// ---- the reductions' and the normalizations' schedules (kernels/common.cuh, kernels/norm.cu) ----
// Speed only, the same bits: each value is another schedule of the same operations in the same order.
inline constexpr bool kNormVectors = false;      // the normalizations' elementwise halves (the applies from the statistics in both forms, the adaptive norm's gate in its apply's launch, the input gradients) 8 elements a thread where the shapes allow (FRT_TRAIN_NORM_VECTORS=8|1; not timed on this class)
inline constexpr bool kColCombineBlock = false;  // a column reduction's chunk partials combined by a block per 32 columns from shared memory, or a thread per column (FRT_TRAIN_COL_COMBINE=block|thread; not timed on this class)
inline constexpr bool kRowReduceLane = false;     // the cooperative row reductions a lane per chunk, or four lanes a chunk (FRT_TRAIN_ROW_REDUCE=lane|coop; the form before the setting, the other not timed on this class)
inline constexpr bool kRowNormOneLaunch = true;   // a row normalization's statistics and apply in one launch, or in two (FRT_TRAIN_ROW_NORM=one|two; the form before the setting, the other not timed on this class)

inline constexpr bool kTreeRowWarp = false;       // LayerNorm's tree-ordered row sums (the tree form) a warp per row in calls of 4096 rows or more, the block's 256 lanes held 8 a thread, or a block per row (FRT_TRAIN_TREE_ROWS=warp|block; not timed on this class)
inline constexpr bool kOrderedSchedules = false;  // the ordered linears (kernels::linear_ordered_f32) by the engine's tiled schedules where they take the shapes, or shared_arith's launches (FRT_TRAIN_ORDERED_SCHEDULE=own|shared; not timed on this class)

// ---- the warp softmax's register budget (kernels/softmax.cu) ----
// A compile-time choice, the same instructions: the blocks per SM the warp softmax kernels are bounded for at rows of up
// to four 256-key segments, forward and backward (rows of more segments: 2). 2 / 2, the bound before the choice; 4 / 3
// not timed on this class (at sm_80 the backward's registers would spill).
inline constexpr int kWarpSoftmaxShortBlocks = 2;
inline constexpr int kWarpSoftmaxShortBackwardBlocks = 2;
inline constexpr bool kSumVectors = false;  // the bias and table sums (add_broadcast_rows_bf16 / _f32, add_rows_bias_bf16) 8 bf16 or 4 fp32 elements a thread where the shapes and alignment allow, or one an element: a launch choice, the same bits (the form before the choice; the other not timed on this class)
}  // namespace flashrt_train::target
