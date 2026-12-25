// The language-model policy on cuda_sm90 (H100 / H800): what this card class decides for the model.
//
// Timed on an H100 PCIe 80 GB (114 SMs, 310 W), one card: the kernels' tests and the small models' checks pass; the
// seven configurations of tools/lm/lm_step_check.py give the same bits twice and with the form switches flipped. The
// forms were timed there one against another in one process on a random model of the checkpoint's shapes (an update of
// 12,000 rows, its scores and squares the same bits as the base's for each form of the same sums; decode steps of one
// to six sessions): cuda_sm80's values are the fastest on this class as well, or within the run-to-run spread of a card
// at its power limit (about 1.5%), so they stand. The readings: benchmarks/h100/lm.json.
//
// Every value is the default of a setting; the environment variable named beside it overrides it. The settings are
// read where they are used (rollout, update, optimizer); this file is the one place their values for a target are
// stated. The arithmetic ones (the reference rows of the pinned GEMM algorithms, the attention's chunk) are what a
// rollout's bits follow, and what replays a rollout must share. The others are forms of the same computation, the
// candidates timed on this class: each is described where it is read, some hold the same bits by construction and say
// so there, and one with a sum order of its own (the wide gradients) is assessed at the sigma level. Another target
// times them again and states its own.
#pragma once

#include <cstdint>

namespace flashrt_train::qwen3_5::bundle {

// ---- arithmetic ----
inline constexpr int64_t kReferenceRows = 64;            // the row count whose GEMM algorithms every call runs; what replays a rollout uses the same (FRT_TRAIN_LM_REFERENCE_ROWS)
inline constexpr int64_t kAttentionChunk = 1024;         // keys per partial result of the attention

// ---- the same sums, held by a check at a plan's first call (Blas::set_same_sums) ----
inline constexpr int64_t kSameSumsFrom = 128;            // calls of so many rows and more by an algorithm with the reference's sums, 0: off (FRT_TRAIN_LM_SAME_SUMS_FROM)

// ---- the rollout's forms (rollout.h) ----
inline constexpr bool kStreamLinear = false;             // the rows' linears by the stream kernel instead of the pinned GEMM (FRT_TRAIN_LM_LINEAR=stream)
inline constexpr bool kStreamSums = false;               // only the products kept as fp32 sums by the stream kernel (FRT_TRAIN_LM_LINEAR=stream_sums)
inline constexpr bool kDraftStream = true;               // the draft head's products by the stream kernel: guesses, their bits are free (FRT_TRAIN_LM_DRAFT_LINEAR=stream|blas)
inline constexpr int64_t kDraftWindow = 0;               // the draft head's context window in rows, 0: the whole context (FRT_TRAIN_LM_DRAFT_WINDOW)
inline constexpr bool kStepGraphs = true;                // a step's calls replayed from device graphs (FRT_TRAIN_LM_GRAPH=0: eager)
// speed: the most rows of a call replayed as a graph (FRT_TRAIN_LM_GRAPH_ROWS), and the shapes whose graphs are kept, the one
// replayed longest ago making room (FRT_TRAIN_LM_GRAPHS_KEPT)
inline constexpr int64_t kGraphRows = 64;
inline constexpr int64_t kGraphsKept = 24;
inline constexpr bool kBatchUploads = true;              // speed: a call's small arrays to a device in one copy (FRT_TRAIN_LM_BATCH_UPLOADS=0: one each)
inline constexpr bool kDirectExchange = true;            // two shares exchange through each other's memory where the devices are peers (FRT_TRAIN_LM_EXCHANGE=events: events and copies)
inline constexpr bool kPushMarks = true;                 // the sequence marks written into the peer's memory (FRT_TRAIN_LM_MARKS=own: each device's own)
// speed: in calls of so many rows and more a sum across the shares is made in two launches, each share summing its own
// columns and then reading the others' (fewer bytes across the devices; the same adds), 0: never; two shares, and more
// than two (FRT_TRAIN_LM_COLUMNS_FROM sets both). bench_share_exchange on the A800: four shares, 4 / 32 / 64 rows, 9 / 34
// / 69 us an exchange read whole against 2.5 / 4.5 / 25 in columns; two shares, 4 / 32 rows, 3.1 / 9.0 against 6.3 / 10.4.
inline constexpr int64_t kShareColumnsFrom = 256;
inline constexpr int64_t kShareColumnsFromMore = 1;
inline constexpr bool kNormInOne = true;                 // a residual join and its norm in one launch where the kernel takes the rows (FRT_TRAIN_LM_NORM=apart)
inline constexpr bool kSpanAsync = true;                 // a span's calls queued without the host waiting for the devices (FRT_TRAIN_LM_SPAN_ASYNC=0)
inline constexpr bool kWidePieces = true;                // over a long context a call's pieces take 128 rows of the attention block (FRT_TRAIN_LM_WIDE_PIECES=0: 64)

// ---- the update's forms (update.h) ----
inline constexpr bool kPlainDelta = false;               // the Gated DeltaNet's backward in the plain form, the reference (FRT_TRAIN_LM_DELTA_BACKWARD=plain|columns)
inline constexpr bool kFusedSoftmax = true;              // the attention's softmaxes and their casts in one pass each (FRT_TRAIN_LM_ATTENTION_SOFTMAX=fused|split)
inline constexpr bool kFusedAttention = true;            // the attention half in the fused kernels (FRT_TRAIN_LM_ATTENTION_FUSED=0: products and softmaxes)
inline constexpr int64_t kAttentionBytes = 0;            // the attention backward's budget for a call's probabilities, 0: the default (FRT_TRAIN_LM_ATTENTION_BYTES)
inline constexpr bool kKeepRows = true;                  // a Gated DeltaNet half's rows kept from the pass over the calls when they fit (FRT_TRAIN_LM_DELTA_KEEP_ROWS)
inline constexpr bool kDeltaOverlap = true;              // the Gated DeltaNet backward's history phase of a call beside the rule phase of the next (FRT_TRAIN_LM_DELTA_OVERLAP)
inline constexpr bool kDeltaStaged = true;               // the column form's staged history and rule (FRT_TRAIN_LM_DELTA_STAGED)
inline constexpr int kHistoryEvery = 0;                  // the column form's history every so many rows, 0: the form's (FRT_TRAIN_LM_DELTA_EVERY)
inline constexpr bool kRuleAhead = false;                // the column form's rule reading a row ahead (FRT_TRAIN_LM_DELTA_AHEAD)
inline constexpr bool kConvWindow = true;                // the convolution's weight gradient over a window (FRT_TRAIN_LM_CONV_WINDOW)
inline constexpr bool kWideGrads = true;                 // the projections' gradients over groups of calls, a sum order of its own (FRT_TRAIN_LM_WIDE_GRADS)
inline constexpr int64_t kWideChunk = 2048;              // the rows of a call in the halves whose rows are independent, and the wide gradients' groups (FRT_TRAIN_LM_WIDE_CHUNK)
inline constexpr int64_t kForwardRows = -1;              // the forward's rows a call, -1: 1024 or the chunk by where the boundaries go, 0: the chunk (FRT_TRAIN_LM_FORWARD_ROWS)
inline constexpr bool kForwardMeasure = true;            // the larger calls' arenas by the first call's (FRT_TRAIN_LM_FORWARD_MEASURE)
inline constexpr bool kBoundaryPrefetch = true;          // the next span's input read while a span is computed (FRT_TRAIN_LM_BOUNDARY_PREFETCH)
inline constexpr int kBoundaryWriters = 1;               // threads writing the kept boundaries to the file (FRT_TRAIN_LM_WRITERS)
// speed: the kept boundaries in host memory laid out as the file's, written through its stages and read ahead as its
// are, instead of an array each copied at once (FRT_TRAIN_LM_BOUNDARY_MEMORY=0); the threads that copy them there
inline constexpr bool kBoundaryMemoryFile = true;
inline constexpr int kMemoryWriters = 8;
// speed: the forward's kept rows copied to a device stage on the compute stream and to the host on a stream beside it
// (the device-to-host copies no longer between the forward's kernels; FRT_TRAIN_LM_WRITE_SIDE=0)
inline constexpr bool kWriteSideStream = true;
// speed: a half's dh summed over the shares in columns (each share its columns of every share's dh, into the first
// share's: the same adds, a quarter of the bytes into the first share with four), where the shares exchange directly
// (FRT_TRAIN_LM_DH_COLUMNS=0: every share's dh copied to the first and added there)
inline constexpr bool kDhColumns = true;
// speed: with more than two shares a half's h and gy go out from the first share a piece of the rows to each other
// share, which then copy the other pieces from each other (the first share sends them about once and a half instead
// of once a share; FRT_TRAIN_LM_SPREAD_HALVES=0: every share copies all of them from the first)
inline constexpr bool kSpreadHalves = true;
inline constexpr bool kInputAsync = false;               // a span's input copied to the device beside its calls (FRT_TRAIN_LM_SPAN_INPUT_ASYNC)
inline constexpr bool kMixerLast = true;                 // a span's last layer computed again through its mixer half only (FRT_TRAIN_LM_SPAN_MIXER_LAST)
inline constexpr bool kSpanTake = true;                  // a span's Gated DeltaNet layers' states and rows taken for their backward (FRT_TRAIN_LM_SPAN_TAKE)
inline constexpr bool kKeepMix = true;                   // the spans' last attention layers' mixer outputs kept by the forward (FRT_TRAIN_LM_SPAN_ATTENTION_MIX)
inline constexpr bool kFromMix = false;                  // an attention layer's output computed again from its input and kept mixer output (FRT_TRAIN_LM_SPAN_FROM_MIX)
inline constexpr bool kHandoverSide = true;              // the gradients' copies to the host on a stream of their own (FRT_TRAIN_LM_HANDOVER_SIDE)

// ---- the optimizer's forms (optimizer.h) ----
inline constexpr int64_t kRingBytes = int64_t{2} << 30;  // the ring the gradients come through (FRT_TRAIN_LM_RING_MB)
inline constexpr bool kSpillSpread = true;               // the file's part of the state spread over the step (FRT_TRAIN_LM_SPILL_SPREAD)
inline constexpr bool kParallelIo = true;                // a slice's three arrays read and written back at once (FRT_TRAIN_LM_OPTIMIZER_PARALLEL_IO)
inline constexpr bool kKeepBuffers = true;               // the write-back's arrays kept from slice to slice (FRT_TRAIN_LM_OPTIMIZER_KEEP_BUFFERS)
inline constexpr bool kFileThread = true;                // the file's pieces added on a thread of their own (FRT_TRAIN_LM_FILE_THREAD)
// speed: a step whose states are all in host memory runs its slices on every device the replicas hold, the states
// page-locked, the weights rounded on the devices (FRT_TRAIN_LM_DEVICE_STEP; 0: the slice pipeline of the files' case)
inline constexpr bool kDeviceStep = true;
// speed: the host threads that add the gradients' pieces in host memory, a state's pieces always to the same one
// (FRT_TRAIN_LM_ADDERS; 1: the one thread of before)
inline constexpr int kAdders = 4;

}  // namespace flashrt_train::qwen3_5::bundle
