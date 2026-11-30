// π0.5 on cuda_sm90 (H100 / H800): what this card class decides for the model.
//
// Every value is the default of a setting; the environment variable named beside it (or the trainer's argument of the
// same meaning) overrides it. The settings are read where they are used (models/pi05/step_internal.h, the C ABI); this
// file is the one place their values for a target are stated. Two kinds:
//
//   arithmetic   the bits, or the order of a sum, follow the value. Another target may not take another value
//                silently: it is a change of what the engine computes, read at the sigma level (docs/EQUIVALENCE.md).
//   speed        the same bits whatever the value. Another target times the alternatives and states its own.
//
// The arithmetic is the native inference pipeline's for this class: the twelve settings from kRopePhaseF64 to
// kJointAttentionStated are on, so the training forward, the policy schedule and the sampler compute the operations
// of the pipeline's train_isomorphic arithmetic, bit for bit given the same inputs (docs/EQUIVALENCE.md, "The aligned
// arithmetic of cuda_sm90"); against the openpi PyTorch host the step is a sigma-level reading there. The other
// arithmetic values are cuda_sm80's. A speed value marked `sm80's` has not been timed on this class yet.
#pragma once

#include <cstdint>

namespace flashrt_train::pi05::bundle {

// ---- arithmetic ----
inline constexpr bool kFusedGateUp = true;           // the language model's gate and up projections as one GEMM (FRT_TRAIN_MLP_GATE_UP=fused|split)
inline constexpr bool kAlignedKeyPitch = true;       // the attention rows' key pitch a multiple of 8 keys (FRT_TRAIN_KEY_PITCH=aligned|packed)
inline constexpr bool kPaddedKeyExtent = true;       // the joint attention's products over the padded pitch (FRT_TRAIN_KEY_EXTENT=padded|exact)
inline constexpr bool kBackwardKeysPadded = true;      // the joint attention backward's products of the language model's rows over keys padded to the pitch (FRT_TRAIN_BACKWARD_KEYS=exact|padded)
inline constexpr bool kFp32AttentionLogits = false;  // the joint attention's scores rounded to bf16 before the softmax (FRT_TRAIN_ATTENTION_LOGITS=bf16|fp32)
inline constexpr int64_t kMlpChunkSamples = 8;       // samples a call of the language model's MLP: its products' shapes (FRT_TRAIN_MLP_CHUNK_SAMPLES)
inline constexpr bool kRopePhaseF64 = true;         // the rotary tables from a float64 phase, rounded once (FRT_TRAIN_ROPE_TABLES=bf16_freq|f64)
inline constexpr bool kGegluLogistic = true;        // GeGLU in the logistic form with one rounding of the product (FRT_TRAIN_GEGLU=tanh|logistic)
inline constexpr bool kGatedResidualOneRounding = true;  // the action expert's gated residual bf16(x + y * gate), one rounding (FRT_TRAIN_GATED_RESIDUAL=two|one)
inline constexpr bool kBiasAfterRounding = true;    // SigLIP's and the projector's biases added to the rounded product (FRT_TRAIN_LINEAR_BIAS=epilogue|rounded)
inline constexpr bool kActionInRounded = true;      // the action projection rounded to bf16, then its bias, rounded again (FRT_TRAIN_ACTION_IN=epilogue|rounded)
inline constexpr bool kLayerNormTree = true;        // SigLIP's LayerNorm: the row sums as a 256-lane tree, approximate reciprocals (FRT_TRAIN_LAYER_NORM=chunks|tree)
inline constexpr bool kRmsNormTree = true;          // the language model's RMS norm in that form (FRT_TRAIN_RMS_NORM=chunks|tree)
inline constexpr bool kAdaNormTree = true;          // the action expert's adaptive RMS norm in that form (FRT_TRAIN_ADA_NORM=chunks|tree)
inline constexpr bool kPatchEmbedBf16 = true;       // the patch embedding as a bf16 product, then (product + position) + bias (FRT_TRAIN_PATCH_EMBED=f32|bf16)
inline constexpr bool kTimePathOrdered = true;      // the time MLP and the adaptive norms' dense layers as ordered fma chains (FRT_TRAIN_TIME_PATH=library|ordered)
inline constexpr bool kActionTailOrdered = true;    // the action head as an ordered fma chain (FRT_TRAIN_ACTION_TAIL=library|ordered)
inline constexpr bool kJointAttentionStated = true; // the joint attention by the kernel of stated arithmetic (FRT_TRAIN_JOINT_ATTENTION=products|stated)

// ---- speed ----
inline constexpr bool kFusedVisionAttention = true;    // SigLIP's attention as fused kernels (FRT_TRAIN_VISION_ATTENTION=fused|split; sm80's)
inline constexpr bool kFusedTemporalAttention = true;  // the image history's causal attention as one kernel (FRT_TRAIN_TEMPORAL_ATTENTION=fused|split; sm80's)
inline constexpr bool kPolicyFused = true;             // a rollout's evaluations through the fused boundaries (FRT_TRAIN_POLICY_FUSED=1|0; sm80's)
inline constexpr bool kPolicyGraph = false;            // the sampler's steps as a device graph (FRT_TRAIN_POLICY_GRAPH=0|1; set_policy_graph; sm80's)
inline constexpr bool kPolicyPrefixGraph = true;       // with the sampler's graph, the prefix as one too (FRT_TRAIN_POLICY_PREFIX_GRAPH=0|1)
inline constexpr bool kPolicyValidTextRows = true;     // the prefix pass over the rows that hold tokens (FRT_TRAIN_POLICY_TEXT_ROWS=valid|all; sm80's)
inline constexpr int64_t kPolicyRowMultiple = 1;       // those rows rounded up to a multiple of this (FRT_TRAIN_POLICY_ROW_MULTIPLE; sm80's)
inline constexpr int64_t kPolicyMlpChunkSamples = 32;  // samples a call of the prefix's MLP under pinned algorithms (FRT_TRAIN_POLICY_MLP_CHUNK_SAMPLES; sm80's)
inline constexpr bool kNormBackwardResidual = true;  // a norm's input gradient written into the residual stream's in its backward pass (FRT_TRAIN_NORM_RESIDUAL=fused|separate)
inline constexpr bool kBiasFold = true;  // with the rounded biases, each added by the pass that reads its product next (FRT_TRAIN_BIAS_FOLD=fused|separate)
inline constexpr bool kSoftmaxBackwardProbsOut = true;    // the joint softmax backward writes the probabilities dV reads (FRT_TRAIN_SOFTMAX_BACKWARD=probs_out|separate)
inline constexpr bool kGegluBackwardOnePass = true;       // the VLM MLP backward's GeGLU product and gradients in one pass (FRT_TRAIN_GEGLU_BACKWARD=one_pass|recompute)
inline constexpr bool kKeptLogitsLast = true;             // the plan keeps the joint attention logits last, after SigLIP (FRT_TRAIN_KEPT_LOGITS=last|with_core)
inline constexpr bool kJointStreamsHandOff = true;        // the joint layers' streams become their kept inputs (FRT_TRAIN_JOINT_STREAMS=hand_off|copy)
inline constexpr bool kStatedProbsFromRecompute = true;   // the stated attention's recompute writes the probabilities its backward reads (FRT_TRAIN_STATED_BACKWARD=reuse|again)
inline constexpr bool kJointRowsDirect = true;            // the joint layer's RoPE rows and gradients without copies (FRT_TRAIN_JOINT_ROWS=direct|copies)
inline constexpr bool kGeluBackwardOnePass = true;        // SigLIP's GELU output and gradient in one backward pass (FRT_TRAIN_GELU_BACKWARD=one_pass|recompute)

}  // namespace flashrt_train::pi05::bundle
