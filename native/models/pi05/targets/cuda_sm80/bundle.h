// π0.5 on cuda_sm80 (A100 / A800): what this card class decides for the model.
//
// Every value is the default of a setting; the environment variable named beside it (or the trainer's argument of the
// same meaning) overrides it. The settings are read where they are used (models/pi05/step_internal.h, the C ABI); this
// file is the one place their values for a target are stated. Two kinds:
//
//   arithmetic   the bits, or the order of a sum, follow the value. Another target may not take another value
//                silently: it is a change of what the engine computes, read at the sigma level (docs/EQUIVALENCE.md).
//   speed        the same bits whatever the value. Another target times the alternatives and states its own.
#pragma once

#include <cstdint>

namespace flashrt_train::pi05::bundle {

// ---- arithmetic ----
inline constexpr bool kFusedGateUp = true;           // the language model's gate and up projections as one GEMM (FRT_TRAIN_MLP_GATE_UP=fused|split)
inline constexpr bool kAlignedKeyPitch = true;       // the attention rows' key pitch a multiple of 8 keys (FRT_TRAIN_KEY_PITCH=aligned|packed)
inline constexpr bool kPaddedKeyExtent = true;       // the joint attention's products over the padded pitch (FRT_TRAIN_KEY_EXTENT=padded|exact)
inline constexpr bool kBackwardKeysPadded = false;     // the joint attention backward's products of the language model's rows over keys padded to the pitch (FRT_TRAIN_BACKWARD_KEYS=exact|padded; not timed on this class)
inline constexpr bool kFp32AttentionLogits = false;  // the joint attention's scores rounded to bf16 before the softmax (FRT_TRAIN_ATTENTION_LOGITS=bf16|fp32)
inline constexpr int64_t kMlpChunkSamples = 8;       // samples a call of the language model's MLP: its products' shapes (FRT_TRAIN_MLP_CHUNK_SAMPLES)
inline constexpr bool kRopePhaseF64 = false;         // the rotary tables from a float64 phase, rounded once (FRT_TRAIN_ROPE_TABLES=bf16_freq|f64)
inline constexpr bool kGegluLogistic = false;        // GeGLU in the logistic form with one rounding of the product (FRT_TRAIN_GEGLU=tanh|logistic)
inline constexpr bool kGatedResidualOneRounding = false;  // the action expert's gated residual bf16(x + y * gate), one rounding (FRT_TRAIN_GATED_RESIDUAL=two|one)
inline constexpr bool kBiasAfterRounding = false;    // SigLIP's and the projector's biases added to the rounded product (FRT_TRAIN_LINEAR_BIAS=epilogue|rounded)
inline constexpr bool kActionInRounded = false;      // the action projection rounded to bf16, then its bias, rounded again (FRT_TRAIN_ACTION_IN=epilogue|rounded)
inline constexpr bool kLayerNormTree = false;        // SigLIP's LayerNorm: the row sums as a 256-lane tree, approximate reciprocals (FRT_TRAIN_LAYER_NORM=chunks|tree)
inline constexpr bool kRmsNormTree = false;          // the language model's RMS norm in that form (FRT_TRAIN_RMS_NORM=chunks|tree)
inline constexpr bool kAdaNormTree = false;          // the action expert's adaptive RMS norm in that form (FRT_TRAIN_ADA_NORM=chunks|tree)
inline constexpr bool kPatchEmbedBf16 = false;       // the patch embedding as a bf16 product, then (product + position) + bias (FRT_TRAIN_PATCH_EMBED=f32|bf16)
inline constexpr bool kTimePathOrdered = false;      // the time MLP and the adaptive norms' dense layers as ordered fma chains (FRT_TRAIN_TIME_PATH=library|ordered)
inline constexpr bool kActionTailOrdered = false;    // the action head as an ordered fma chain (FRT_TRAIN_ACTION_TAIL=library|ordered)
inline constexpr bool kJointAttentionStated = false; // the joint attention by the kernel of stated arithmetic (FRT_TRAIN_JOINT_ATTENTION=products|stated)

// ---- speed ----
inline constexpr bool kFusedVisionAttention = true;    // SigLIP's attention as fused kernels (FRT_TRAIN_VISION_ATTENTION=fused|split)
inline constexpr bool kFusedTemporalAttention = true;  // the image history's causal attention as one kernel (FRT_TRAIN_TEMPORAL_ATTENTION=fused|split)
inline constexpr bool kPolicyFused = true;             // a rollout's evaluations through the fused boundaries (FRT_TRAIN_POLICY_FUSED=1|0)
inline constexpr bool kPolicyGraph = false;            // the sampler's steps as a device graph (FRT_TRAIN_POLICY_GRAPH=0|1; set_policy_graph)
inline constexpr bool kPolicyPrefixGraph = false;      // with the sampler's graph, the prefix as one too (FRT_TRAIN_POLICY_PREFIX_GRAPH=0|1); not timed on this class
inline constexpr bool kPolicyValidTextRows = true;     // the prefix pass over the rows that hold tokens (FRT_TRAIN_POLICY_TEXT_ROWS=valid|all)
inline constexpr int64_t kPolicyRowMultiple = 1;       // those rows rounded up to a multiple of this (FRT_TRAIN_POLICY_ROW_MULTIPLE)
inline constexpr int64_t kPolicyMlpChunkSamples = 32;  // samples a call of the prefix's MLP under pinned algorithms (FRT_TRAIN_POLICY_MLP_CHUNK_SAMPLES)
inline constexpr bool kNormBackwardResidual = false;  // a norm's input gradient written into the residual stream's in its backward pass (FRT_TRAIN_NORM_RESIDUAL=fused|separate; not timed on this class)
inline constexpr bool kBiasFold = false;  // with the rounded biases, each added by the pass that reads its product next (FRT_TRAIN_BIAS_FOLD=fused|separate; not timed on this class)
inline constexpr bool kSoftmaxBackwardProbsOut = false;   // the joint softmax backward writes the probabilities dV reads (FRT_TRAIN_SOFTMAX_BACKWARD=probs_out|separate; not timed on this class)
inline constexpr bool kGegluBackwardOnePass = false;      // the VLM MLP backward's GeGLU product and gradients in one pass (FRT_TRAIN_GEGLU_BACKWARD=one_pass|recompute; not timed on this class)
inline constexpr bool kKeptLogitsLast = false;            // the plan keeps the joint attention logits last, after SigLIP (FRT_TRAIN_KEPT_LOGITS=last|with_core; not timed on this class)
inline constexpr bool kJointStreamsHandOff = false;       // the joint layers' streams become their kept inputs (FRT_TRAIN_JOINT_STREAMS=hand_off|copy; not timed on this class)
inline constexpr bool kStatedProbsFromRecompute = false;  // the stated attention's recompute writes the probabilities its backward reads (FRT_TRAIN_STATED_BACKWARD=reuse|again; not timed on this class)
inline constexpr bool kJointRowsDirect = false;           // the joint layer's RoPE rows and gradients without copies (FRT_TRAIN_JOINT_ROWS=direct|copies; not timed on this class)
inline constexpr bool kGeluBackwardOnePass = false;       // SigLIP's GELU output and gradient in one backward pass (FRT_TRAIN_GELU_BACKWARD=one_pass|recompute; not timed on this class)

}  // namespace flashrt_train::pi05::bundle
