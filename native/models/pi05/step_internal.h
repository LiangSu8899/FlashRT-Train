// What step.cpp (the training step) and policy.cpp (the policy schedule) share and nothing else includes: the
// parameter names, the settings read once per process, small tensor helpers, the layer caches' definitions.
#pragma once

#include <cmath>
#include <stdexcept>
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <map>
#include <numeric>
#include <string>
#include <unordered_map>
#include <utility>

#include "core/profile.h"
#include "kernels/kernels.h"
#include "models/pi05/bundle.h"
#include "models/pi05/step.h"

namespace flashrt_train {
namespace pi05 {
namespace internal {

using namespace arch;

inline const std::string kVision = "model.paligemma_with_expert.paligemma.model.vision_tower.vision_model.";
inline const std::string kProjector = "model.paligemma_with_expert.paligemma.model.multi_modal_projector.linear";
inline const std::string kEmbed = "model.paligemma_with_expert.paligemma.model.language_model.embed_tokens.weight";
inline const std::string kSoftPrompt = "model.soft_prompt_embeddings";  // [candidates, tokens, 2048], rows selected by dataset id
inline const std::string kVlm = "model.paligemma_with_expert.paligemma.model.language_model.layers.";
inline const std::string kExpert = "model.paligemma_with_expert.gemma_expert.model.layers.";
inline const std::string kExpertNorm = "model.paligemma_with_expert.gemma_expert.model.norm.dense";

inline std::string layer_name(const std::string& base, int64_t layer, const std::string& leaf) {
  return base + std::to_string(layer) + "." + leaf;
}

// The VLM MLP runs over this many samples at a time, in the forward and in the backward's recompute alike (identical
// GEMM shapes, so the recompute is bit-identical); bounds its activation memory independently of the batch.
// FRT_TRAIN_MLP_CHUNK_SAMPLES overrides the bundle's default (read once per process). Measured on a 32 GB GPU with the optimizer:
// B=8 4 → 8 samples 1218 → 1199 ms; B=16 4 / 8 / 16 samples 2370 / 2327 / 2370 ms (at 16 the recompute no longer has
// room to keep the attention probabilities).
inline const int64_t kMlpChunkSamples = [] {
  const char* env = std::getenv("FRT_TRAIN_MLP_CHUNK_SAMPLES");
  return env ? std::max<int64_t>(1, std::atoll(env)) : bundle::kMlpChunkSamples;
}();

// The policy schedule's prefix pass over the text columns up to the batch's last valid one (the columns behind it are
// padding in every sample: no row reads them, and their keys and values are stored as zeros). The linears stay
// declared at the whole layout's rows per sample (Blas::UnitScope): the pinned algorithm of a linear is picked at its
// rows per sample, and a batch's row count must not choose it. "all" computes every column, as the training forward
// without dynamic text does.
inline const bool kPolicyValidTextRows = [] {
  const char* env = std::getenv("FRT_TRAIN_POLICY_TEXT_ROWS");
  if (!env) return bundle::kPolicyValidTextRows;
  if (std::string(env) == "valid") return true;
  if (std::string(env) == "all") return false;
  throw std::runtime_error("FRT_TRAIN_POLICY_TEXT_ROWS must be valid or all");
}();

// The rows of that pass are rounded up to a multiple of this (a few padding columns kept): the products' row count.
inline const int64_t kPolicyRowMultiple = [] {
  const char* env = std::getenv("FRT_TRAIN_POLICY_ROW_MULTIPLE");
  if (!env) return bundle::kPolicyRowMultiple;
  const long value = std::strtol(env, nullptr, 10);
  if (value < 1) throw std::runtime_error("FRT_TRAIN_POLICY_ROW_MULTIPLE must be a positive integer");
  return static_cast<int64_t>(value);
}();

// The policy schedule's prefix runs the same MLP over this many samples at a time under invariant GEMM algorithms
// (FRT_TRAIN_POLICY_MLP_CHUNK_SAMPLES overrides; never fewer than the training forward's chunk).
inline const int64_t kPolicyMlpChunkSamples = [] {
  const char* env = std::getenv("FRT_TRAIN_POLICY_MLP_CHUNK_SAMPLES");
  return env ? std::max<int64_t>(1, std::atoll(env)) : bundle::kPolicyMlpChunkSamples;
}();

// The VLM MLP's gate and up projections as one GEMM over their adjacent weights (one [2F, D] matrix in the parameter
// layout, one [2F, D] gradient): the same forward products; the input gradient is one fp32 accumulation over both
// instead of two accumulated through bf16 (FRT_TRAIN_MLP_GATE_UP=split restores the two GEMMs).
inline bool fused_gate_up_setting() {
  static const bool fused = [] {
    const char* env = std::getenv("FRT_TRAIN_MLP_GATE_UP");
    if (!env) return bundle::kFusedGateUp;
    if (std::strcmp(env, "fused") == 0) return true;
    if (std::strcmp(env, "split") == 0) return false;
    throw std::runtime_error("FRT_TRAIN_MLP_GATE_UP must be fused or split");
  }();
  return fused;
}

// A rollout's velocity evaluations through the fused boundaries and the schedule's conditioning computed once
// (Step::policy_conditions), or call by call as the taped evaluation runs them (FRT_TRAIN_POLICY_FUSED=0). The same bits.
// Read when a step is built, so one process can hold a step of each form (tools/pi05/policy_fused_check.py).
inline bool policy_fused_setting() {
  const char* env = std::getenv("FRT_TRAIN_POLICY_FUSED");
  if (!env) return bundle::kPolicyFused;
  if (std::strcmp(env, "1") == 0) return true;
  if (std::strcmp(env, "0") == 0) return false;
  throw std::runtime_error("FRT_TRAIN_POLICY_FUSED must be 0 or 1");
}

// Image history: the causal attention over frames as one fused kernel on the frame-major rows (temporal.cu), or as
// the time-major permutes + batched GEMM + masked softmax + GEMM path it replaces (FRT_TRAIN_TEMPORAL_ATTENTION=split).
inline bool fused_temporal_attention_setting() {
  static const bool fused = [] {
    const char* env = std::getenv("FRT_TRAIN_TEMPORAL_ATTENTION");
    if (!env) return bundle::kFusedTemporalAttention;
    if (std::strcmp(env, "fused") == 0) return true;
    if (std::strcmp(env, "split") == 0) return false;
    throw std::runtime_error("FRT_TRAIN_TEMPORAL_ATTENTION must be fused or split");
  }();
  return fused;
}

// SigLIP attention as fused kernels on the token-major projection rows (vision_attention.cu), or as the head permutes +
// batched GEMM + masked softmax + GEMM path it replaces (FRT_TRAIN_VISION_ATTENTION=split).
inline bool fused_vision_attention_setting() {
  static const bool fused = [] {
    const char* env = std::getenv("FRT_TRAIN_VISION_ATTENTION");
    if (!env) return bundle::kFusedVisionAttention;
    if (std::strcmp(env, "fused") == 0) return true;
    if (std::strcmp(env, "split") == 0) return false;
    throw std::runtime_error("FRT_TRAIN_VISION_ATTENTION must be fused or split");
  }();
  return fused;
}

// The joint attention GEMMs over the padded key pitch instead of the exact key count (FRT_TRAIN_KEY_EXTENT=exact keeps
// the exact extent): a key extent that is a multiple of 8 runs cuBLASLt's aligned kernels (2-3x faster P V, dS K,
// Q K^T and dO V^T); the padding keys multiply exact zeros.
inline bool padded_key_extent_setting() {
  static const bool padded = [] {
    const char* env = std::getenv("FRT_TRAIN_KEY_EXTENT");
    if (!env) return bundle::kPaddedKeyExtent;
    if (std::strcmp(env, "padded") == 0) return true;
    if (std::strcmp(env, "exact") == 0) return false;
    throw std::runtime_error("FRT_TRAIN_KEY_EXTENT must be padded or exact");
  }();
  return padded;
}

// With FRT_TRAIN_LINEAR_BIAS=rounded, SigLIP's and the projector's biases added by the pass that reads the rounded
// product next (FRT_TRAIN_BIAS_FOLD=fused|separate): fc1's by the GELU, the projector's by
// the copy into the prefix rows; separate: a pass of its own after each product. The same bits.
inline bool bias_fold_setting() {
  static const bool fused = [] {
    const char* env = std::getenv("FRT_TRAIN_BIAS_FOLD");
    if (!env) return bundle::kBiasFold;
    if (std::strcmp(env, "fused") == 0) return true;
    if (std::strcmp(env, "separate") == 0) return false;
    throw std::runtime_error("FRT_TRAIN_BIAS_FOLD must be fused or separate");
  }();
  return fused;
}

// The joint attention backward's four products of block A when the language model's rows are walked (dO V^T, P^T dO,
// dS K, dS^T Q) over a sample's keys padded with zero rows to the key pitch, where the forward's extent is the exact key
// count because the padding keys cannot be read in place (FRT_TRAIN_BACKWARD_KEYS=padded; exact: the forward's extent).
// A key extent that is a multiple of 8 runs the library's aligned kernels for the transposed probabilities; the padding
// rows multiply exact zeros, but the products' algorithms are other ones: the gradients' bits change, not the forward's.
inline bool backward_keys_padded_setting() {
  static const bool padded = [] {
    const char* env = std::getenv("FRT_TRAIN_BACKWARD_KEYS");
    if (!env) return bundle::kBackwardKeysPadded;
    if (std::strcmp(env, "padded") == 0) return true;
    if (std::strcmp(env, "exact") == 0) return false;
    throw std::runtime_error("FRT_TRAIN_BACKWARD_KEYS must be exact or padded");
  }();
  return padded;
}

// The backward of a SigLIP LayerNorm or a language-model RMS norm on bf16 streams writes its input gradient into the
// residual stream's gradient in the same pass, bf16(bf16(dx) + residual) (the norms' `residual` argument), or writes
// it out for a separate add_bf16 (FRT_TRAIN_NORM_RESIDUAL=fused|separate). The same bits.
inline bool norm_backward_residual_setting() {
  static const bool fused = [] {
    const char* env = std::getenv("FRT_TRAIN_NORM_RESIDUAL");
    if (!env) return bundle::kNormBackwardResidual;
    if (std::strcmp(env, "fused") == 0) return true;
    if (std::strcmp(env, "separate") == 0) return false;
    throw std::runtime_error("FRT_TRAIN_NORM_RESIDUAL must be fused or separate");
  }();
  return fused;
}

inline uint16_t* u16(const DTensor& t) { return t.as<uint16_t>(); }
inline float* f32(const DTensor& t) { return t.as<float>(); }

// Element `offset` of t, and a view of t starting there.
inline void* at(const DTensor& t, int64_t offset) { return static_cast<char*>(t.data) + offset * static_cast<int64_t>(dtype_size(t.dtype)); }
inline DTensor view(const DTensor& t, int64_t offset, std::vector<int64_t> shape) { return {at(t, offset), std::move(shape), t.dtype}; }

inline bool aligned_key_pitch_setting() {
  static const bool aligned = [] {
    const char* env = std::getenv("FRT_TRAIN_KEY_PITCH");
    if (!env) return bundle::kAlignedKeyPitch;
    if (std::strcmp(env, "aligned") == 0) return true;
    if (std::strcmp(env, "packed") == 0) return false;
    throw std::runtime_error("FRT_TRAIN_KEY_PITCH must be packed or aligned");
  }();
  return aligned;
}

// Joint attention scores kept in fp32 up to the softmax (FRT_TRAIN_ATTENTION_LOGITS=fp32; see Step::set_fp32_attention_logits).
inline bool fp32_attention_logits_setting() {
  static const bool on = [] {
    const char* env = std::getenv("FRT_TRAIN_ATTENTION_LOGITS");
    if (!env) return bundle::kFp32AttentionLogits;
    if (std::strcmp(env, "bf16") == 0) return false;
    if (std::strcmp(env, "fp32") == 0) return true;
    throw std::runtime_error("FRT_TRAIN_ATTENTION_LOGITS must be bf16 or fp32");
  }();
  return on;
}

// The rotary tables from a float64 phase (FRT_TRAIN_ROPE_TABLES=f64; see fill_rope_tables), or from the frequencies
// rounded to bf16 as the host holds them (bf16_freq).
inline bool rope_phase_f64_setting() {
  static const bool on = [] {
    const char* env = std::getenv("FRT_TRAIN_ROPE_TABLES");
    if (!env) return bundle::kRopePhaseF64;
    if (std::strcmp(env, "bf16_freq") == 0) return false;
    if (std::strcmp(env, "f64") == 0) return true;
    throw std::runtime_error("FRT_TRAIN_ROPE_TABLES must be bf16_freq or f64");
  }();
  return on;
}

// GeGLU in the logistic form with one rounding (FRT_TRAIN_GEGLU=logistic; kernels::geglu_logistic_bf16), in the language
// model and the action expert, forward and backward; tanh: the host's, the activation rounded before the product.
inline bool geglu_logistic_setting() {
  static const bool on = [] {
    const char* env = std::getenv("FRT_TRAIN_GEGLU");
    if (!env) return bundle::kGegluLogistic;
    if (std::strcmp(env, "tanh") == 0) return false;
    if (std::strcmp(env, "logistic") == 0) return true;
    throw std::runtime_error("FRT_TRAIN_GEGLU must be tanh or logistic");
  }();
  return on;
}

// The action expert's gated residual with one rounding, bf16(x + y * gate) (FRT_TRAIN_GATED_RESIDUAL=one;
// kernels::gated_residual_fma_bf16); two: the host's, the product rounded to bf16 before the sum.
inline bool gated_residual_one_rounding_setting() {
  static const bool on = [] {
    const char* env = std::getenv("FRT_TRAIN_GATED_RESIDUAL");
    if (!env) return bundle::kGatedResidualOneRounding;
    if (std::strcmp(env, "two") == 0) return false;
    if (std::strcmp(env, "one") == 0) return true;
    throw std::runtime_error("FRT_TRAIN_GATED_RESIDUAL must be two or one");
  }();
  return on;
}

// The biases of SigLIP's linears and of the projector added to the product after its rounding to bf16
// (FRT_TRAIN_LINEAR_BIAS=rounded; see Step::linear_bias and siglip_layer), and a residual sum as (h + product) + bias with
// one rounding; epilogue: the host's, the bias inside the product's fp32 accumulation, then h + that.
inline bool bias_after_rounding_setting() {
  static const bool on = [] {
    const char* env = std::getenv("FRT_TRAIN_LINEAR_BIAS");
    if (!env) return bundle::kBiasAfterRounding;
    if (std::strcmp(env, "epilogue") == 0) return false;
    if (std::strcmp(env, "rounded") == 0) return true;
    throw std::runtime_error("FRT_TRAIN_LINEAR_BIAS must be epilogue or rounded");
  }();
  return on;
}

// The action projection as product, rounding, bias, rounding (FRT_TRAIN_ACTION_IN=rounded; see Step::action_in);
// epilogue: the host's, the bias inside the product's accumulation and one rounding to the expert's bf16 stream.
inline bool action_in_rounded_setting() {
  static const bool on = [] {
    const char* env = std::getenv("FRT_TRAIN_ACTION_IN");
    if (!env) return bundle::kActionInRounded;
    if (std::strcmp(env, "epilogue") == 0) return false;
    if (std::strcmp(env, "rounded") == 0) return true;
    throw std::runtime_error("FRT_TRAIN_ACTION_IN must be epilogue or rounded");
  }();
  return on;
}

// The normalizations in the form of a native inference pipeline (kernels::row_inv_rms_tree and its neighbours): the row
// sums as a 256-lane tree, the device's approximate reciprocal and reciprocal square root, the applies as fmas; chunks:
// the host's order (sums over fixed chunks, combined in chunk order). SigLIP's LayerNorm (FRT_TRAIN_LAYER_NORM=tree):
inline bool layer_norm_tree_setting() {
  static const bool on = [] {
    const char* env = std::getenv("FRT_TRAIN_LAYER_NORM");
    if (!env) return bundle::kLayerNormTree;
    if (std::strcmp(env, "chunks") == 0) return false;
    if (std::strcmp(env, "tree") == 0) return true;
    throw std::runtime_error("FRT_TRAIN_LAYER_NORM must be chunks or tree");
  }();
  return on;
}

// the language model's RMS norm (FRT_TRAIN_RMS_NORM=tree):
inline bool rms_norm_tree_setting() {
  static const bool on = [] {
    const char* env = std::getenv("FRT_TRAIN_RMS_NORM");
    if (!env) return bundle::kRmsNormTree;
    if (std::strcmp(env, "chunks") == 0) return false;
    if (std::strcmp(env, "tree") == 0) return true;
    throw std::runtime_error("FRT_TRAIN_RMS_NORM must be chunks or tree");
  }();
  return on;
}

// the action expert's adaptive RMS norm (FRT_TRAIN_ADA_NORM=tree); the norm that follows the action projection takes its
// lanes' elements four at a time, every other one two at a time:
inline bool ada_norm_tree_setting() {
  static const bool on = [] {
    const char* env = std::getenv("FRT_TRAIN_ADA_NORM");
    if (!env) return bundle::kAdaNormTree;
    if (std::strcmp(env, "chunks") == 0) return false;
    if (std::strcmp(env, "tree") == 0) return true;
    throw std::runtime_error("FRT_TRAIN_ADA_NORM must be chunks or tree");
  }();
  return on;
}

// The patch embedding as a bf16 product over bf16 casts of its fp32 parameters, rounded, then (product + position) + bias
// with one rounding (FRT_TRAIN_PATCH_EMBED=bf16; see Step::embed_prefix); f32: the host's, the product with its bias
// and the position in fp32, one rounding into the tower's bf16 stream.
inline bool patch_embed_bf16_setting() {
  static const bool on = [] {
    const char* env = std::getenv("FRT_TRAIN_PATCH_EMBED");
    if (!env) return bundle::kPatchEmbedBf16;
    if (std::strcmp(env, "f32") == 0) return false;
    if (std::strcmp(env, "bf16") == 0) return true;
    throw std::runtime_error("FRT_TRAIN_PATCH_EMBED must be f32 or bf16");
  }();
  return on;
}

// The lanes of the ordered linears over the 1024-wide rows of the time path and the action head.
inline constexpr int kOrderedLanes = 32;

// The time path's fp32 linears (the time MLP and the adaptive norms' dense layers, one row per sample) as sums of a
// stated order, 32 lanes added as a tree, then the bias (kernels::linear_ordered_f32; FRT_TRAIN_TIME_PATH=ordered);
// library: the library's fp32 product, whose algorithm splits the inner dimension by the row count for these shapes.
inline bool time_path_ordered_setting() {
  static const bool on = [] {
    const char* env = std::getenv("FRT_TRAIN_TIME_PATH");
    if (!env) return bundle::kTimePathOrdered;
    if (std::strcmp(env, "library") == 0) return false;
    if (std::strcmp(env, "ordered") == 0) return true;
    throw std::runtime_error("FRT_TRAIN_TIME_PATH must be library or ordered");
  }();
  return on;
}

// The action head (the fp32 projection of the final norm's bf16 rows to the velocity) as that ordered sum
// (FRT_TRAIN_ACTION_TAIL=ordered); library: the library's fp32 product with its bias in the epilogue. The Euler step
// that follows is the same instructions either way (kernels::policy_step_f32).
inline bool action_tail_ordered_setting() {
  static const bool on = [] {
    const char* env = std::getenv("FRT_TRAIN_ACTION_TAIL");
    if (!env) return bundle::kActionTailOrdered;
    if (std::strcmp(env, "library") == 0) return false;
    if (std::strcmp(env, "ordered") == 0) return true;
    throw std::runtime_error("FRT_TRAIN_ACTION_TAIL must be library or ordered");
  }();
  return on;
}

// The joint attention (the language model's and the action expert's) by the kernel of stated arithmetic
// (kernels::attention_stated_bf16; FRT_TRAIN_JOINT_ATTENTION=stated): a sample's keys compact, fp32 scores, an exact
// maximum, weights rounded once, one division per output element. products: the library's products around the masked
// softmax kernel.
inline bool joint_attention_stated_setting() {
  static const bool on = [] {
    const char* env = std::getenv("FRT_TRAIN_JOINT_ATTENTION");
    if (!env) return bundle::kJointAttentionStated;
    if (std::strcmp(env, "products") == 0) return false;
    if (std::strcmp(env, "stated") == 0) return true;
    throw std::runtime_error("FRT_TRAIN_JOINT_ATTENTION must be products or stated");
  }();
  return on;
}

// The joint attention's backward from logits (the products form): the softmax backward also writes the bf16
// probabilities the value gradient reads, the forward kernel's values bit for bit (its mask handling and its rounding),
// so d_probs comes first and the forward softmax over the logits is not run again
// (FRT_TRAIN_SOFTMAX_BACKWARD=probs_out); separate: that forward softmax, then the backward recomputing the same
// probabilities. Speed only, the same bits. The stated attention (FRT_TRAIN_JOINT_ATTENTION=stated) has its own backward
// from its kernel's probabilities and does not read this; neither does a backward from kept fp32 probabilities.
inline bool softmax_backward_probs_out_setting() {
  static const bool on = [] {
    const char* env = std::getenv("FRT_TRAIN_SOFTMAX_BACKWARD");
    if (!env) return bundle::kSoftmaxBackwardProbsOut;
    if (std::strcmp(env, "probs_out") == 0) return true;
    if (std::strcmp(env, "separate") == 0) return false;
    throw std::runtime_error("FRT_TRAIN_SOFTMAX_BACKWARD must be probs_out or separate");
  }();
  return on;
}

// The VLM MLP's backward: d_prod first, then one pass over gate, up and d_prod writes the GeGLU product (for down_proj's
// weight gradient) and both GeGLU gradients, the element arithmetic and rounding points of the two kernels it replaces,
// in either GeGLU form (FRT_TRAIN_GEGLU_BACKWARD=one_pass; one more [rows, 16384] tensor lives during the pass);
// recompute: the product in a pass of its own, then gate and up read again for the gradients. Speed only, the same bits.
inline bool geglu_backward_one_pass_setting() {
  static const bool on = [] {
    const char* env = std::getenv("FRT_TRAIN_GEGLU_BACKWARD");
    if (!env) return bundle::kGegluBackwardOnePass;
    if (std::strcmp(env, "one_pass") == 0) return true;
    if (std::strcmp(env, "recompute") == 0) return false;
    throw std::runtime_error("FRT_TRAIN_GEGLU_BACKWARD must be one_pass or recompute");
  }();
  return on;
}

// The activation plan takes a joint layer's kept attention logits as an item of their own, after the SigLIP layers
// (FRT_TRAIN_KEPT_LOGITS=last): they are the core's largest tensor and the cheapest part to recompute (one Q K^T product
// from the kept q and k), so a budget that cannot hold everything keeps more of what costs more to recompute; with_core:
// the logits are part of the layer's core, ahead of every other item. Speed only: what is kept, not what is computed.
// The stated attention keeps no logits, and the item does not exist there.
inline bool kept_logits_last_setting() {
  static const bool on = [] {
    const char* env = std::getenv("FRT_TRAIN_KEPT_LOGITS");
    if (!env) return bundle::kKeptLogitsLast;
    if (std::strcmp(env, "last") == 0) return true;
    if (std::strcmp(env, "with_core") == 0) return false;
    throw std::runtime_error("FRT_TRAIN_KEPT_LOGITS must be last or with_core");
  }();
  return on;
}

// The joint layers hand their streams over (FRT_TRAIN_JOINT_STREAMS=hand_off): the prefix and suffix streams' buffers
// become the layer's kept inputs and the layer writes its outputs into fresh ones; below the last layer the backward
// sums the prefix gradient in place (the stream's gradient is the post-attention residual's, then the input norm's is
// added to it) instead of through a zeroed copy. copy: the streams copied into kept-input buffers and overwritten, the
// gradient summed in a zeroed tensor. Speed only, the same bits: two full-stream copies forward, a zero fill and two
// copies backward fewer per layer.
inline bool joint_streams_hand_off_setting() {
  static const bool on = [] {
    const char* env = std::getenv("FRT_TRAIN_JOINT_STREAMS");
    if (!env) return bundle::kJointStreamsHandOff;
    if (std::strcmp(env, "hand_off") == 0) return true;
    if (std::strcmp(env, "copy") == 0) return false;
    throw std::runtime_error("FRT_TRAIN_JOINT_STREAMS must be hand_off or copy");
  }();
  return on;
}

// The stated joint attention (FRT_TRAIN_JOINT_ATTENTION=stated) under a recompute: the recompute's calls of the kernel
// also write the probabilities, which the backward reads instead of running the kernel again for them
// (FRT_TRAIN_STATED_BACKWARD=reuse; the kernel's output is the same bits with and without them; they live from the
// recompute through the layer's MLP backward, when that has room); again: the backward's own calls. Speed only.
inline bool stated_probs_from_recompute_setting() {
  static const bool on = [] {
    const char* env = std::getenv("FRT_TRAIN_STATED_BACKWARD");
    if (!env) return bundle::kStatedProbsFromRecompute;
    if (std::strcmp(env, "reuse") == 0) return true;
    if (std::strcmp(env, "again") == 0) return false;
    throw std::runtime_error("FRT_TRAIN_STATED_BACKWARD must be reuse or again");
  }();
  return on;
}

// The joint layer's rows without copies (FRT_TRAIN_JOINT_ROWS=direct): RoPE reads each projection's rows and writes
// them into the joint layout (kernels::rope_rows_bf16), its backward writes each segment's rows where the projections'
// backward reads them (kernels::rope_backward_rows_bf16), and below the last layer the attention output's gradient is
// not zeroed (every row of it is written); copies: q and k copied into [B, J] scratch before RoPE, the gradients copied
// out after it, the gradient zeroed. Speed only, the same bits: per layer two [B, J, 2048]-sized copies, two smaller
// ones and a zero fill fewer.
inline bool joint_rows_direct_setting() {
  static const bool on = [] {
    const char* env = std::getenv("FRT_TRAIN_JOINT_ROWS");
    if (!env) return bundle::kJointRowsDirect;
    if (std::strcmp(env, "direct") == 0) return true;
    if (std::strcmp(env, "copies") == 0) return false;
    throw std::runtime_error("FRT_TRAIN_JOINT_ROWS must be direct or copies");
  }();
  return on;
}

// SigLIP's MLP backward under a lean cache (a kept one, or the backward's recompute, which is then lean with the fused
// attention kernels): fc2's input gradient first, then one pass over fc1's output and that gradient writes the GELU
// output (for fc2's weight gradient) and the GELU gradient (kernels::gelu_tanh_backward_with_act_bf16;
// FRT_TRAIN_GELU_BACKWARD=one_pass); recompute: the GELU output in a pass of its own before fc2's backward (in the
// recompute, or the backward's own for a kept lean cache), fc1's output read again by the GELU backward. Speed only,
// the same bits; not taken for an fc2 with a LoRA pair (its input gradient adds the pair's before the GELU backward).
inline bool gelu_backward_one_pass_setting() {
  static const bool on = [] {
    const char* env = std::getenv("FRT_TRAIN_GELU_BACKWARD");
    if (!env) return bundle::kGeluBackwardOnePass;
    if (std::strcmp(env, "one_pass") == 0) return true;
    if (std::strcmp(env, "recompute") == 0) return false;
    throw std::runtime_error("FRT_TRAIN_GELU_BACKWARD must be one_pass or recompute");
  }();
  return on;
}

// Row pitch of the kept fp32 attention probabilities: the bf16 logits and probabilities keep the packed key pitch the
// GEMMs read, the fp32 copy (read by the softmax backward alone) a multiple of 8 so its rows take 16-byte stores.
inline int64_t probs_pitch(int64_t key_pitch) { return (key_pitch + 7) / 8 * 8; }

// The joint attention's masked softmax over logits of either dtype (bf16 scores rounded and scaled in bf16, fp32 scores
// scaled in fp32); writes bf16 probabilities and, when p32 is allocated, their fp32 copy for the backward.
inline void joint_softmax(const DTensor& logits, const uint8_t* mask, const DTensor& probs, const DTensor& p32, float scale, int64_t B, int64_t q_len,
                   int64_t H, int64_t k_len, int64_t k_pitch, int64_t p32_pitch) {
  if (logits.dtype == DType::F32) {
    if (p32.data) {
      kernels::masked_softmax_with_probs_f32_logits(f32(logits), mask, u16(probs), f32(p32), scale, B, q_len, H, k_len, k_pitch, p32_pitch);
    } else {
      kernels::masked_softmax_f32_logits(f32(logits), mask, u16(probs), scale, B, q_len, H, k_len, k_pitch);
    }
  } else if (p32.data) {
    kernels::masked_softmax_with_probs_bf16(u16(logits), mask, u16(probs), f32(p32), scale, B, q_len, H, k_len, k_pitch, p32_pitch);
  } else {
    kernels::masked_softmax_bf16(u16(logits), mask, u16(probs), scale, B, q_len, H, k_len, k_pitch);
  }
}

// Its backward recomputing the probabilities from the logits (grad in place of d_probs).
inline void joint_softmax_backward(const DTensor& logits, const uint8_t* mask, const DTensor& d_probs, float scale, int64_t B, int64_t q_len, int64_t H,
                            int64_t k_len, int64_t k_pitch) {
  if (logits.dtype == DType::F32) {
    kernels::masked_softmax_backward_f32_logits(f32(logits), mask, u16(d_probs), u16(d_probs), scale, B, q_len, H, k_len, k_pitch);
  } else {
    kernels::masked_softmax_backward_bf16(u16(logits), mask, u16(d_probs), u16(d_probs), scale, B, q_len, H, k_len, k_pitch);
  }
}


// The same backward writing, in its pass, the bf16 probabilities joint_softmax writes from these logits (their keys
// [0, k_len); the padding columns are not written).
inline void joint_softmax_backward_with_probs(const DTensor& logits, const uint8_t* mask, const DTensor& d_probs, const DTensor& probs, float scale,
                                              int64_t B, int64_t q_len, int64_t H, int64_t k_len, int64_t k_pitch) {
  if (logits.dtype == DType::F32) {
    kernels::masked_softmax_backward_with_probs_f32_logits(f32(logits), mask, u16(d_probs), u16(d_probs), u16(probs), scale, B, q_len, H, k_len, k_pitch);
  } else {
    kernels::masked_softmax_backward_with_probs_bf16(u16(logits), mask, u16(d_probs), u16(d_probs), u16(probs), scale, B, q_len, H, k_len, k_pitch);
  }
}

// dst[b, dst_pos .. dst_pos + count) = src[b, src_pos .. src_pos + count), `width` elements per token.
// One strided copy kernel: the samples are the rows, a sample's token range the row width.
inline void copy_tokens(const DTensor& dst, int64_t dst_len, int64_t dst_pos, const DTensor& src, int64_t src_len, int64_t src_pos,
                 int64_t count, int64_t width, int64_t batch) {
  const int64_t eb = static_cast<int64_t>(dtype_size(dst.dtype));
  kernels::copy_rows(static_cast<char*>(dst.data) + dst_pos * width * eb, dst_len * width * eb, static_cast<const char*>(src.data) + src_pos * width * eb,
                     src_len * width * eb, count * width * eb, batch);
}

// Sinusoidal time embedding (min period 4e-3, max period 4), computed in float64 like the reference and rounded to fp32,
// the dtype an f32 time MLP sees; a bf16 time MLP sees it rounded once more.
inline std::vector<float> sinusoid_f32(const std::vector<float>& times) {
  const int64_t batch = static_cast<int64_t>(times.size()), half = kExpertDim / 2;
  std::vector<float> out(batch * kExpertDim);
  for (int64_t j = 0; j < half; ++j) {
    const double fraction = static_cast<double>(j) / static_cast<double>(half - 1);
    const double period = 4e-3 * std::pow(4.0 / 4e-3, fraction);
    const double scaling = 1.0 / period * 2.0 * M_PI;
    for (int64_t b = 0; b < batch; ++b) {
      const double arg = scaling * static_cast<double>(times[b]);
      out[b * kExpertDim + j] = static_cast<float>(std::sin(arg));
      out[b * kExpertDim + half + j] = static_cast<float>(std::cos(arg));
    }
  }
  return out;
}

inline std::vector<uint16_t> sinusoid_bf16(const std::vector<float>& times) {
  const std::vector<float> values = sinusoid_f32(times);
  std::vector<uint16_t> out(values.size());
  for (size_t i = 0; i < values.size(); ++i) out[i] = f32_to_bf16(values[i]);
  return out;
}

// SiLU and its backward in the tensor's dtype (bf16 activations, or the f32 time path).
inline void silu(const DTensor& x, const DTensor& out) {
  if (x.dtype == DType::F32) {
    kernels::silu_f32(f32(x), f32(out), x.numel());
  } else {
    kernels::silu_bf16(u16(x), u16(out), x.numel());
  }
}

inline void silu_backward(const DTensor& x, const DTensor& grad_out, const DTensor& grad_in) {
  if (x.dtype == DType::F32) {
    kernels::silu_backward_f32(f32(x), f32(grad_out), f32(grad_in), x.numel());
  } else {
    kernels::silu_backward_bf16(u16(x), u16(grad_out), u16(grad_in), x.numel());
  }
}

// Rotary tables (bf16 [B, rows, HD], cos and sin) of `rows` tokens per sample starting at token `row0` of the [B, J]
// position ids. Two forms of the angle: the frequencies rounded to bf16 as the host holds them, the angle in fp32, its
// cos and sin rounded; or (phase_f64) the frequency and the angle in float64, cos and sin in float64 and rounded to
// bf16 once, the table an inference pipeline builds on its host.
inline void fill_rope_tables(const std::vector<int64_t>& positions, int64_t B, int64_t J, int64_t row0, int64_t rows, uint16_t* cos_host, uint16_t* sin_host,
                             bool phase_f64) {
  const int64_t HD = kHeadDim;
  // An entry is a function of the position and the pair alone: each distinct position's row once, then copied to every
  // (sample, token) that has it.
  std::vector<int64_t> distinct;
  std::vector<int32_t> slot(static_cast<size_t>(B * rows));
  {
    std::unordered_map<int64_t, int32_t> seen;
    for (int64_t b = 0; b < B; ++b)
      for (int64_t t = 0; t < rows; ++t) {
        const int64_t pos = positions[b * J + row0 + t];
        const auto [it, fresh] = seen.emplace(pos, static_cast<int32_t>(distinct.size()));
        if (fresh) distinct.push_back(pos);
        slot[b * rows + t] = it->second;
      }
  }
  std::vector<uint16_t> cos_rows(distinct.size() * (HD / 2)), sin_rows(distinct.size() * (HD / 2));
  for (int64_t j = 0; j < HD / 2; ++j) {
    const double inv_freq_f64 = 1.0 / std::pow(10000.0, static_cast<double>(2 * j) / static_cast<double>(HD));
    const float inv_freq = 1.0f / static_cast<float>(std::pow(10000.0, static_cast<double>(2 * j) / static_cast<double>(HD)));
    const float inv_freq_bf16 = bf16_to_f32(f32_to_bf16(inv_freq));
    for (size_t d = 0; d < distinct.size(); ++d) {
      uint16_t cv, sv;
      if (phase_f64) {
        const double phase = static_cast<double>(distinct[d]) * inv_freq_f64;
        cv = f64_to_bf16(std::cos(phase));
        sv = f64_to_bf16(std::sin(phase));
      } else {
        const float freq = inv_freq_bf16 * static_cast<float>(distinct[d]);
        cv = f32_to_bf16(static_cast<float>(std::cos(freq)));
        sv = f32_to_bf16(static_cast<float>(std::sin(freq)));
      }
      cos_rows[d * (HD / 2) + j] = cv;
      sin_rows[d * (HD / 2) + j] = sv;
    }
  }
  for (int64_t bt = 0; bt < B * rows; ++bt) {
    const uint16_t* const cr = &cos_rows[static_cast<size_t>(slot[bt]) * (HD / 2)];
    const uint16_t* const sr = &sin_rows[static_cast<size_t>(slot[bt]) * (HD / 2)];
    for (int64_t j = 0; j < HD / 2; ++j) {
      cos_host[bt * HD + j] = cos_host[bt * HD + j + HD / 2] = cr[j];
      sin_host[bt * HD + j] = sin_host[bt * HD + j + HD / 2] = sr[j];
    }
  }
}

}  // namespace internal

// ---- caches (layer internals needed by the backward) -----------------------------------------------------
struct Step::SiglipCache {
  DTensor ln1_mean, ln1_inv, ln1, qh, kh, vh, logits, probs, attn, h_mid, ln2_mean, ln2_inv, ln2, fc1_pre, fc1_act;
  DTensor att_m, att_l;  // fused attention: the softmax rows' max and sum (fp32 [B * heads * T]), in place of the logits
  // image history, temporal layers only: the causal attention over frames before the spatial attention (t_out = its
  // output, the spatial sub-layer's input)
  DTensor t_ln1_mean, t_ln1_inv, t_ln1, t_qh, t_kh, t_vh, t_logits, t_probs, t_attn, t_out;
};

struct Step::ExpertBlockCache {
  DTensor x_in, inv_in, mod_in, hn, gate_in, att_s, o, r1, mod2, inv2, hn2, gate_post, g_pre, up, prod, down;
};

struct Step::JointCache {
  DTensor inv_p, hn_p;
  std::vector<ExpertBlockCache> blocks;  // [block]
  DTensor q_rot, k_rot, v_all;  // [B, J, heads, hd] in joint token order, after RoPE (v without)
  DTensor att;                  // [B, J, 2048]
  DTensor att_p, r1_p, inv2_p, hn2_p;
  DTensor p32_a, p32_b;         // fp32 attention probabilities, kept by the recompute when the arena has room (else empty)
  DTensor logits_a, logits_b;   // attention logits [B, rows, K_A] (bf16, or fp32 with fp32 scores), kept by a saving forward (else empty)
  DTensor g_pre_p, up_p;        // VLM MLP gate/up outputs [B, P, 16384], kept by a saving forward (else empty)
  DTensor gu_p;                 // the same as one [B, P, 2 * 16384] tensor (gate | up) when the fused GEMM runs
  // the stated attention's probabilities written by a recompute's calls for the backward (fp32 and bf16; block A's rows
  // [B, K_A * heads] when the VLM half is walked, else its action rows [B, S * heads]; block B's), else empty
  DTensor w32_a, w_a, w32_b, w_b;
};

struct Step::SavedActivations {
  std::vector<SiglipCache> siglip;  // [layer] (the three cameras batched)
  std::vector<JointCache> joint;    // [layer]
};

}  // namespace pi05
}  // namespace flashrt_train
