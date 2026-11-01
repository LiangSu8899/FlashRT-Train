#pragma once

#include <cstdint>
#include <string>

#include "core/tensor.h"
#include "core/weights.h"

namespace flashrt_train {
namespace pi05 {

// Architecture of the π0.5 policy: a PaliGemma VLM (SigLIP So400m/14 tower + Gemma 2B language model) and a Gemma 300M
// action expert conditioned through adaptive RMSNorm. These are fixed by the checkpoint family.
namespace arch {
inline constexpr int64_t kVisionLayers = 27, kVisionDim = 1152, kVisionHeads = 16, kVisionHeadDim = 72;
inline constexpr int64_t kVisionMlp = 4304, kPatch = 14, kImage = 224, kVisionTokens = 256, kCameras = 3;
inline constexpr int64_t kLayers = 18, kVlmDim = 2048, kHeads = 8, kHeadDim = 256, kVlmMlp = 16384;
inline constexpr int64_t kExpertDim = 1024, kExpertMlp = 4096;
inline constexpr float kEps = 1e-6f;
}  // namespace arch

// The host's precision profile: which parameters it holds in f32 inside an otherwise bf16 model. Each profile is a
// declared set of precision points; the step reproduces them exactly (see docs/EQUIVALENCE.md).
enum class Profile {
  kAllBf16,     // every parameter bf16; norm statistics and softmax in fp32 (a bf16-autocast host)
  kOpenpiBf16,  // openpi PyTorch with dtype "bfloat16": the backbone bf16, but the patch embedding, the position embedding,
                // every Gemma RMSNorm weight and adaptive-norm dense layer, and the policy-level projections
                // (action_in_proj, action_out_proj, time_mlp_in, time_mlp_out) f32
};

// What varies between hosts of the same architecture. Read from the host configuration; the action dimension comes
// from the checkpoint (action_out_proj) and the batch from the inputs.
struct Config {
  int64_t text_tokens = 200;  // tokenized prompt length the host pads to (prefix = 3 * 256 image tokens + text_tokens)
  int64_t suffix_len = 50;    // action horizon: tokens per suffix block
  Profile profile = Profile::kOpenpiBf16;
};

// The dtype a parameter is held in under `profile`, given the dtype the checkpoint stores it in (ModelWeights::load).
// Names are the host-wrapper names ("model.<...>"); the same suffixes match the shorter export names.
inline DType param_dtype(Profile profile, const std::string& name, DType stored) {
  if (profile == Profile::kAllBf16) return DType::BF16;
  static const char* const kF32[] = {
      "vision_tower.vision_model.embeddings.patch_embedding.weight",
      "vision_tower.vision_model.embeddings.patch_embedding.bias",
      "vision_tower.vision_model.embeddings.position_embedding.weight",
      "input_layernorm",
      "post_attention_layernorm",
      ".norm.weight",
      ".norm.dense.weight",
      ".norm.dense.bias",
      "action_in_proj.",
      "action_out_proj.",
      "time_mlp_in.",
      "time_mlp_out.",
  };
  for (const char* needle : kF32) {
    if (name.find(needle) != std::string::npos) return DType::F32;
  }
  (void)stored;
  return DType::BF16;
}

// The same as a ModelWeights::load argument.
inline ParamDTypeFn param_dtype_fn(Profile profile) {
  return [profile](const std::string& name, DType stored) { return param_dtype(profile, name, stored); };
}

// Parameters the training step never touches, so their gradient stays None in the reference: the expert's unused head
// and the VLM's final norm, and the VLM half of the last joint layer after attention (the prefix output of the last layer
// is discarded; only its keys and values reach the suffix). Skipping them is exact.
inline bool out_of_graph(const std::string& name) {
  static const char* const kSuffixes[] = {
      "gemma_expert.lm_head.weight",
      "paligemma.model.language_model.norm.weight",
      "paligemma.model.language_model.layers.17.self_attn.o_proj.weight",
      "paligemma.model.language_model.layers.17.mlp.gate_proj.weight",
      "paligemma.model.language_model.layers.17.mlp.up_proj.weight",
      "paligemma.model.language_model.layers.17.mlp.down_proj.weight",
      "paligemma.model.language_model.layers.17.post_attention_layernorm.weight",
  };
  for (const char* suffix : kSuffixes) {
    if (name.ends_with(suffix)) return true;
  }
  return false;
}

}  // namespace pi05
}  // namespace flashrt_train
