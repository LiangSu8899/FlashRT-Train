#pragma once

#include <cstdint>
#include <string>

#include "core/tensor.h"
#include "core/weights.h"
#include "models/pi05/profiles.h"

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

// What varies between hosts of the same architecture. Read from the host configuration; the action dimension comes
// from the checkpoint (action_out_proj) and the batch from the inputs.
struct Config {
  int64_t text_tokens = 200;  // tokenized prompt length the host pads to (prefix = 3 * 256 image tokens + text_tokens)
  int64_t suffix_len = 50;    // action horizon: tokens per suffix block
  // Camera slots the model runs: the first `cameras` of the architecture's three. A robot with fewer cameras leaves
  // the trailing slots out altogether (no tower rows, no prefix tokens) instead of feeding them masked: a masked
  // camera's tokens are padding, attended by nothing and not counted in the positions, so the function is the same and
  // only the accumulation order of the attention's sums over keys differs (a Tier-2 choice).
  int64_t cameras = arch::kCameras;
  // Soft prompt: this many learned tokens (rows of model.soft_prompt_embeddings[dataset_id]) appended to the prefix after
  // the text, always valid, attending and attended like the text; 0 = none (the parameter stays out of the graph).
  int64_t soft_prompt_tokens = 0;
  // Image history (MEM space-time SigLIP): each camera arrives as `image_frames` frames (oldest to current). The tower
  // adds a temporal sinusoidal embedding before every layer that still sees several frames, runs a causal attention
  // over the frames of each token position (the layer's own attention weights) every `mem_attention_every` layers, and
  // after layer `mem_drop_after` (0: two thirds of the depth) keeps the current frame only. 1 frame = the plain tower.
  int64_t image_frames = 1;
  int64_t mem_attention_every = 4;
  int64_t mem_drop_after = 0;
  Profile profile = Profile::kOpenpiBf16;
  // PEFT LoRA adapter over a frozen base model: the scaling (alpha / r) of its low-rank pairs; 1.0 when there is none
  // (the pairs are parameters named "<linear>.lora_A.weight" / "<linear>.lora_B.weight" next to the linear's weight).
  double lora_scaling = 1.0;
};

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
