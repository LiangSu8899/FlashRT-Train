// Precision profiles of the π0.5 training step: the declared precision points of each host form (which parameters are
// held in fp32 inside an otherwise bf16 model, which fp32 parameters compute through bf16 copies), one entry per host.
// Everything the step does with a profile goes through the predicates below; adding a host form is a new entry here
// and a row in docs/EQUIVALENCE.md, nothing else. The optimizer implementation (AdamWImpl) and the sigma-level choices
// (attention score precision, GEMM algorithm, ...) are configured separately: a host form is a profile plus those.
#pragma once

#include <cstdint>
#include <stdexcept>
#include <string>

#include "core/tensor.h"
#include "core/weights.h"

namespace flashrt_train {
namespace pi05 {

enum class Profile {
  kAllBf16,            // every parameter bf16; norm statistics and softmax in fp32 (a bf16 module under DeepSpeed / autocast)
  kF32MasterAutocast,  // every parameter fp32, trained under bf16 autocast (accelerate mixed precision): linears and the
                       // patch convolution compute in bf16 from bf16 casts of their fp32 weights and inputs, the VLM's
                       // residual streams (SigLIP and the language model) stay fp32 because their embeddings are fp32 and
                       // norms and residual adds are not autocast, the action expert's stream is bf16 (explicit casts)
  kOpenpiBf16,         // openpi PyTorch with dtype "bfloat16": the backbone bf16, but the patch embedding, the position
                       // embedding, every Gemma RMSNorm weight and adaptive-norm dense layer, and the policy-level
                       // projections (action_in_proj, action_out_proj, time_mlp_in, time_mlp_out) f32
  kOpenpiJax,          // openpi JAX: the same precision points as kOpenpiBf16 (fp32 parameters cast to bf16 at use are the
                       // bf16 backbone; the patch embedding, norms and projections compute in f32), except the adaptive-
                       // norm dense layers, which JAX runs in bf16 (nn.Dense(dtype=bfloat16): the condition and the weights
                       // cast to bf16, the modulation produced in bf16). Its optimizer holds fp32 masters for every
                       // parameter (AdamWImpl::kFusedFp32Master) and its attention scores are fp32 (attention_logits=fp32).
};

struct ProfileName {
  Profile profile;
  const char* name;
};
inline constexpr ProfileName kProfileNames[] = {
    {Profile::kOpenpiBf16, "openpi_bf16"},
    {Profile::kAllBf16, "all_bf16"},
    {Profile::kF32MasterAutocast, "f32_autocast"},
    {Profile::kOpenpiJax, "openpi_jax"},
};
inline constexpr const char* kProfileNameList = "openpi_bf16 | all_bf16 | f32_autocast | openpi_jax";

inline const char* profile_name(Profile profile) {
  for (const auto& p : kProfileNames) {
    if (p.profile == profile) return p.name;
  }
  return "?";
}

// The profile of a host form's name; throws with the list of names otherwise.
inline Profile parse_profile(const std::string& name) {
  for (const auto& p : kProfileNames) {
    if (name == p.name) return p.profile;
  }
  throw std::runtime_error("unknown profile '" + name + "' (" + kProfileNameList + ")");
}

// The dtype a parameter is held in under `profile`, given the dtype the checkpoint stores it in (ModelWeights::load).
// Names are the host-wrapper names ("model.<...>"); the same suffixes match the shorter export names.
inline DType param_dtype(Profile profile, const std::string& name, DType stored) {
  // a PEFT adapter's low-rank factors stay as the host holds them (fp32 over a bf16 model) under every profile
  if (name.find(".lora_A.") != std::string::npos || name.find(".lora_B.") != std::string::npos) return stored;
  if (profile == Profile::kAllBf16) return DType::BF16;
  if (profile == Profile::kF32MasterAutocast) return DType::F32;
  // kOpenpiBf16 and kOpenpiJax: the openpi PyTorch host's f32 parameters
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

namespace detail {
inline bool ends_with(const std::string& name, const char* tail) {
  const std::string t = tail;
  return name.size() >= t.size() && name.compare(name.size() - t.size(), t.size(), t) == 0;
}
}  // namespace detail

// The fp32 parameters that compute through a bf16 copy (ModelWeights shadows, refreshed after every optimizer step).
// kF32MasterAutocast: every linear and the patch convolution (norm weights and biases, the position embedding and the
// token embedding stay fp32: their ops are not autocast). kOpenpiJax: the adaptive-norm dense layers only.
inline bool bf16_operand(Profile profile, const std::string& name) {
  if (name.find(".lora_A.") != std::string::npos || name.find(".lora_B.") != std::string::npos) return false;  // the adapter computes in fp32
  if (profile == Profile::kOpenpiJax) {
    return detail::ends_with(name, "input_layernorm.dense.weight") || detail::ends_with(name, "input_layernorm.dense.bias") ||
           detail::ends_with(name, "post_attention_layernorm.dense.weight") || detail::ends_with(name, "post_attention_layernorm.dense.bias") ||
           detail::ends_with(name, "model.norm.dense.weight") || detail::ends_with(name, "model.norm.dense.bias");
  }
  if (profile != Profile::kF32MasterAutocast) return false;
  for (const char* tail : {"layernorm.weight", "layernorm.bias", "layer_norm1.weight", "layer_norm1.bias", "layer_norm2.weight",
                           "layer_norm2.bias", "model.norm.weight", "position_embedding.weight", "embed_tokens.weight"}) {
    if (detail::ends_with(name, tail)) return false;
  }
  return true;
}
inline ShadowFn shadow_fn(Profile profile) {
  return [profile](const std::string& name) { return bf16_operand(profile, name); };
}

// The same as a ModelWeights::load argument.
inline ParamDTypeFn param_dtype_fn(Profile profile) {
  return [profile](const std::string& name, DType stored) { return param_dtype(profile, name, stored); };
}

}  // namespace pi05
}  // namespace flashrt_train
