#pragma once

#include <array>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "core/tensor.h"
#include "models/pi05/config.h"

namespace flashrt_train {
namespace pi05 {

// One training step's inputs, as the host's policy forward receives them after preprocessing.
struct StepInputs {
  int64_t batch = 0;
  std::array<DTensor, arch::kCameras> images;  // bf16 [B, 3, 224, 224] or [B, frames, 3, 224, 224] (oldest to current), mapped to [-1, 1]
  DTensor lang_tokens;                         // int64 [B, text_tokens]
  std::vector<uint8_t> lang_masks;             // host [B, text_tokens], 1 = valid token
  std::vector<uint8_t> image_masks;            // host [B, cameras], 1 = the camera is present (the host's image_masks); empty:
                                               // all present. An absent camera's tokens are padding: no token attends them
                                               // and they do not count in the positions.
  DTensor actions;                             // bf16 or f32 [B, S, A] (the dtype the host feeds its forward)
  DTensor noise;                               // f32 [B, S, A]
  // Flow-matching sample times, one per sample (host values; the step makes the device copy). Objectives that fix their
  // times leave it empty.
  std::vector<float> time;
  // Per-element weights of the loss (the host's padding mask): bf16 or f32 [B, S, A]. Empty: every element weighs 1.
  // With it the loss is sum(loss * w) / max(bf16(sum(w)), 1), as the host forms it from a bf16 mask.
  DTensor loss_mask;
  // Soft prompt (Config::soft_prompt_tokens > 0): the dataset id of every sample (host [B]) selecting its prompt rows.
  std::vector<int64_t> dataset_id;
  // Objectives whose loss lives in the host (the policy objective: a reinforcement-learning loss over the velocity):
  // d loss / d pi, f32 [B, S, A], read by the backward. Empty until the host has it.
  DTensor cotangent;
};

struct StepOutputs {
  DTensor loss_elements;  // f32 [B, S, A]
  double loss_mean = 0.0;
};

// Receives named intermediate tensors (the reference dump's capture points).
using CaptureFn = std::function<void(const std::string& name, const DTensor& value)>;

// Test hooks (e.g. perturb the prefix to measure the network's own sensitivity to bf16 rounding).
struct ForwardHooks {
  std::function<void(DTensor& prefix)> after_prefix;
  // The suffix (every block's projected actions, bf16 [B, blocks * S, D]) as the joint layers first see it.
  std::function<void(DTensor& suffix)> after_suffix;
  // SigLIP layer-0 input (patch embeddings + position embeddings) per camera.
  std::function<void(int camera, DTensor& embeddings)> after_patch_embedding;
  // Every joint layer's outputs (bf16 residual streams; the last layer's prefix is not computed and arrives empty).
  std::function<void(int64_t layer, DTensor& prefix, DTensor& suffix)> after_joint_layer;
};

// Host-side construction shared with tests. joint = 3 * 256 + text_len + blocks * suffix_len.
// allowed[b, q, k] = 1 where query token q attends key k: prefix tokens attend the valid prefix; each suffix block attends
// the valid prefix and its own block (bidirectional inside the block, nothing across blocks). lang_masks is laid out with
// `text_tokens` columns per sample; only its first `text_len` columns are in the prefix.
std::vector<uint8_t> build_attention_allowed(const std::vector<uint8_t>& lang_masks, int64_t batch, const Config& config,
                                             int64_t text_len, int blocks, int64_t soft_len = 0,
                                             const std::vector<uint8_t>& image_masks = {});
// positions[b, t]: prefix tokens count valid tokens from 0; every suffix block continues from the prefix's valid count.
std::vector<int64_t> build_position_ids(const std::vector<uint8_t>& lang_masks, int64_t batch, const Config& config,
                                        int64_t text_len, int blocks, int64_t soft_len = 0,
                                        const std::vector<uint8_t>& image_masks = {});

}  // namespace pi05
}  // namespace flashrt_train
