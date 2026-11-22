#pragma once

#include <cstdint>
#include <string>
#include <vector>

// The Qwen3.5 family's text decoder (model_type qwen3_5): layers of two kinds sharing a residual stream, a Gated
// DeltaNet token mixer (linear_attention) or grouped-query attention with an output gate (full_attention), each
// followed by a SwiGLU MLP. Every dimension is read from the checkpoint's config.json; the kernels fix the head
// dimensions (256 for attention, 128 for the Gated DeltaNet).
namespace flashrt_train::qwen3_5 {

struct Config {
  int64_t vocab = 0, hidden = 0, intermediate = 0, layers = 0;
  int64_t heads = 0, kv_heads = 0, head_dim = 256;                        // full attention
  int64_t key_heads = 0, value_heads = 0, delta_head_dim = 128, conv_width = 4;  // Gated DeltaNet
  float norm_eps = 1e-6f;
  double rope_theta = 1e7, partial_rotary = 0.25;
  int64_t mrope_section[3] = {11, 11, 10};  // rotary frequencies per axis (t, h, w), interleaved
  std::vector<uint8_t> full_attention;       // per layer: 1 for full attention, 0 for the Gated DeltaNet

  int64_t rotary_dim() const { return static_cast<int64_t>(static_cast<double>(head_dim) * partial_rotary); }
  int64_t key_dim() const { return key_heads * delta_head_dim; }
  int64_t value_dim() const { return value_heads * delta_head_dim; }
  int64_t conv_channels() const { return 2 * key_dim() + value_dim(); }

  // config.json of a checkpoint directory (its "text_config" when the file holds the whole model's).
  static Config load(const std::string& dir);
};

// The family's image tower (the checkpoint's "vision_config"): patches of an image to a pre-norm transformer with a
// learned position table interpolated to the image's grid and a two-axis rotary embedding on q and k, then every
// merge x merge block of patches joined into one row of the decoder's width.
struct VisionConfig {
  int64_t depth = 0, hidden = 0, heads = 0, intermediate = 0;
  int64_t patch = 0, temporal = 0, merge = 0, channels = 3;
  int64_t positions = 0;   // rows of the position table (a square)
  int64_t out_hidden = 0;  // the decoder's width
  float norm_eps = 1e-6f;
  double rope_theta = 1e4;

  int64_t head_dim() const { return hidden / heads; }
  int64_t patch_inputs() const { return channels * temporal * patch * patch; }
  int64_t side() const;  // of the position table

  static VisionConfig load(const std::string& dir);
};

}  // namespace flashrt_train::qwen3_5
