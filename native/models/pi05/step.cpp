#include "models/pi05/step.h"

#include <cmath>
#include <stdexcept>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <map>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>

#include "kernels/kernels.h"
#include "core/profile.h"

namespace flashrt_train {
namespace pi05 {
namespace {

using namespace arch;

const std::string kVision = "model.paligemma_with_expert.paligemma.model.vision_tower.vision_model.";
const std::string kProjector = "model.paligemma_with_expert.paligemma.model.multi_modal_projector.linear";
const std::string kEmbed = "model.paligemma_with_expert.paligemma.model.language_model.embed_tokens.weight";
const std::string kSoftPrompt = "model.soft_prompt_embeddings";  // [candidates, tokens, 2048], rows selected by dataset id
const std::string kVlm = "model.paligemma_with_expert.paligemma.model.language_model.layers.";
const std::string kExpert = "model.paligemma_with_expert.gemma_expert.model.layers.";
const std::string kExpertNorm = "model.paligemma_with_expert.gemma_expert.model.norm.dense";

std::string layer_name(const std::string& base, int64_t layer, const std::string& leaf) {
  return base + std::to_string(layer) + "." + leaf;
}

// The VLM MLP runs over this many samples at a time, in the forward and in the backward's recompute alike (identical
// GEMM shapes, so the recompute is bit-identical); bounds its activation memory independently of the batch.
// FRT_TRAIN_MLP_CHUNK_SAMPLES overrides the default of 8 (read once per process). Measured on a 32 GB GPU with the optimizer:
// B=8 4 → 8 samples 1218 → 1199 ms; B=16 4 / 8 / 16 samples 2370 / 2327 / 2370 ms (at 16 the recompute no longer has
// room to keep the attention probabilities).
const int64_t kMlpChunkSamples = [] {
  const char* env = std::getenv("FRT_TRAIN_MLP_CHUNK_SAMPLES");
  return env ? std::max<int64_t>(1, std::atoll(env)) : int64_t{8};
}();

// The policy schedule's prefix runs the same MLP over this many samples at a time under invariant GEMM algorithms
// (FRT_TRAIN_POLICY_MLP_CHUNK_SAMPLES overrides; never fewer than the training forward's chunk).
// The policy schedule's prefix pass over the text columns up to the batch's last valid one (the columns behind it are
// padding in every sample: no row reads them, and their keys and values are stored as zeros). The linears stay
// declared at the whole layout's rows per sample (Blas::UnitScope): the pinned algorithm of a linear is picked at its
// rows per sample, and a batch's row count must not choose it. "all" computes every column, as the training forward
// without dynamic text does.
const bool kPolicyValidTextRows = [] {
  const char* env = std::getenv("FRT_TRAIN_POLICY_TEXT_ROWS");
  if (!env || std::string(env) == "valid") return true;
  if (std::string(env) == "all") return false;
  throw std::runtime_error("FRT_TRAIN_POLICY_TEXT_ROWS must be valid or all");
}();

// The rows of that pass are rounded up to a multiple of this (a few padding columns kept): the products' row count.
const int64_t kPolicyRowMultiple = [] {
  const char* env = std::getenv("FRT_TRAIN_POLICY_ROW_MULTIPLE");
  if (!env) return int64_t{1};
  const long value = std::strtol(env, nullptr, 10);
  if (value < 1) throw std::runtime_error("FRT_TRAIN_POLICY_ROW_MULTIPLE must be a positive integer");
  return static_cast<int64_t>(value);
}();

const int64_t kPolicyMlpChunkSamples = [] {
  const char* env = std::getenv("FRT_TRAIN_POLICY_MLP_CHUNK_SAMPLES");
  return env ? std::max<int64_t>(1, std::atoll(env)) : int64_t{32};
}();

// The VLM MLP's gate and up projections as one GEMM over their adjacent weights (one [2F, D] matrix in the parameter
// layout, one [2F, D] gradient): the same forward products; the input gradient is one fp32 accumulation over both
// instead of two accumulated through bf16 (FRT_TRAIN_MLP_GATE_UP=split restores the two GEMMs).
bool fused_gate_up_setting() {
  static const bool fused = [] {
    const char* env = std::getenv("FRT_TRAIN_MLP_GATE_UP");
    if (!env || std::strcmp(env, "fused") == 0) return true;
    if (std::strcmp(env, "split") == 0) return false;
    throw std::runtime_error("FRT_TRAIN_MLP_GATE_UP must be fused or split");
  }();
  return fused;
}

// A rollout's velocity evaluations through the fused boundaries and the schedule's conditioning computed once
// (Step::policy_conditions), or call by call as the taped evaluation runs them (FRT_TRAIN_POLICY_FUSED=0). The same bits.
// Read when a step is built, so one process can hold a step of each form (tools/pi05/policy_fused_check.py).
bool policy_fused_setting() {
  const char* env = std::getenv("FRT_TRAIN_POLICY_FUSED");
  if (!env || std::strcmp(env, "1") == 0) return true;
  if (std::strcmp(env, "0") == 0) return false;
  throw std::runtime_error("FRT_TRAIN_POLICY_FUSED must be 0 or 1");
}

// Image history: the causal attention over frames as one fused kernel on the frame-major rows (temporal.cu), or as
// the time-major permutes + batched GEMM + masked softmax + GEMM path it replaces (FRT_TRAIN_TEMPORAL_ATTENTION=split).
bool fused_temporal_attention_setting() {
  static const bool fused = [] {
    const char* env = std::getenv("FRT_TRAIN_TEMPORAL_ATTENTION");
    if (!env || std::strcmp(env, "fused") == 0) return true;
    if (std::strcmp(env, "split") == 0) return false;
    throw std::runtime_error("FRT_TRAIN_TEMPORAL_ATTENTION must be fused or split");
  }();
  return fused;
}

// SigLIP attention as fused kernels on the token-major projection rows (vision_attention.cu), or as the head permutes +
// batched GEMM + masked softmax + GEMM path it replaces (FRT_TRAIN_VISION_ATTENTION=split).
bool fused_vision_attention_setting() {
  static const bool fused = [] {
    const char* env = std::getenv("FRT_TRAIN_VISION_ATTENTION");
    if (!env || std::strcmp(env, "fused") == 0) return true;
    if (std::strcmp(env, "split") == 0) return false;
    throw std::runtime_error("FRT_TRAIN_VISION_ATTENTION must be fused or split");
  }();
  return fused;
}

// The joint attention GEMMs over the padded key pitch instead of the exact key count (FRT_TRAIN_KEY_EXTENT=exact keeps
// the exact extent): a key extent that is a multiple of 8 runs cuBLASLt's aligned kernels (2-3x faster P V, dS K,
// Q K^T and dO V^T); the padding keys multiply exact zeros.
bool padded_key_extent_setting() {
  static const bool padded = [] {
    const char* env = std::getenv("FRT_TRAIN_KEY_EXTENT");
    if (!env || std::strcmp(env, "padded") == 0) return true;
    if (std::strcmp(env, "exact") == 0) return false;
    throw std::runtime_error("FRT_TRAIN_KEY_EXTENT must be padded or exact");
  }();
  return padded;
}

uint16_t* u16(const DTensor& t) { return t.as<uint16_t>(); }
float* f32(const DTensor& t) { return t.as<float>(); }

// Element `offset` of t, and a view of t starting there.
void* at(const DTensor& t, int64_t offset) { return static_cast<char*>(t.data) + offset * static_cast<int64_t>(dtype_size(t.dtype)); }
DTensor view(const DTensor& t, int64_t offset, std::vector<int64_t> shape) { return {at(t, offset), std::move(shape), t.dtype}; }

bool aligned_key_pitch_setting() {
  static const bool aligned = [] {
    const char* env = std::getenv("FRT_TRAIN_KEY_PITCH");
    if (!env || std::strcmp(env, "aligned") == 0) return true;
    if (std::strcmp(env, "packed") == 0) return false;
    throw std::runtime_error("FRT_TRAIN_KEY_PITCH must be packed or aligned");
  }();
  return aligned;
}

// Joint attention scores kept in fp32 up to the softmax (FRT_TRAIN_ATTENTION_LOGITS=fp32; see Step::set_fp32_attention_logits).
bool fp32_attention_logits_setting() {
  static const bool on = [] {
    const char* env = std::getenv("FRT_TRAIN_ATTENTION_LOGITS");
    if (!env || std::strcmp(env, "bf16") == 0) return false;
    if (std::strcmp(env, "fp32") == 0) return true;
    throw std::runtime_error("FRT_TRAIN_ATTENTION_LOGITS must be bf16 or fp32");
  }();
  return on;
}

// Row pitch of the kept fp32 attention probabilities: the bf16 logits and probabilities keep the packed key pitch the
// GEMMs read, the fp32 copy (read by the softmax backward alone) a multiple of 8 so its rows take 16-byte stores.
int64_t probs_pitch(int64_t key_pitch) { return (key_pitch + 7) / 8 * 8; }

// The joint attention's masked softmax over logits of either dtype (bf16 scores rounded and scaled in bf16, fp32 scores
// scaled in fp32); writes bf16 probabilities and, when p32 is allocated, their fp32 copy for the backward.
void joint_softmax(const DTensor& logits, const uint8_t* mask, const DTensor& probs, const DTensor& p32, float scale, int64_t B, int64_t q_len,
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
void joint_softmax_backward(const DTensor& logits, const uint8_t* mask, const DTensor& d_probs, float scale, int64_t B, int64_t q_len, int64_t H,
                            int64_t k_len, int64_t k_pitch) {
  if (logits.dtype == DType::F32) {
    kernels::masked_softmax_backward_f32_logits(f32(logits), mask, u16(d_probs), u16(d_probs), scale, B, q_len, H, k_len, k_pitch);
  } else {
    kernels::masked_softmax_backward_bf16(u16(logits), mask, u16(d_probs), u16(d_probs), scale, B, q_len, H, k_len, k_pitch);
  }
}


// dst[b, dst_pos .. dst_pos + count) = src[b, src_pos .. src_pos + count), `width` elements per token.
// One strided copy kernel: the samples are the rows, a sample's token range the row width.
void copy_tokens(const DTensor& dst, int64_t dst_len, int64_t dst_pos, const DTensor& src, int64_t src_len, int64_t src_pos,
                 int64_t count, int64_t width, int64_t batch) {
  const int64_t eb = static_cast<int64_t>(dtype_size(dst.dtype));
  kernels::copy_rows(static_cast<char*>(dst.data) + dst_pos * width * eb, dst_len * width * eb, static_cast<const char*>(src.data) + src_pos * width * eb,
                     src_len * width * eb, count * width * eb, batch);
}

// Sinusoidal time embedding (min period 4e-3, max period 4), computed in float64 like the reference and rounded to fp32,
// the dtype an f32 time MLP sees; a bf16 time MLP sees it rounded once more.
std::vector<float> sinusoid_f32(const std::vector<float>& times) {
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

std::vector<uint16_t> sinusoid_bf16(const std::vector<float>& times) {
  const std::vector<float> values = sinusoid_f32(times);
  std::vector<uint16_t> out(values.size());
  for (size_t i = 0; i < values.size(); ++i) out[i] = f32_to_bf16(values[i]);
  return out;
}

// SiLU and its backward in the tensor's dtype (bf16 activations, or the f32 time path).
void silu(const DTensor& x, const DTensor& out) {
  if (x.dtype == DType::F32) {
    kernels::silu_f32(f32(x), f32(out), x.numel());
  } else {
    kernels::silu_bf16(u16(x), u16(out), x.numel());
  }
}

void silu_backward(const DTensor& x, const DTensor& grad_out, const DTensor& grad_in) {
  if (x.dtype == DType::F32) {
    kernels::silu_backward_f32(f32(x), f32(grad_out), f32(grad_in), x.numel());
  } else {
    kernels::silu_backward_bf16(u16(x), u16(grad_out), u16(grad_in), x.numel());
  }
}

}  // namespace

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
};

struct Step::SavedActivations {
  std::vector<SiglipCache> siglip;  // [layer] (the three cameras batched)
  std::vector<JointCache> joint;    // [layer]
};

Step::Step(const ModelWeights& weights, Blas& blas, Arena& arena, const Config& config, const Objective& objective)
    : weights_(weights), blas_(blas), arena_(arena), config_(config), objective_(objective), blocks_(objective.blocks()), f32_stream_(config.profile == Profile::kF32MasterAutocast),
      text_len_(config.text_tokens) {
  if (blocks_ < 1 || blocks_ > 2) throw std::runtime_error("pi05 step: an objective runs 1 or 2 suffix blocks");
  if (config_.text_tokens <= 0 || config_.suffix_len <= 0) throw std::runtime_error("pi05 step: text_tokens and suffix_len must be positive");
  if (config_.image_frames < 1 || config_.mem_attention_every < 1 || config_.mem_drop_after < 0 || config_.mem_drop_after > arch::kVisionLayers) {
    throw std::runtime_error("pi05 step: image_frames and mem_attention_every must be positive, mem_drop_after within the tower depth");
  }
  if (config_.image_frames > 1 && f32_stream_) throw std::runtime_error("pi05 step: image history is implemented for bf16 streams only");

  // ---- partial-parameter forms: what the frozen parameters leave out, and the LoRA pairs ----
  {
    const std::string vlm_layers = "language_model.layers.", vision_layers = "encoder.layers.";
    std::vector<bool> vlm_layer(kLayers, false);
    bool vision = false, vision_embed = false, projector = false, embed = false;
    int64_t lowest = kVisionLayers;
    for (const auto& p : weights_.params()) {
      if (!p.in_graph) continue;
      if (p.name.find("vision_tower") != std::string::npos) {
        vision = true;
        const size_t at = p.name.find(vision_layers);
        if (at != std::string::npos) {
          lowest = std::min<int64_t>(lowest, std::atoll(p.name.c_str() + at + vision_layers.size()));
        } else if (p.name.find("embeddings.") != std::string::npos) {
          vision_embed = true;
          lowest = 0;
        }
      } else if (p.name.find("multi_modal_projector") != std::string::npos) {
        projector = true;
      } else if (p.name.find("embed_tokens") != std::string::npos || p.name.find("lm_head") != std::string::npos ||
                 p.name.find("soft_prompt_embeddings") != std::string::npos) {
        embed = true;
      } else if (const size_t at = p.name.find(vlm_layers); at != std::string::npos) {
        const int64_t l = std::atoll(p.name.c_str() + at + vlm_layers.size());
        if (l >= 0 && l < kLayers) vlm_layer[l] = true;
      }
    }
    tower_backward_ = vision;
    tower_backward_from_ = vision ? lowest : kVisionLayers;
    tower_embed_backward_ = vision_embed;
    projector_backward_ = projector;
    prefix_grad_ = vision || projector || embed;
    vlm_backward_.assign(kLayers, false);
    bool below = prefix_grad_;
    for (int64_t l = 0; l < kLayers; ++l) {
      vlm_backward_[l] = vlm_layer[l] || below;
      below = below || vlm_layer[l];
      restricted_attention_ = restricted_attention_ || !vlm_backward_[l];
    }
  }
  for (const auto& p : weights_.params()) {
    const std::string tail = ".lora_A.weight";
    if (p.name.size() <= tail.size() || p.name.compare(p.name.size() - tail.size(), tail.size(), tail) != 0) continue;
    const std::string prefix = p.name.substr(0, p.name.size() - tail.size()), b = prefix + ".lora_B.weight";
    if (!weights_.contains(b)) throw std::runtime_error("pi05 step: LoRA factor without its pair: " + p.name);
    if (!weights_.contains(prefix + ".weight")) throw std::runtime_error("pi05 step: LoRA pair over a linear the step does not have: " + prefix);
    const ParamView& bw = weights_.get(b);
    if (p.dtype != DType::F32 || bw.dtype != DType::F32) throw std::runtime_error("pi05 step: LoRA factors must be fp32 (" + prefix + ")");
    if (p.shape.size() != 2 || bw.shape.size() != 2 || p.shape[0] != bw.shape[1]) throw std::runtime_error("pi05 step: LoRA pair shapes do not match at " + prefix);
    const ParamView& w = weights_.get(prefix + ".weight");
    if (w.shape[1] != p.shape[1] || w.shape[0] != bw.shape[0]) throw std::runtime_error("pi05 step: LoRA pair does not fit its linear at " + prefix);
    lora_[w.name] = {p.name, b};
  }
}

StepOutputs Forward::run(const StepInputs& inputs, const CaptureFn& capture, const ForwardHooks& hooks) {
  StepState state;
  return step_.forward(inputs, state, capture, hooks);
}

// ---- activation plan -------------------------------------------------------------------------------------
namespace {
size_t arena_bytes(int64_t nbytes) { return (static_cast<size_t>(nbytes) + 63) / 64 * 64; }  // Arena default alignment
}  // namespace

Step::ActivationPlan Step::plan_activations(int64_t B) const {
  const int64_t P = prefix_len(), S = config_.suffix_len, J = joint_len(), H = kHeads, HD = kHeadDim, DV = kVlmDim, DE = kExpertDim, K_A = P + S;
  const int64_t T = kVisionTokens, VD = kVisionDim, VH = kVisionHeads, VHD = kVisionHeadDim;
  ActivationPlan plan;
  plan.joint_core.assign(kLayers, false);
  plan.joint_mlp.assign(kLayers, false);
  plan.siglip.assign(kVisionLayers, false);
  const size_t budget = activation_budget_for(B);
  if (budget == 0) return plan;
  const int64_t BV = config_.cameras * B;  // the tower's batch

  // Bytes of what joint_layer / siglip_layer keep, tensor by tensor (4 bytes for fp32 statistics, 2 for bf16).
  size_t expert_block = 0;
  for (int64_t n : {B * S * DE * 2, B * 3 * DE * 2, B * S * 4, B * S * DE * 2, B * DE * 2, B * S * DV * 2, B * S * DE * 2,
                    B * S * DE * 2, B * 3 * DE * 2, B * S * 4, B * S * DE * 2, B * DE * 2, B * S * kExpertMlp * 2,
                    B * S * kExpertMlp * 2, B * S * kExpertMlp * 2, B * S * DE * 2}) {
    expert_block += arena_bytes(n);
  }
  size_t core = static_cast<size_t>(blocks_) * expert_block;
  const int64_t logits_elem = fp32_attention_logits_ ? 4 : 2;  // the kept attention logits' element size
  for (int64_t n : {B * P * 4, B * P * DV * 2, B * J * H * HD * 2, B * J * HD * 2, B * J * HD * 2, B * J * DV * 2,
                    B * K_A * H * K_A * logits_elem, B * S * H * K_A * logits_elem}) {
    core += arena_bytes(n);
  }
  const size_t vlm_post = 3 * arena_bytes(B * P * DV * 2) + arena_bytes(B * P * 4);  // att_p, r1_p, hn2_p, inv2_p
  const size_t mlp = 2 * arena_bytes(B * P * kVlmMlp * 2);
  // the tower's rows per layer: every frame of the history until the drop layer, the current frame after it
  auto siglip_bytes = [&](int64_t layer) {
    const int64_t F = vision_frames_at(layer), R = BV * F;
    size_t bytes = 0;
    for (int64_t n : {R * T * 4, R * T * 4, R * T * VD * 2, R * VH * T * VHD * 2, R * VH * T * VHD * 2, R * VH * T * VHD * 2,
                      R * T * VD * 2, R * T * VD * 2, R * T * 4, R * T * 4, R * T * VD * 2, R * T * kVisionMlp * 2}) {
      bytes += arena_bytes(n);  // lean cache: no probabilities, no GELU output
    }
    // the attention's kept state: the logits on the split path, the rows' max and sum on the fused one
    bytes += fused_vision_attention_ ? 2 * arena_bytes(R * VH * T * 4) : arena_bytes(R * VH * T * T * 2);
    if (temporal_layer(layer)) {  // the temporal attention's cache: statistics, normed input, q/k/v, logits, mixed, output
      for (int64_t n : {R * T * 4, R * T * 4, R * T * VD * 2, R * T * VD * 2, R * T * VD * 2, R * T * VD * 2, R * T * VD * 2, R * T * VD * 2}) {
        bytes += arena_bytes(n);
      }
      if (!fused_temporal_attention_) bytes += arena_bytes(BV * T * VH * F * F * 2);  // the split path keeps the logits
    }
    return bytes;
  };

  // Greedy by recompute time saved per byte (B=16 profile: joint cores ~14-21 ms/GB, VLM MLP ~9, SigLIP ~7).
  auto take = [&](size_t bytes) {
    if (bytes > budget - plan.bytes) return false;
    plan.bytes += bytes;
    return true;
  };
  // A layer whose VLM half is frozen keeps no VLM post-attention tensors and no MLP activations; a frozen tower keeps
  // nothing below its lowest trainable layer.
  for (int64_t l = 0; l < kLayers; ++l) plan.joint_core[l] = take(core + (l == kLayers - 1 || !vlm_backward_[l] ? 0 : vlm_post));
  for (int64_t l = 0; l < kLayers - 1; ++l) plan.joint_mlp[l] = vlm_backward_[l] && plan.joint_core[l] && take(mlp);
  for (int64_t l = tower_backward_ ? tower_backward_from_ : kVisionLayers; l < kVisionLayers; ++l) plan.siglip[l] = take(siglip_bytes(l));
  return plan;
}

// ---- helpers ---------------------------------------------------------------------------------------------
bool Step::default_aligned_key_pitch() { return aligned_key_pitch_setting(); }
bool Step::default_fused_gate_up() { return fused_gate_up_setting(); }
bool Step::default_policy_fused() { return policy_fused_setting(); }
bool Step::default_fp32_attention_logits() { return fp32_attention_logits_setting(); }
bool Step::default_fused_temporal_attention() { return fused_temporal_attention_setting(); }
bool Step::default_fused_vision_attention() { return fused_vision_attention_setting(); }
bool Step::default_padded_key_extent() { return padded_key_extent_setting(); }

// Whether gate and up can run as one GEMM: both bf16 weights in the graph, adjacent and unpadded in the parameter and
// the gradient layouts (one [2F, D] matrix each way).
bool Step::fused_gate_up(const ParamView& gate, const ParamView& up) const {
  return fused_gate_up_ && gate.dtype == DType::BF16 && up.dtype == DType::BF16 && gate.in_graph && up.in_graph &&
         up.offset == gate.offset + gate.nbytes && up.grad_offset == gate.grad_offset + gate.nbytes;
}

DTensor Step::alloc(DType dtype, std::vector<int64_t> shape) {
  DTensor t{nullptr, std::move(shape), dtype};
  t.data = arena_.alloc(t.nbytes());
  return t;
}

DTensor Step::zeros(DType dtype, std::vector<int64_t> shape) {
  DTensor t = alloc(dtype, std::move(shape));
  kernels::zero_bytes(t.data, static_cast<int64_t>(t.nbytes()));
  return t;
}

DTensor Step::copy_of(const DTensor& src) {
  DTensor t = alloc(src.dtype, src.shape);
  kernels::copy_rows(t.data, 0, src.data, 0, static_cast<int64_t>(src.nbytes()), 1);
  return t;
}

void* Step::staging(int slot, size_t nbytes) {
  PinnedBuffer& buffer = staging_[slot];
  if (buffer.nbytes() < nbytes) {
    cuda_synchronize();  // a queued upload may still read the old buffer
    buffer = PinnedBuffer(nbytes);
  }
  return buffer.data();
}

void* Step::param(const std::string& name) const { return weights_.device_ptr(weights_.get(name)); }

uint16_t* Step::grad(const std::string& name) const {
  const ParamView& p = weights_.get(name);
  if (!p.in_graph) throw std::runtime_error("no gradient slot for out-of-graph parameter " + name);
  return static_cast<uint16_t*>(static_cast<void*>(static_cast<char*>(static_cast<void*>(grads_)) + p.grad_offset));
}

DTensor Step::param_tensor(const std::string& name) const {
  const ParamView& p = weights_.get(name);
  return {weights_.device_ptr(p), p.shape, p.dtype};
}

// LayerNorm weight and bias gradients are written together: accumulate iff either was written before.
bool Step::ln_touch(const std::string& weight, const std::string& bias) {
  const bool w = touch(weight), b = touch(bias);
  return w || b;
}

DTensor Step::grad_tensor(const std::string& name) const {
  const ParamView& p = weights_.get(name);
  return {static_cast<void*>(grad(name)), p.shape, p.dtype};
}

DTensor Step::grad_slot(const std::string& name) {
  const ParamView& p = weights_.get(name);
  if (p.in_graph) return grad_tensor(name);
  return alloc(p.dtype, p.shape);
}

// PEFT's LoRA Linear: result = base(x) + lora_B(lora_A(x.to(fp32))) * scaling, the sum formed in fp32 (a bf16 result
// promoted) and rounded to the result's dtype. The factors are fp32, so the two small GEMMs run in true fp32.
void Step::lora_forward(const DTensor& x, const Lora& l, const DTensor& y) {
  const ParamView& a = weights_.get(l.a);
  const ParamView& b = weights_.get(l.b);
  const int64_t r = a.shape[0], in = a.shape[1], out = b.shape[0], rows = x.numel() / in;
  const size_t mark = arena_.mark();
  const DTensor xf = as_dtype(x, DType::F32);
  DTensor t = alloc(DType::F32, {rows, r});
  blas_.linear(DType::F32, xf.data, param(l.a), nullptr, t.data, rows, in, r);
  DTensor u = alloc(DType::F32, {rows, out});
  blas_.linear(DType::F32, t.data, param(l.b), nullptr, u.data, rows, r, out);
  const float scaling = static_cast<float>(config_.lora_scaling);
  if (y.dtype == DType::BF16) {
    kernels::add_scaled_f32_into_bf16(f32(u), scaling, u16(y), y.numel());
  } else {
    kernels::add_scaled_f32(f32(u), scaling, f32(y), y.numel());
  }
  arena_.release(mark);
}

void Step::lora_backward(const DTensor& x, const Lora& l, const DTensor& dy, DTensor* dx) {
  const ParamView& a = weights_.get(l.a);
  const ParamView& b = weights_.get(l.b);
  const int64_t r = a.shape[0], in = a.shape[1], out = b.shape[0], rows = x.numel() / in;
  const float scaling = static_cast<float>(config_.lora_scaling);
  const size_t mark = arena_.mark();
  const DTensor xf = as_dtype(x, DType::F32);
  // d(lora output) = widen(dy) * scaling: the result's cast back to its dtype hands the fp32 sum the bf16 gradient
  DTensor du = dy.dtype == DType::F32 && scaling == 1.0f ? dy : alloc(DType::F32, dy.shape);
  if (du.data != dy.data) {
    if (dy.dtype == DType::F32) {
      kernels::scale_f32(f32(dy), f32(du), scaling, dy.numel());
    } else {
      kernels::cast_bf16_to_f32(u16(dy), f32(du), dy.numel());
      if (scaling != 1.0f) kernels::scale_f32(f32(du), f32(du), scaling, du.numel());
    }
  }
  DTensor t = alloc(DType::F32, {rows, r});  // lora_A's output, recomputed (r columns)
  blas_.linear(DType::F32, xf.data, param(l.a), nullptr, t.data, rows, in, r);
  // dB[out, r] (+)= du^T t ; dt[rows, r] = du B ; dA[r, in] (+)= dt^T x ; dx (+)= dt A
  blas_.matmul(DType::F32, true, du.data, rows, out, false, t.data, rows, r, grad(l.b), 1, 1.0f, touch(l.b) ? 1.0f : 0.0f);
  DTensor dt = alloc(DType::F32, {rows, r});
  blas_.matmul(DType::F32, false, du.data, rows, out, false, param(l.b), out, r, dt.data, 1);
  blas_.matmul(DType::F32, true, dt.data, rows, r, false, xf.data, rows, in, grad(l.a), 1, 1.0f, touch(l.a) ? 1.0f : 0.0f);
  if (dx) {
    DTensor dxl = alloc(DType::F32, {rows, in});
    blas_.matmul(DType::F32, false, dt.data, rows, r, false, param(l.a), r, in, dxl.data, 1);
    if (dx->dtype == DType::BF16) {
      kernels::add_rounded_f32_into_bf16(f32(dxl), u16(*dx), dx->numel());  // through x.to(fp32): rounded, then summed with the base path's
    } else {
      kernels::add_f32(f32(*dx), f32(dxl), f32(*dx), dx->numel());
    }
  }
  arena_.release(mark);
}

DTensor Step::as_dtype(const DTensor& t, DType dtype) {
  if (t.dtype == dtype) return t;
  DTensor out = alloc(dtype, t.shape);
  if (dtype == DType::F32 && t.dtype == DType::BF16) {
    kernels::cast_bf16_to_f32(u16(t), f32(out), t.numel());
  } else if (dtype == DType::BF16 && t.dtype == DType::F32) {
    kernels::cast_f32_to_bf16(f32(t), u16(out), t.numel());
  } else {
    throw std::runtime_error("as_dtype: only bf16 <-> f32");
  }
  return out;
}

// Linear layers run in the dtype of their weights: bf16 for the backbone, f32 where the host keeps the layer in f32
// (ModelWeights dtype). The input must already be in that dtype; the step casts at the host's cast points.
DType Step::compute_dtype(const std::string& prefix) const {
  const auto& w = weights_.get(prefix + ".weight");
  return w.shadow ? DType::BF16 : w.dtype;
}

const void* Step::operand_ptr(const std::string& name) const {
  const ParamView& p = weights_.get(name);
  return p.shadow ? static_cast<const void*>(weights_.shadow_ptr(p)) : weights_.device_ptr(p);
}

void Step::linear_into(const DTensor& x, const std::string& prefix, bool has_bias, const DTensor& y, int64_t in_features) {
  const auto& w = weights_.get(prefix + ".weight");
  if (in_features == 0) in_features = w.shape[1];
  const int64_t out_features = w.shape[0];
  if (y.shape.back() != out_features || x.shape.back() != in_features || y.numel() / out_features != x.numel() / in_features) {
    throw std::runtime_error("linear shape mismatch at " + prefix + ": weight " + shape_str(w.shape) + " input " + shape_str(x.shape) +
                             " output " + shape_str(y.shape));
  }
  const DType cd = compute_dtype(prefix);  // autocast: bf16 from the shadows, whatever the fp32 master holds
  if (x.dtype != cd || y.dtype != cd) {
    throw std::runtime_error("linear dtype mismatch at " + prefix + ": computes in " + dtype_name(cd) + ", input " + dtype_name(x.dtype) +
                             " output " + dtype_name(y.dtype));
  }
  blas_.linear(cd, x.data, operand_ptr(prefix + ".weight"), has_bias ? operand_ptr(prefix + ".bias") : nullptr, y.data,
               x.numel() / in_features, in_features, out_features);
  if (const Lora* l = lora(w.name)) lora_forward(x, *l, y);
}

DTensor Step::linear(const DTensor& x, const std::string& prefix, bool has_bias, int64_t out_features,
                            int64_t in_features) {
  const auto& w = weights_.get(prefix + ".weight");
  if (w.shape[0] != out_features) {
    throw std::runtime_error("linear shape mismatch at " + prefix + ": weight " + shape_str(w.shape) + " input " + shape_str(x.shape));
  }
  std::vector<int64_t> shape = x.shape;
  shape.back() = out_features;
  DTensor y = alloc(compute_dtype(prefix), shape);
  linear_into(x, prefix, has_bias, y, in_features);
  return y;
}

void Step::linear_backward(const DTensor& x, const std::string& prefix, bool has_bias, const DTensor& dy, DTensor* dx,
                                  bool accumulate_dx, int64_t in_features) {
  const auto& w = weights_.get(prefix + ".weight");
  const int64_t out_features = w.shape[0];
  if (in_features == 0) in_features = w.shape[1];
  const int64_t rows = x.numel() / in_features;
  if (dy.numel() != rows * out_features) throw std::runtime_error("linear_backward shape mismatch at " + prefix);
  const DType cd = compute_dtype(prefix);
  if (x.dtype != cd || dy.dtype != cd || (dx && dx->dtype != cd)) {
    throw std::runtime_error("linear_backward dtype mismatch at " + prefix + ": computes in " + dtype_name(cd) + ", input " +
                             dtype_name(x.dtype) + " grad " + dtype_name(dy.dtype));
  }
  // dW[out, in] (+)= dY^T X: the first producer of a gradient writes it, the others accumulate. A parameter outside the
  // training graph (ParamView::in_graph) gets no gradient; its input gradient still flows.
  const Lora* l = lora(w.name);
  if (!w.in_graph) {
    if (dx) {
      blas_.linear_input_grad(cd, dy.data, operand_ptr(prefix + ".weight"), dx->data, rows, in_features, out_features, accumulate_dx ? 1.0f : 0.0f);
    }
    if (l) lora_backward(x, *l, dy, dx);
    return;
  }
  const bool accumulate_w = touch(prefix + ".weight");
  if (w.dtype == cd) {
    blas_.matmul(cd, true, dy.data, rows, out_features, false, x.data, rows, in_features, grad(prefix + ".weight"), 1, 1.0f,
                 accumulate_w ? 1.0f : 0.0f);
    if (has_bias) kernels::sum_rows_accumulate(dy, grad_tensor(prefix + ".bias"), rows, out_features, touch(prefix + ".bias"));
  } else {
    // autocast: the gradients of the bf16 copies, rounded to bf16, return through the cast to the fp32 master's gradients
    const size_t mark = arena_.mark();
    DTensor dw = alloc(cd, {out_features, in_features});
    blas_.matmul(cd, true, dy.data, rows, out_features, false, x.data, rows, in_features, dw.data, 1, 1.0f, 0.0f);
    kernels::add_bf16_into_f32(u16(dw), f32(grad_tensor(prefix + ".weight")), dw.numel(), accumulate_w);
    if (has_bias) {
      DTensor db = alloc(cd, {out_features});
      kernels::sum_rows_accumulate(dy, db, rows, out_features, false);
      kernels::add_bf16_into_f32(u16(db), f32(grad_tensor(prefix + ".bias")), out_features, touch(prefix + ".bias"));
    }
    arena_.release(mark);
  }
  if (dx) {
    blas_.linear_input_grad(cd, dy.data, operand_ptr(prefix + ".weight"), dx->data, rows, in_features, out_features, accumulate_dx ? 1.0f : 0.0f);
  }
  if (l) lora_backward(x, *l, dy, dx);
}

void Step::dense_backward(const StepState& st, int blk, const std::string& prefix, const DTensor& d_mod, std::vector<DTensor>& d_cond) {
  const DTensor& x = st.dense_conditions[blk];
  if (x.dtype == d_cond[blk].dtype) {
    linear_backward(x, prefix, true, d_mod, &d_cond[blk], true);
  } else {
    linear_backward_f32_input(x, prefix, true, d_mod, d_cond[blk], true);  // through the condition's cast to bf16
  }
}

void Step::linear_backward_f32_input(const DTensor& x, const std::string& prefix, bool has_bias, const DTensor& dy, const DTensor& dx,
                                            bool accumulate_dx, int64_t in_features) {
  if (dx.dtype != DType::F32) throw std::runtime_error("linear_backward_f32_input: dx must be fp32 at " + prefix);
  const size_t mark = arena_.mark();
  DTensor dx_b = alloc(DType::BF16, dx.shape);
  linear_backward(x, prefix, has_bias, dy, &dx_b, false, in_features);
  kernels::add_bf16_into_f32(u16(dx_b), f32(dx), dx.numel(), accumulate_dx);
  arena_.release(mark);
}

DTensor Step::gather_block(const DTensor& suffix, int block) {
  const int64_t B = suffix.shape[0], S = config_.suffix_len, W = suffix.shape[2];
  DTensor out = alloc(suffix.dtype, {B, S, W});
  copy_tokens(out, S, 0, suffix, blocks_ * S, block * S, S, W, B);
  return out;
}

// ---- SigLIP layer ------------------------------------------------------------------------------------------
void Step::siglip_layer(const DTensor& h_in_layer, DTensor& h_out, int64_t B, int64_t layer, SiglipCache& c, bool outputs, bool lean) {
  const int64_t T = kVisionTokens, D = kVisionDim, H = kVisionHeads, HD = kVisionHeadDim;
  const std::string base = kVision + "encoder.layers." + std::to_string(layer) + ".";
  const bool f32s = h_in_layer.dtype == DType::F32;  // fp32 residual stream (norms read fp32, hand the linears bf16)
  // image history: a temporal layer first attends over the frames of each token position; the spatial sub-layer reads
  // its output
  if (temporal_layer(layer)) siglip_temporal(h_in_layer, B / vision_frames_at(layer), vision_frames_at(layer), layer, c, lean);
  const DTensor& h_in = temporal_layer(layer) ? c.t_out : h_in_layer;
  c.ln1_mean = alloc(DType::F32, {B * T});
  c.ln1_inv = alloc(DType::F32, {B * T});
  c.ln1 = alloc(DType::BF16, {B, T, D});
  if (f32s) {
    kernels::row_mean_inv_std_f32(f32(h_in), f32(c.ln1_mean), f32(c.ln1_inv), kEps, B * T, D);
    kernels::layer_norm_from_stats_f32_to_bf16(f32(h_in), f32(c.ln1_mean), f32(c.ln1_inv),
                                               static_cast<const float*>(param(base + "layer_norm1.weight")),
                                               static_cast<const float*>(param(base + "layer_norm1.bias")), u16(c.ln1), B * T, D);
  } else {
    kernels::layer_norm_rows_bf16(u16(h_in), static_cast<uint16_t*>(param(base + "layer_norm1.weight")),
                                  static_cast<uint16_t*>(param(base + "layer_norm1.bias")), u16(c.ln1), f32(c.ln1_mean), f32(c.ln1_inv), kEps, B * T,
                                  D);
  }
  // Temporaries the backward never reads (q/k/v before the head permute, the mixed values, the projections) are scoped
  // so a cache the forward keeps holds only what the backward uses.
  const float scale = 1.0f / std::sqrt(static_cast<float>(HD));
  if (fused_vision_attention_) {
    // q, k, v stay in the token-major rows the projections wrote; the fused kernels attend per head on them and write
    // the mixed rows the out projection reads, keeping only the softmax rows' max and sum for the backward
    c.qh = linear(c.ln1, base + "self_attn.q_proj", true, D);
    c.kh = linear(c.ln1, base + "self_attn.k_proj", true, D);
    c.vh = linear(c.ln1, base + "self_attn.v_proj", true, D);
    c.att_m = alloc(DType::F32, {B * H * T});
    c.att_l = alloc(DType::F32, {B * H * T});
    c.attn = alloc(DType::BF16, {B, T, D});
    kernels::vision_attention_forward_bf16(u16(c.qh), u16(c.kh), u16(c.vh), u16(c.attn), f32(c.att_m), f32(c.att_l), scale, B, T, H, HD, D);
    c.h_mid = alloc(h_in.dtype, {B, T, D});
    const size_t mark = arena_.mark();
    DTensor attn_out = linear(c.attn, base + "self_attn.out_proj", true, D);
    if (f32s) {
      kernels::add_f32_bf16(f32(h_in), u16(attn_out), f32(c.h_mid), c.h_mid.numel());
    } else {
      kernels::add_bf16(u16(h_in), u16(attn_out), u16(c.h_mid), c.h_mid.numel());
    }
    arena_.release(mark);
  } else {
  c.qh = alloc(DType::BF16, {B * H, T, HD});
  c.kh = alloc(DType::BF16, {B * H, T, HD});
  c.vh = alloc(DType::BF16, {B * H, T, HD});
  {
    const size_t mark = arena_.mark();
    DTensor q = linear(c.ln1, base + "self_attn.q_proj", true, D);
    DTensor k = linear(c.ln1, base + "self_attn.k_proj", true, D);
    DTensor v = linear(c.ln1, base + "self_attn.v_proj", true, D);
    kernels::permute_blhd_to_bhld_bf16(u16(q), u16(c.qh), B, T, H, HD);
    kernels::permute_blhd_to_bhld_bf16(u16(k), u16(c.kh), B, T, H, HD);
    kernels::permute_blhd_to_bhld_bf16(u16(v), u16(c.vh), B, T, H, HD);
    arena_.release(mark);
  }
  c.logits = alloc(DType::BF16, {B * H, T, T});
  blas_.matmul_bf16(false, c.qh.data, T, HD, true, c.kh.data, T, HD, c.logits.data, B * H);
  if (!lean) {
    c.probs = alloc(DType::BF16, {B * H, T, T});
    kernels::masked_softmax_bf16(u16(c.logits), nullptr, u16(c.probs), scale, B * H, T, 1, T);
  }
  c.attn = alloc(DType::BF16, {B, T, D});
  c.h_mid = alloc(h_in.dtype, {B, T, D});
  {
    const size_t mark = arena_.mark();
    DTensor probs = c.probs;
    if (lean) {
      probs = alloc(DType::BF16, {B * H, T, T});
      kernels::masked_softmax_bf16(u16(c.logits), nullptr, u16(probs), scale, B * H, T, 1, T);
    }
    DTensor mixed = alloc(DType::BF16, {B * H, T, HD});
    blas_.matmul_bf16(false, probs.data, T, T, false, c.vh.data, T, HD, mixed.data, B * H);
    kernels::permute_bhld_to_blhd_bf16(u16(mixed), u16(c.attn), B, T, H, HD);
    DTensor attn_out = linear(c.attn, base + "self_attn.out_proj", true, D);
    if (f32s) {
      kernels::add_f32_bf16(f32(h_in), u16(attn_out), f32(c.h_mid), c.h_mid.numel());
    } else {
      kernels::add_bf16(u16(h_in), u16(attn_out), u16(c.h_mid), c.h_mid.numel());
    }
    arena_.release(mark);
  }
  }  // split attention

  c.ln2_mean = alloc(DType::F32, {B * T});
  c.ln2_inv = alloc(DType::F32, {B * T});
  c.ln2 = alloc(DType::BF16, {B, T, D});
  if (f32s) {
    kernels::row_mean_inv_std_f32(f32(c.h_mid), f32(c.ln2_mean), f32(c.ln2_inv), kEps, B * T, D);
    kernels::layer_norm_from_stats_f32_to_bf16(f32(c.h_mid), f32(c.ln2_mean), f32(c.ln2_inv),
                                               static_cast<const float*>(param(base + "layer_norm2.weight")),
                                               static_cast<const float*>(param(base + "layer_norm2.bias")), u16(c.ln2), B * T, D);
  } else {
    kernels::layer_norm_rows_bf16(u16(c.h_mid), static_cast<uint16_t*>(param(base + "layer_norm2.weight")),
                                  static_cast<uint16_t*>(param(base + "layer_norm2.bias")), u16(c.ln2), f32(c.ln2_mean), f32(c.ln2_inv), kEps, B * T,
                                  D);
  }
  c.fc1_pre = linear(c.ln2, base + "mlp.fc1", true, kVisionMlp);
  if (!lean) {
    c.fc1_act = alloc(DType::BF16, c.fc1_pre.shape);
    kernels::gelu_tanh_bf16(u16(c.fc1_pre), u16(c.fc1_act), c.fc1_pre.numel());
  }
  if (!outputs) return;
  const size_t mark = arena_.mark();
  DTensor act = c.fc1_act;
  if (lean) {
    act = alloc(DType::BF16, c.fc1_pre.shape);
    kernels::gelu_tanh_bf16(u16(c.fc1_pre), u16(act), c.fc1_pre.numel());
  }
  DTensor fc2 = linear(act, base + "mlp.fc2", true, D);
  if (f32s) {
    kernels::add_f32_bf16(f32(c.h_mid), u16(fc2), f32(h_out), h_out.numel());
  } else {
    kernels::add_bf16(u16(c.h_mid), u16(fc2), u16(h_out), h_out.numel());
  }
  arena_.release(mark);
}

void Step::siglip_layer_backward(const DTensor& h_in_layer, const SiglipCache& c, int64_t B, int64_t layer, const DTensor& d_out,
                                        DTensor& d_in_layer) {
  const int64_t T = kVisionTokens, D = kVisionDim, H = kVisionHeads, HD = kVisionHeadDim;
  const std::string base = kVision + "encoder.layers." + std::to_string(layer) + ".";
  const float scale = 1.0f / std::sqrt(static_cast<float>(HD));
  const bool f32s = h_in_layer.dtype == DType::F32;  // fp32 residual stream: the linears' bf16 gradients return through the casts
  if (d_out.dtype != h_in_layer.dtype || d_in_layer.dtype != h_in_layer.dtype) throw std::runtime_error("siglip_layer_backward: stream dtype mismatch");
  // image history: the spatial sub-layer's input is the temporal attention's output; its input gradient then goes back
  // through the temporal attention into the layer's input gradient
  const bool temporal = temporal_layer(layer);
  const DTensor& h_in = temporal ? c.t_out : h_in_layer;
  DTensor d_in = temporal ? alloc(h_in.dtype, {B, T, D}) : d_in_layer;
  // A lean cache rebuilds the GELU output and the softmax probabilities with the forward's kernels.
  DTensor fc1_act = c.fc1_act, probs = c.probs;
  if (!fc1_act.data) {
    fc1_act = alloc(DType::BF16, c.fc1_pre.shape);
    kernels::gelu_tanh_bf16(u16(c.fc1_pre), u16(fc1_act), c.fc1_pre.numel());
  }
  if (!probs.data && !fused_vision_attention_) {
    probs = alloc(DType::BF16, {B * H, T, T});
    kernels::masked_softmax_bf16(u16(c.logits), nullptr, u16(probs), scale, B * H, T, 1, T);
  }
  // h_out = h_mid + fc2(gelu(fc1(ln2(h_mid))))
  DTensor d_h_mid = copy_of(d_out);
  DTensor d_fc1 = alloc(DType::BF16, fc1_act.shape);
  linear_backward(fc1_act, base + "mlp.fc2", true, as_dtype(d_out, DType::BF16), &d_fc1, false);
  kernels::gelu_tanh_backward_bf16(u16(c.fc1_pre), u16(d_fc1), u16(d_fc1), d_fc1.numel());
  DTensor d_norm2 = alloc(h_in.dtype, {B, T, D});
  if (f32s) {
    DTensor d_ln2 = alloc(DType::F32, {B, T, D});
    linear_backward_f32_input(c.ln2, base + "mlp.fc1", true, d_fc1, d_ln2, false);
    kernels::layer_norm_backward_f32(f32(c.h_mid), f32(c.ln2_mean), f32(c.ln2_inv), static_cast<const float*>(param(base + "layer_norm2.weight")),
                                     f32(d_ln2), f32(d_norm2), f32(grad_slot(base + "layer_norm2.weight")), f32(grad_slot(base + "layer_norm2.bias")),
                                     B * T, D, ln_touch(base + "layer_norm2.weight", base + "layer_norm2.bias"));
    kernels::add_f32(f32(d_h_mid), f32(d_norm2), f32(d_h_mid), d_h_mid.numel());
  } else {
    DTensor d_ln2 = alloc(DType::BF16, {B, T, D});
    linear_backward(c.ln2, base + "mlp.fc1", true, d_fc1, &d_ln2, false);
    kernels::layer_norm_backward_bf16(u16(c.h_mid), f32(c.ln2_mean), f32(c.ln2_inv), static_cast<uint16_t*>(param(base + "layer_norm2.weight")),
                                      u16(d_ln2), u16(d_norm2), u16(grad_slot(base + "layer_norm2.weight")), u16(grad_slot(base + "layer_norm2.bias")), B * T, D,
                                      ln_touch(base + "layer_norm2.weight", base + "layer_norm2.bias"));
    kernels::add_bf16(u16(d_h_mid), u16(d_norm2), u16(d_h_mid), d_h_mid.numel());
  }

  // h_mid = h_in + out_proj(attention(ln1(h_in)))
  DTensor d_attn = alloc(DType::BF16, {B, T, D});
  linear_backward(c.attn, base + "self_attn.out_proj", true, as_dtype(d_h_mid, DType::BF16), &d_attn, false);
  DTensor d_q = alloc(DType::BF16, {B, T, D}), d_k = alloc(DType::BF16, {B, T, D}), d_v = alloc(DType::BF16, {B, T, D});
  if (fused_vision_attention_) {
    const size_t mark = arena_.mark();
    DTensor row_dot = alloc(DType::F32, {B * H * T});
    kernels::vision_attention_backward_bf16(u16(c.qh), u16(c.kh), u16(c.vh), u16(d_attn), f32(c.att_m), f32(c.att_l), f32(row_dot), u16(d_q), u16(d_k),
                                            u16(d_v), scale, B, T, H, HD, D);
    arena_.release(mark);
  } else {
    DTensor d_mixed = alloc(DType::BF16, {B * H, T, HD});
    kernels::permute_blhd_to_bhld_bf16(u16(d_attn), u16(d_mixed), B, T, H, HD);
    DTensor d_probs = alloc(DType::BF16, {B * H, T, T});
    blas_.matmul_bf16(false, d_mixed.data, T, HD, true, c.vh.data, T, HD, d_probs.data, B * H);
    DTensor d_vh = alloc(DType::BF16, {B * H, T, HD});
    blas_.matmul_bf16(true, probs.data, T, T, false, d_mixed.data, T, HD, d_vh.data, B * H);
    kernels::masked_softmax_backward_bf16(u16(c.logits), nullptr, u16(d_probs), u16(d_probs), scale, B * H, T, 1, T);
    DTensor d_qh = alloc(DType::BF16, {B * H, T, HD}), d_kh = alloc(DType::BF16, {B * H, T, HD});
    blas_.matmul_bf16(false, d_probs.data, T, T, false, c.kh.data, T, HD, d_qh.data, B * H);
    blas_.matmul_bf16(true, d_probs.data, T, T, false, c.qh.data, T, HD, d_kh.data, B * H);
    kernels::permute_bhld_to_blhd_bf16(u16(d_qh), u16(d_q), B, T, H, HD);
    kernels::permute_bhld_to_blhd_bf16(u16(d_kh), u16(d_k), B, T, H, HD);
    kernels::permute_bhld_to_blhd_bf16(u16(d_vh), u16(d_v), B, T, H, HD);
  }
  DTensor d_norm1 = alloc(h_in.dtype, {B, T, D});
  if (f32s) {  // the three projections' input gradients return to fp32 and are summed there
    DTensor d_ln1 = alloc(DType::F32, {B, T, D});
    linear_backward_f32_input(c.ln1, base + "self_attn.q_proj", true, d_q, d_ln1, false);
    linear_backward_f32_input(c.ln1, base + "self_attn.k_proj", true, d_k, d_ln1, true);
    linear_backward_f32_input(c.ln1, base + "self_attn.v_proj", true, d_v, d_ln1, true);
    kernels::layer_norm_backward_f32(f32(h_in), f32(c.ln1_mean), f32(c.ln1_inv), static_cast<const float*>(param(base + "layer_norm1.weight")),
                                     f32(d_ln1), f32(d_norm1), f32(grad_slot(base + "layer_norm1.weight")), f32(grad_slot(base + "layer_norm1.bias")),
                                     B * T, D, ln_touch(base + "layer_norm1.weight", base + "layer_norm1.bias"));
    kernels::add_f32(f32(d_h_mid), f32(d_norm1), f32(d_in), d_in.numel());
  } else {
    DTensor d_ln1 = alloc(DType::BF16, {B, T, D});
    linear_backward(c.ln1, base + "self_attn.q_proj", true, d_q, &d_ln1, false);
    linear_backward(c.ln1, base + "self_attn.k_proj", true, d_k, &d_ln1, true);
    linear_backward(c.ln1, base + "self_attn.v_proj", true, d_v, &d_ln1, true);
    kernels::layer_norm_backward_bf16(u16(h_in), f32(c.ln1_mean), f32(c.ln1_inv), static_cast<uint16_t*>(param(base + "layer_norm1.weight")),
                                      u16(d_ln1), u16(d_norm1), u16(grad_slot(base + "layer_norm1.weight")), u16(grad_slot(base + "layer_norm1.bias")), B * T, D,
                                      ln_touch(base + "layer_norm1.weight", base + "layer_norm1.bias"));
    kernels::add_bf16(u16(d_h_mid), u16(d_norm1), u16(d_in), d_in.numel());
  }
  if (temporal) siglip_temporal_backward(h_in_layer, c, B / vision_frames_at(layer), vision_frames_at(layer), layer, d_in, d_in_layer);
}

// ---- image history: the causal attention over the frames of each token position ---------------------------------
// The host (st_siglip_encoder.py): h_t = x permuted to [(b, n), t, d]; h_t + out_proj(causal_attention(layer_norm1(h_t)))
// with the layer's q/k/v/out projections; the rows of a (sequence, token) are its frames. Rows stay frame-major here
// ((s, f, t) rows); q/k/v are permuted to [(s, t, h), f, d] for the batched attention and the mixed values back.
void Step::siglip_temporal(const DTensor& h_in, int64_t S, int64_t F, int64_t layer, SiglipCache& c, bool lean) {
  const int64_t T = kVisionTokens, D = kVisionDim, H = kVisionHeads, HD = kVisionHeadDim;
  const int64_t R = S * F * T, Q = S * T * H;  // rows; attention batch entries (one per sequence, token and head)
  const std::string base = kVision + "encoder.layers." + std::to_string(layer) + ".";
  if (h_in.dtype != DType::BF16) throw std::runtime_error("siglip_temporal: bf16 stream only");
  if (!st_causal_frames_.data) throw std::runtime_error("siglip_temporal: no causal mask for this step");
  c.t_ln1_mean = alloc(DType::F32, {R});
  c.t_ln1_inv = alloc(DType::F32, {R});
  c.t_ln1 = alloc(DType::BF16, {R, D});
  kernels::layer_norm_rows_bf16(u16(h_in), static_cast<uint16_t*>(param(base + "layer_norm1.weight")),
                                static_cast<uint16_t*>(param(base + "layer_norm1.bias")), u16(c.t_ln1), f32(c.t_ln1_mean), f32(c.t_ln1_inv), kEps, R,
                                D);
  const float scale = 1.0f / std::sqrt(static_cast<float>(HD));
  if (fused_temporal_attention_) {
    // q, k, v stay in the frame-major rows the projections wrote; one kernel attends over the frames of every
    // (sequence, token, head) and writes the mixed rows the out projection reads (no logits or probabilities kept)
    c.t_qh = linear(c.t_ln1, base + "self_attn.q_proj", true, D);
    c.t_kh = linear(c.t_ln1, base + "self_attn.k_proj", true, D);
    c.t_vh = linear(c.t_ln1, base + "self_attn.v_proj", true, D);
    c.t_attn = alloc(DType::BF16, {R, D});
    kernels::temporal_attention_forward_bf16(u16(c.t_qh), u16(c.t_kh), u16(c.t_vh), u16(c.t_attn), scale, S, F, T, H, HD);
    c.t_out = alloc(DType::BF16, {R, D});
    const size_t mark = arena_.mark();
    DTensor attn_out = linear(c.t_attn, base + "self_attn.out_proj", true, D);
    kernels::add_bf16(u16(h_in), u16(attn_out), u16(c.t_out), c.t_out.numel());
    arena_.release(mark);
    return;
  }
  c.t_qh = alloc(DType::BF16, {Q, F, HD});
  c.t_kh = alloc(DType::BF16, {Q, F, HD});
  c.t_vh = alloc(DType::BF16, {Q, F, HD});
  {
    const size_t mark = arena_.mark();
    DTensor q = linear(c.t_ln1, base + "self_attn.q_proj", true, D);
    DTensor k = linear(c.t_ln1, base + "self_attn.k_proj", true, D);
    DTensor v = linear(c.t_ln1, base + "self_attn.v_proj", true, D);
    kernels::frames_to_time_major_bf16(u16(q), u16(c.t_qh), S, F, T, H, HD);
    kernels::frames_to_time_major_bf16(u16(k), u16(c.t_kh), S, F, T, H, HD);
    kernels::frames_to_time_major_bf16(u16(v), u16(c.t_vh), S, F, T, H, HD);
    arena_.release(mark);
  }
  c.t_logits = alloc(DType::BF16, {Q, F, F});
  blas_.matmul_bf16(false, c.t_qh.data, F, HD, true, c.t_kh.data, F, HD, c.t_logits.data, Q);
  const uint8_t* causal = st_causal_frames_.as<uint8_t>();
  if (!lean) {
    c.t_probs = alloc(DType::BF16, {Q, F, F});
    kernels::masked_softmax_bf16(u16(c.t_logits), causal, u16(c.t_probs), scale, Q, F, 1, F);
  }
  c.t_attn = alloc(DType::BF16, {R, D});
  c.t_out = alloc(DType::BF16, {R, D});
  {
    const size_t mark = arena_.mark();
    DTensor probs = c.t_probs;
    if (lean) {
      probs = alloc(DType::BF16, {Q, F, F});
      kernels::masked_softmax_bf16(u16(c.t_logits), causal, u16(probs), scale, Q, F, 1, F);
    }
    DTensor mixed = alloc(DType::BF16, {Q, F, HD});
    blas_.matmul_bf16(false, probs.data, F, F, false, c.t_vh.data, F, HD, mixed.data, Q);
    kernels::time_major_to_frames_bf16(u16(mixed), u16(c.t_attn), S, F, T, H, HD);
    DTensor attn_out = linear(c.t_attn, base + "self_attn.out_proj", true, D);
    kernels::add_bf16(u16(h_in), u16(attn_out), u16(c.t_out), c.t_out.numel());
    arena_.release(mark);
  }
}

// The split path's attention backward: time-major gradients through the batched GEMMs and the masked softmax backward,
// permuted back to frame-major rows.
void Step::temporal_attention_backward_split(const SiglipCache& c, int64_t S, int64_t F, int64_t Q, float scale, const DTensor& d_attn, DTensor& d_q,
                                             DTensor& d_k, DTensor& d_v) {
  const int64_t T = kVisionTokens, H = kVisionHeads, HD = kVisionHeadDim;
  const uint8_t* causal = st_causal_frames_.as<uint8_t>();
  DTensor probs = c.t_probs;
  if (!probs.data) {
    probs = alloc(DType::BF16, {Q, F, F});
    kernels::masked_softmax_bf16(u16(c.t_logits), causal, u16(probs), scale, Q, F, 1, F);
  }
  DTensor d_mixed = alloc(DType::BF16, {Q, F, HD});
  kernels::frames_to_time_major_bf16(u16(d_attn), u16(d_mixed), S, F, T, H, HD);
  DTensor d_probs = alloc(DType::BF16, {Q, F, F});
  blas_.matmul_bf16(false, d_mixed.data, F, HD, true, c.t_vh.data, F, HD, d_probs.data, Q);
  DTensor d_vh = alloc(DType::BF16, {Q, F, HD});
  blas_.matmul_bf16(true, probs.data, F, F, false, d_mixed.data, F, HD, d_vh.data, Q);
  kernels::masked_softmax_backward_bf16(u16(c.t_logits), causal, u16(d_probs), u16(d_probs), scale, Q, F, 1, F);
  DTensor d_qh = alloc(DType::BF16, {Q, F, HD}), d_kh = alloc(DType::BF16, {Q, F, HD});
  blas_.matmul_bf16(false, d_probs.data, F, F, false, c.t_kh.data, F, HD, d_qh.data, Q);
  blas_.matmul_bf16(true, d_probs.data, F, F, false, c.t_qh.data, F, HD, d_kh.data, Q);
  kernels::time_major_to_frames_bf16(u16(d_qh), u16(d_q), S, F, T, H, HD);
  kernels::time_major_to_frames_bf16(u16(d_kh), u16(d_k), S, F, T, H, HD);
  kernels::time_major_to_frames_bf16(u16(d_vh), u16(d_v), S, F, T, H, HD);
}

void Step::siglip_temporal_backward(const DTensor& h_in, const SiglipCache& c, int64_t S, int64_t F, int64_t layer, const DTensor& d_out,
                                           DTensor& d_in) {
  const int64_t T = kVisionTokens, D = kVisionDim, H = kVisionHeads, HD = kVisionHeadDim;
  const int64_t R = S * F * T, Q = S * T * H;
  const std::string base = kVision + "encoder.layers." + std::to_string(layer) + ".";
  const float scale = 1.0f / std::sqrt(static_cast<float>(HD));
  // t_out = h_in + out_proj(attention(ln1(h_in)))
  DTensor d_attn = alloc(DType::BF16, {R, D});
  linear_backward(c.t_attn, base + "self_attn.out_proj", true, d_out, &d_attn, false);
  DTensor d_q = alloc(DType::BF16, {R, D}), d_k = alloc(DType::BF16, {R, D}), d_v = alloc(DType::BF16, {R, D});
  if (fused_temporal_attention_) {
    kernels::temporal_attention_backward_bf16(u16(c.t_qh), u16(c.t_kh), u16(c.t_vh), u16(d_attn), u16(d_q), u16(d_k), u16(d_v), scale, S, F, T, H, HD);
  } else {
    temporal_attention_backward_split(c, S, F, Q, scale, d_attn, d_q, d_k, d_v);
  }
  DTensor d_ln1 = alloc(DType::BF16, {R, D});
  linear_backward(c.t_ln1, base + "self_attn.q_proj", true, d_q, &d_ln1, false);
  linear_backward(c.t_ln1, base + "self_attn.k_proj", true, d_k, &d_ln1, true);
  linear_backward(c.t_ln1, base + "self_attn.v_proj", true, d_v, &d_ln1, true);
  DTensor d_norm1 = alloc(DType::BF16, {R, D});
  kernels::layer_norm_backward_bf16(u16(h_in), f32(c.t_ln1_mean), f32(c.t_ln1_inv), static_cast<uint16_t*>(param(base + "layer_norm1.weight")),
                                    u16(d_ln1), u16(d_norm1), grad(base + "layer_norm1.weight"), grad(base + "layer_norm1.bias"), R, D,
                                    ln_touch(base + "layer_norm1.weight", base + "layer_norm1.bias"));
  kernels::add_bf16(u16(d_out), u16(d_norm1), u16(d_in), d_in.numel());
}

// ---- joint layer -------------------------------------------------------------------------------------------
// Block B's keys and values for every sample: the prefix rows followed by the block's own rows, [B, K_A, HD] each,
// two strided copies per tensor.
void Step::gather_block_b_kv(const JointCache& c, const DTensor& k_b, const DTensor& v_b, int64_t rows) {
  const int64_t B = c.k_rot.shape[0], P = prefix_len(), S = config_.suffix_len, J = joint_len(), HD = kHeadDim, K_A = P + S;
  for (const auto& [gathered, source] : {std::pair<const DTensor*, const DTensor*>{&k_b, &c.k_rot}, {&v_b, &c.v_all}}) {
    if (rows > K_A) kernels::zero_bytes(gathered->data, static_cast<int64_t>(gathered->nbytes()));  // the padding keys read as zeros
    kernels::copy_rows(gathered->data, rows * HD * 2, source->data, J * HD * 2, P * HD * 2, B);
    kernels::copy_rows(at(*gathered, P * HD), rows * HD * 2, at(*source, K_A * HD), J * HD * 2, S * HD * 2, B);
  }
}

void Step::joint_layer(const DTensor& prefix_in, const DTensor& suffix_in, DTensor& prefix_out, DTensor& suffix_out,
                              int64_t layer, const StepState& st, JointCache& c, bool outputs, bool save, bool save_mlp) {
  const int64_t B = prefix_in.shape[0], P = prefix_len(), S = config_.suffix_len, J = joint_len(), H = kHeads, HD = kHeadDim;
  const int64_t DV = kVlmDim, DE = kExpertDim, K_A = P + S;
  const bool last = layer == kLayers - 1;
  c.blocks.resize(blocks_);

  // input norms
  c.inv_p = alloc(DType::F32, {B * P});
  c.hn_p = alloc(DType::BF16, {B, P, DV});
  if (f32_stream_) {
    kernels::row_inv_rms_f32(f32(prefix_in), f32(c.inv_p), kEps, B * P, DV);
    kernels::rms_norm_from_inv_f32_to_bf16(f32(prefix_in), f32(c.inv_p), static_cast<const float*>(param(layer_name(kVlm, layer, "input_layernorm.weight"))),
                                           u16(c.hn_p), B * P, DV);
  } else {
    kernels::rms_norm_rows_bf16(u16(prefix_in), param_tensor(layer_name(kVlm, layer, "input_layernorm.weight")), u16(c.hn_p), f32(c.inv_p), kEps, B * P, DV);
  }
  for (int blk = 0; blk < blocks_; ++blk) {
    ExpertBlockCache& e = c.blocks[blk];
    e.x_in = gather_block(suffix_in, blk);
    e.mod_in = linear(st.dense_conditions[blk], layer_name(kExpert, layer, "input_layernorm.dense"), true, 3 * DE);
    e.inv_in = alloc(DType::F32, {B * S});
    kernels::row_inv_rms(u16(e.x_in), f32(e.inv_in), kEps, B * S, DE);
    e.hn = alloc(DType::BF16, {B, S, DE});
    e.gate_in = alloc(DType::BF16, {B, DE});
    kernels::ada_rms_norm_from_inv_bf16(u16(e.x_in), f32(e.inv_in), e.mod_in, u16(e.hn), u16(e.gate_in), B, S, DE);
  }

  // q/k/v in joint token order, RoPE
  c.q_rot = alloc(DType::BF16, {B, J, H, HD});
  c.k_rot = alloc(DType::BF16, {B, J, 1, HD});
  c.v_all = alloc(DType::BF16, {B, J, 1, HD});
  {
    const size_t mark = arena_.mark();
    DTensor q_all = alloc(DType::BF16, {B, J, H, HD}), k_all = alloc(DType::BF16, {B, J, 1, HD});
    DTensor q_p = linear(c.hn_p, layer_name(kVlm, layer, "self_attn.q_proj"), false, H * HD);
    DTensor k_p = linear(c.hn_p, layer_name(kVlm, layer, "self_attn.k_proj"), false, HD);
    DTensor v_p = linear(c.hn_p, layer_name(kVlm, layer, "self_attn.v_proj"), false, HD);
    copy_tokens(q_all, J, 0, q_p, P, 0, P, H * HD, B);
    copy_tokens(k_all, J, 0, k_p, P, 0, P, HD, B);
    copy_tokens(c.v_all, J, 0, v_p, P, 0, P, HD, B);
    for (int blk = 0; blk < blocks_; ++blk) {
      const ExpertBlockCache& e = c.blocks[blk];
      DTensor q = linear(e.hn, layer_name(kExpert, layer, "self_attn.q_proj"), false, H * HD);
      DTensor k = linear(e.hn, layer_name(kExpert, layer, "self_attn.k_proj"), false, HD);
      DTensor v = linear(e.hn, layer_name(kExpert, layer, "self_attn.v_proj"), false, HD);
      copy_tokens(q_all, J, P + blk * S, q, S, 0, S, H * HD, B);
      copy_tokens(k_all, J, P + blk * S, k, S, 0, S, HD, B);
      copy_tokens(c.v_all, J, P + blk * S, v, S, 0, S, HD, B);
    }
    kernels::rope_bf16(u16(q_all), u16(st.rope_cos), u16(st.rope_sin), u16(c.q_rot), B, J, H, HD);
    kernels::rope_bf16(u16(k_all), u16(st.rope_cos), u16(st.rope_sin), u16(c.k_rot), B, J, 1, HD);
    arena_.release(mark);
  }

  // attention: outputs land directly in att's rows (a token's heads are contiguous)
  c.att = alloc(DType::BF16, {B, J, DV});
  const int64_t K_P = key_pitch(), K_P32 = probs_pitch(K_P), probs_a_len = K_A * H * K_P, probs_b_len = blocks_ == 2 ? S * H * K_P : 0;
  // A recompute keeps the bf16 logits for the backward (which redoes the softmax from them: the same bits as from kept
  // fp32 probabilities, at half the bytes and without writing them here) if they fit next to the rest of this layer's
  // backward peak: ~8 joint-state-sized grads per sample, one MLP chunk's three 16384-wide activations and one sample's
  // attention buffers. A saving forward keeps them regardless.
  const DType logits_dtype = fp32_attention_logits_ ? DType::F32 : DType::BF16;
  const size_t logits_elem = dtype_size(logits_dtype);
  bool keep_logits = save;
  if (!outputs && !save) {
    const size_t logits_bytes = static_cast<size_t>(B * (probs_a_len + probs_b_len)) * logits_elem;
    const size_t headroom = static_cast<size_t>(B * J * DV) * 2 * 8 + static_cast<size_t>(std::min(B, kMlpChunkSamples) * P * kVlmMlp) * 2 * 3 +
                            static_cast<size_t>(B * (probs_a_len + probs_b_len)) * 2 * 4 + (size_t{256} << 20);
    keep_logits = arena_.capacity() - arena_.used() >= logits_bytes + headroom;
  }
  if (keep_logits) {  // the logits are computed straight into the kept tensors
    c.logits_a = alloc(logits_dtype, {B, K_A * H, K_P});
    if (blocks_ == 2) c.logits_b = alloc(logits_dtype, {B, S * H, K_P});
  }
  {
    // Every sample's attention is the same GEMM over the same strides, so the B samples run as one strided batch per
    // block: logits, softmax and the value product in one call each. Block A (rows and keys [0, K_A)) reads q/k/v in
    // place; block B (rows [K_A, J)) attends the prefix and its own tokens, whose keys and values are gathered into
    // [B, K_A, HD] scratch with two strided copies.
    const size_t mark = arena_.mark();
    const float att_scale = 1.0f / std::sqrt(static_cast<float>(HD));
    const int64_t q_stride = J * H * HD, kv_stride = J * HD;
    // K_E: the GEMMs' key extent (the pitch when padded, see key_extent): the logits' padding columns receive finite
    // products of block B's keys (ignored by the softmax); the probabilities' padding columns are zeroed before P V
    const int64_t K_E = key_extent();
    DTensor logits = keep_logits ? c.logits_a : alloc(logits_dtype, {B, K_A * H, K_P});
    DTensor probs = alloc(DType::BF16, {B, K_A * H, K_P});
    blas_.matmul(DType::BF16, logits_dtype, false, c.q_rot.data, K_A * H, HD, HD, q_stride, true, c.k_rot.data, K_E, HD, HD, kv_stride, logits.data, K_P,
                 probs_a_len, B);
    joint_softmax(logits, st.mask_a.as<uint8_t>(), probs, c.p32_a, att_scale, B, K_A, H, K_A, K_P, K_P32);
    if (K_E > K_A) kernels::zero_row_tail_bf16(u16(probs), B * K_A * H, K_A, K_P);
    blas_.matmul(DType::BF16, false, probs.data, K_A * H, K_E, K_P, probs_a_len, false, c.v_all.data, K_E, HD, HD, kv_stride, c.att.data, HD, q_stride, B);
    if (blocks_ == 2) {
      DTensor k_b = alloc(DType::BF16, {B, K_E, HD}), v_b = alloc(DType::BF16, {B, K_E, HD});
      gather_block_b_kv(c, k_b, v_b, K_E);
      DTensor logits_b = keep_logits ? c.logits_b : alloc(logits_dtype, {B, S * H, K_P});
      DTensor probs_b = alloc(DType::BF16, {B, S * H, K_P});
      blas_.matmul(DType::BF16, logits_dtype, false, at(c.q_rot, K_A * H * HD), S * H, HD, HD, q_stride, true, k_b.data, K_E, HD, HD, K_E * HD,
                   logits_b.data, K_P, probs_b_len, B);
      joint_softmax(logits_b, st.mask_b.as<uint8_t>(), probs_b, c.p32_b, att_scale, B, S, H, K_A, K_P, K_P32);
      if (K_E > K_A) kernels::zero_row_tail_bf16(u16(probs_b), B * S * H, K_A, K_P);
      blas_.matmul(DType::BF16, false, probs_b.data, S * H, K_E, K_P, probs_b_len, false, v_b.data, K_E, HD, HD, K_E * HD, at(c.att, K_A * DV), HD, q_stride,
                   B);
    }
    arena_.release(mark);
  }

  // The VLM's post-attention half: computed for the layer output; kept in the cache only when that half's backward
  // runs (a saving forward, or the backward's recompute). A frozen VLM below a trainable expert needs none of it: the
  // forward drops it with the layer's scratch and the recompute skips it altogether.
  const bool keep_vlm = vlm_backward_[layer] && (save || !outputs);
  const size_t vlm_mark = arena_.mark();
  if (!last && (outputs || vlm_backward_[layer])) {
    c.att_p = alloc(DType::BF16, {B, P, DV});
    copy_tokens(c.att_p, P, 0, c.att, J, 0, P, DV, B);
    c.r1_p = alloc(prefix_in.dtype, {B, P, DV});
    c.inv2_p = alloc(DType::F32, {B * P});
    c.hn2_p = alloc(DType::BF16, {B, P, DV});
    {
      const size_t mark = arena_.mark();
      DTensor o = linear(c.att_p, layer_name(kVlm, layer, "self_attn.o_proj"), false, DV);
      if (f32_stream_) {
        kernels::add_f32_bf16(f32(prefix_in), u16(o), f32(c.r1_p), c.r1_p.numel());
      } else {
        kernels::add_bf16(u16(prefix_in), u16(o), u16(c.r1_p), c.r1_p.numel());
      }
      arena_.release(mark);
    }
    if (f32_stream_) {
      kernels::row_inv_rms_f32(f32(c.r1_p), f32(c.inv2_p), kEps, B * P, DV);
      kernels::rms_norm_from_inv_f32_to_bf16(f32(c.r1_p), f32(c.inv2_p),
                                             static_cast<const float*>(param(layer_name(kVlm, layer, "post_attention_layernorm.weight"))), u16(c.hn2_p),
                                             B * P, DV);
    } else {
      kernels::rms_norm_rows_bf16(u16(c.r1_p), param_tensor(layer_name(kVlm, layer, "post_attention_layernorm.weight")), u16(c.hn2_p), f32(c.inv2_p),
                                  kEps, B * P, DV);
    }
    const ParamView& gate_w = weights_.get(layer_name(kVlm, layer, "mlp.gate_proj.weight"));
    const ParamView& up_w = weights_.get(layer_name(kVlm, layer, "mlp.up_proj.weight"));
    const bool fused = fused_gate_up(gate_w, up_w) && !f32_stream_;  // the backward's fused path needs a bf16 stream
    if (outputs && save_mlp && keep_vlm) {
      if (fused) {
        c.gu_p = alloc(DType::BF16, {B, P, 2 * kVlmMlp});
      } else {
        c.g_pre_p = alloc(DType::BF16, {B, P, kVlmMlp});
        c.up_p = alloc(DType::BF16, {B, P, kVlmMlp});
      }
    }
    for (int64_t s0 = 0; outputs && s0 < B; s0 += kMlpChunkSamples) {
      const int64_t n = std::min(kMlpChunkSamples, B - s0);
      const Blas::SampleScope chunk_samples(blas_, n);
      const size_t mark = arena_.mark();
      const DTensor x = view(c.hn2_p, s0 * P * DV, {n, P, DV});
      // Same GEMM calls (and chunks) as the backward's recompute, into kept tensors or scratch.
      DTensor prod;
      if (fused) {
        DTensor gu = save_mlp && keep_vlm ? view(c.gu_p, s0 * P * 2 * kVlmMlp, {n, P, 2 * kVlmMlp}) : alloc(DType::BF16, {n, P, 2 * kVlmMlp});
        blas_.linear_bf16(x.data, operand_ptr(gate_w.name), nullptr, gu.data, n * P, DV, 2 * kVlmMlp);
        prod = alloc(DType::BF16, {n, P, kVlmMlp});
        kernels::geglu_rows_bf16(u16(gu), u16(gu) + kVlmMlp, 2 * kVlmMlp, u16(prod), kVlmMlp, n * P, kVlmMlp);
      } else {
        DTensor g_pre = save_mlp && keep_vlm ? view(c.g_pre_p, s0 * P * kVlmMlp, {n, P, kVlmMlp}) : alloc(DType::BF16, {n, P, kVlmMlp});
        DTensor up = save_mlp && keep_vlm ? view(c.up_p, s0 * P * kVlmMlp, {n, P, kVlmMlp}) : alloc(DType::BF16, {n, P, kVlmMlp});
        blas_.linear_bf16(x.data, operand_ptr(gate_w.name), nullptr, g_pre.data, n * P, DV, kVlmMlp);
        blas_.linear_bf16(x.data, operand_ptr(up_w.name), nullptr, up.data, n * P, DV, kVlmMlp);
        prod = save_mlp && keep_vlm ? alloc(DType::BF16, g_pre.shape) : g_pre;  // without saving, the product goes in place
        kernels::geglu_bf16(u16(g_pre), u16(up), u16(prod), prod.numel());
      }
      DTensor down = linear(prod, layer_name(kVlm, layer, "mlp.down_proj"), false, DV);
      if (f32_stream_) {
        kernels::add_f32_bf16(f32(view(c.r1_p, s0 * P * DV, {n, P, DV})), u16(down), f32(view(prefix_out, s0 * P * DV, {n, P, DV})), n * P * DV);
      } else {
        kernels::add_bf16(u16(view(c.r1_p, s0 * P * DV, {n, P, DV})), u16(down), u16(view(prefix_out, s0 * P * DV, {n, P, DV})), n * P * DV);
      }
      arena_.release(mark);
    }
    if (!keep_vlm) {
      arena_.release(vlm_mark);
      c.att_p = c.r1_p = c.inv2_p = c.hn2_p = c.gu_p = c.g_pre_p = c.up_p = DTensor{};
    }
  }

  for (int blk = 0; blk < blocks_; ++blk) {
    ExpertBlockCache& e = c.blocks[blk];
    e.att_s = alloc(DType::BF16, {B, S, DV});
    copy_tokens(e.att_s, S, 0, c.att, J, P + blk * S, S, DV, B);
    e.o = linear(e.att_s, layer_name(kExpert, layer, "self_attn.o_proj"), false, DE);
    e.r1 = alloc(DType::BF16, {B, S, DE});
    kernels::gated_residual_bf16(u16(e.x_in), u16(e.o), u16(e.gate_in), u16(e.r1), B, S, DE);
    e.mod2 = linear(st.dense_conditions[blk], layer_name(kExpert, layer, "post_attention_layernorm.dense"), true, 3 * DE);
    e.inv2 = alloc(DType::F32, {B * S});
    kernels::row_inv_rms(u16(e.r1), f32(e.inv2), kEps, B * S, DE);
    e.hn2 = alloc(DType::BF16, {B, S, DE});
    e.gate_post = alloc(DType::BF16, {B, DE});
    kernels::ada_rms_norm_from_inv_bf16(u16(e.r1), f32(e.inv2), e.mod2, u16(e.hn2), u16(e.gate_post), B, S, DE);
    e.g_pre = linear(e.hn2, layer_name(kExpert, layer, "mlp.gate_proj"), false, kExpertMlp);
    e.up = linear(e.hn2, layer_name(kExpert, layer, "mlp.up_proj"), false, kExpertMlp);
    e.prod = alloc(DType::BF16, e.g_pre.shape);
    kernels::geglu_bf16(u16(e.g_pre), u16(e.up), u16(e.prod), e.prod.numel());
    e.down = linear(e.prod, layer_name(kExpert, layer, "mlp.down_proj"), false, DE);  // the gate's grad needs it
    if (!outputs) continue;
    const size_t mark = arena_.mark();
    DTensor out = alloc(DType::BF16, {B, S, DE});
    kernels::gated_residual_bf16(u16(e.r1), u16(e.down), u16(e.gate_post), u16(out), B, S, DE);
    copy_tokens(suffix_out, blocks_ * S, blk * S, out, S, 0, S, DE, B);
    arena_.release(mark);
  }
}

void Step::joint_layer_backward(const DTensor& prefix_in, const DTensor& suffix_in, const JointCache& c, int64_t layer,
                                       const StepState& st, DTensor& d_prefix, DTensor& d_suffix, std::vector<DTensor>& d_cond,
                                       const CaptureFn& capture) {
  const int64_t B = prefix_in.shape[0], P = prefix_len(), S = config_.suffix_len, J = joint_len(), H = kHeads, HD = kHeadDim;
  const int64_t DV = kVlmDim, DE = kExpertDim, K_A = P + S;
  const bool last = layer == kLayers - 1;
  const float attn_scale = 1.0f / std::sqrt(static_cast<float>(HD));
  (void)suffix_in;
  // The VLM half of this layer: walked when its parameters, or anything below the prefix, train. Otherwise the prefix
  // rows' output gradient is zero, the attention backward runs over the action tokens' query rows alone (their keys'
  // and values' gradients come from those rows only: the prefix never attends the suffix), and d_prefix is left alone.
  const bool vlm = vlm_backward_[layer];

  DTensor d_att = vlm ? zeros(DType::BF16, {B, J, DV}) : alloc(DType::BF16, {B, J, DV});
  std::vector<DTensor> d_x_in(blocks_), d_gate_in(blocks_);

  // ---- expert post-attention, per block ----
  for (int blk = 0; blk < blocks_; ++blk) {
    const ExpertBlockCache& e = c.blocks[blk];
    DTensor d_out = gather_block(d_suffix, blk);
    DTensor d_down = alloc(DType::BF16, {B, S, DE}), d_gate_post = alloc(DType::BF16, {B, DE});
    kernels::gated_residual_backward_bf16(u16(d_out), u16(e.down), u16(e.gate_post), u16(d_down), u16(d_gate_post), B, S, DE);
    DTensor d_r1 = d_out;  // residual passthrough (owned scratch)
    DTensor d_prod = alloc(DType::BF16, e.prod.shape);
    linear_backward(e.prod, layer_name(kExpert, layer, "mlp.down_proj"), false, d_down, &d_prod, false);
    DTensor d_up = alloc(DType::BF16, e.up.shape);
    kernels::geglu_backward_bf16(u16(e.g_pre), u16(e.up), u16(d_prod), u16(d_up), u16(d_prod), d_prod.numel());  // d_prod: d(g_pre)
    DTensor d_hn2 = alloc(DType::BF16, {B, S, DE});
    linear_backward(e.hn2, layer_name(kExpert, layer, "mlp.up_proj"), false, d_up, &d_hn2, false);
    linear_backward(e.hn2, layer_name(kExpert, layer, "mlp.gate_proj"), false, d_prod, &d_hn2, true);
    DTensor d_mod2 = alloc(e.mod2.dtype, {B, 3 * DE}), d_r1_norm = alloc(DType::BF16, {B, S, DE});
    kernels::ada_rms_norm_backward_bf16(u16(e.r1), f32(e.inv2), e.mod2, u16(d_hn2), u16(d_gate_post), u16(d_r1_norm), d_mod2, B, S, DE);
    kernels::add_bf16(u16(d_r1), u16(d_r1_norm), u16(d_r1), d_r1.numel());
    if (capture) capture("grad.adarms_mod." + std::to_string(layer) + ".post." + std::to_string(blk), d_mod2);
    dense_backward(st, blk, layer_name(kExpert, layer, "post_attention_layernorm.dense"), d_mod2, d_cond);
    // r1 = x_in + o * gate_in
    DTensor d_o = alloc(DType::BF16, {B, S, DE});
    d_gate_in[blk] = alloc(DType::BF16, {B, DE});
    kernels::gated_residual_backward_bf16(u16(d_r1), u16(e.o), u16(e.gate_in), u16(d_o), u16(d_gate_in[blk]), B, S, DE);
    DTensor d_att_s = alloc(DType::BF16, {B, S, DV});
    linear_backward(e.att_s, layer_name(kExpert, layer, "self_attn.o_proj"), false, d_o, &d_att_s, false);
    copy_tokens(d_att, J, P + blk * S, d_att_s, S, 0, S, DV, B);
    d_x_in[blk] = d_r1;
  }

  // ---- VLM post-attention ----
  const DType sd = d_prefix.dtype;  // the VLM's residual stream: fp32 under autocast, else bf16
  if (sd != prefix_in.dtype) throw std::runtime_error("joint_layer_backward: prefix stream dtype mismatch");
  DTensor d_prefix_in = vlm ? zeros(sd, {B, P, DV}) : DTensor{};
  if (!last && vlm) {
    // MLP: recompute and backpropagate per forward chunk. prod is freed after down_proj's dW, before d_prod exists;
    // the GeGLU grads overwrite up and g_pre.
    DTensor d_hn2 = alloc(sd, {B, P, DV});
    const std::string down_w = layer_name(kVlm, layer, "mlp.down_proj.weight");
    const ParamView& gate_w = weights_.get(layer_name(kVlm, layer, "mlp.gate_proj.weight"));
    const ParamView& up_w = weights_.get(layer_name(kVlm, layer, "mlp.up_proj.weight"));
    const bool fused = fused_gate_up(gate_w, up_w) && sd == DType::BF16;
    for (int64_t s0 = 0; s0 < B; s0 += kMlpChunkSamples) {
      const int64_t n = std::min(kMlpChunkSamples, B - s0);
      const Blas::SampleScope chunk_samples(blas_, n);
      const size_t mark = arena_.mark();
      const DTensor x = view(c.hn2_p, s0 * P * DV, {n, P, DV});
      const DTensor dy = as_dtype(view(d_prefix, s0 * P * DV, {n, P, DV}), DType::BF16);  // down_proj's output is bf16
      DTensor d_x = view(d_hn2, s0 * P * DV, {n, P, DV});
      if (fused) {
        // gate | up as one [rows, 2F] tensor: its GeGLU gradient overwrites it, then one GEMM each for dW ([2F, D],
        // the two adjacent gradients) and dX (over K = 2F).
        const bool kept = c.gu_p.data != nullptr;
        DTensor gu = kept ? view(c.gu_p, s0 * P * 2 * kVlmMlp, {n, P, 2 * kVlmMlp}) : alloc(DType::BF16, {n, P, 2 * kVlmMlp});
        if (!kept) blas_.linear_bf16(x.data, operand_ptr(gate_w.name), nullptr, gu.data, n * P, DV, 2 * kVlmMlp);
        uint16_t* gate = u16(gu);
        uint16_t* up = gate + kVlmMlp;
        {
          const size_t prod_mark = arena_.mark();
          DTensor prod = alloc(DType::BF16, {n, P, kVlmMlp});
          kernels::geglu_rows_bf16(gate, up, 2 * kVlmMlp, u16(prod), kVlmMlp, n * P, kVlmMlp);
          linear_backward(prod, layer_name(kVlm, layer, "mlp.down_proj"), false, dy, nullptr, false);
          arena_.release(prod_mark);
        }
        DTensor d_prod = alloc(DType::BF16, {n, P, kVlmMlp});
        blas_.matmul_bf16(false, dy.data, n * P, DV, false, operand_ptr(down_w), DV, kVlmMlp, d_prod.data, 1);
        kernels::geglu_backward_rows_bf16(gate, up, 2 * kVlmMlp, u16(d_prod), kVlmMlp, up, gate, 2 * kVlmMlp, n * P, kVlmMlp);
        const bool acc_gate = touch(gate_w.name), acc_up = touch(up_w.name);
        if (acc_gate != acc_up) throw std::runtime_error("fused gate/up gradients produced out of step");
        blas_.matmul_bf16(true, gu.data, n * P, 2 * kVlmMlp, false, x.data, n * P, DV, grad(gate_w.name), 1, 1.0f, acc_gate ? 1.0f : 0.0f);
        blas_.matmul_bf16(false, gu.data, n * P, 2 * kVlmMlp, false, operand_ptr(gate_w.name), 2 * kVlmMlp, DV, d_x.data, 1);
        arena_.release(mark);
        continue;
      }
      const bool kept = c.g_pre_p.data != nullptr;
      DTensor g_pre = kept ? view(c.g_pre_p, s0 * P * kVlmMlp, {n, P, kVlmMlp}) : linear(x, layer_name(kVlm, layer, "mlp.gate_proj"), false, kVlmMlp);
      DTensor up = kept ? view(c.up_p, s0 * P * kVlmMlp, {n, P, kVlmMlp}) : linear(x, layer_name(kVlm, layer, "mlp.up_proj"), false, kVlmMlp);
      {
        const size_t prod_mark = arena_.mark();
        DTensor prod = alloc(DType::BF16, g_pre.shape);
        kernels::geglu_bf16(u16(g_pre), u16(up), u16(prod), prod.numel());
        linear_backward(prod, layer_name(kVlm, layer, "mlp.down_proj"), false, dy, nullptr, false);
        arena_.release(prod_mark);
      }
      DTensor d_prod = alloc(DType::BF16, g_pre.shape);
      blas_.matmul_bf16(false, dy.data, n * P, DV, false, operand_ptr(down_w), DV, kVlmMlp, d_prod.data, 1);
      kernels::geglu_backward_bf16(u16(g_pre), u16(up), u16(d_prod), u16(up), u16(g_pre), d_prod.numel());
      if (sd == DType::F32) {
        linear_backward_f32_input(x, layer_name(kVlm, layer, "mlp.up_proj"), false, up, d_x, false);
        linear_backward_f32_input(x, layer_name(kVlm, layer, "mlp.gate_proj"), false, g_pre, d_x, true);
      } else {
        linear_backward(x, layer_name(kVlm, layer, "mlp.up_proj"), false, up, &d_x, false);
        linear_backward(x, layer_name(kVlm, layer, "mlp.gate_proj"), false, g_pre, &d_x, true);
      }
      arena_.release(mark);
    }
    DTensor d_r1 = copy_of(d_prefix);
    DTensor d_r1_norm = alloc(sd, {B, P, DV});
    const std::string post_norm_w = layer_name(kVlm, layer, "post_attention_layernorm.weight");
    if (sd == DType::F32) {
      kernels::rms_norm_backward_f32(f32(c.r1_p), f32(c.inv2_p), static_cast<const float*>(param(post_norm_w)), f32(d_hn2), f32(d_r1_norm),
                                     f32(grad_slot(post_norm_w)), B * P, DV, touch(post_norm_w));
      kernels::add_f32(f32(d_r1), f32(d_r1_norm), f32(d_r1), d_r1.numel());
    } else {
      kernels::rms_norm_backward_bf16(u16(c.r1_p), f32(c.inv2_p), param_tensor(post_norm_w), u16(d_hn2), u16(d_r1_norm), grad_slot(post_norm_w), B * P,
                                      DV, touch(post_norm_w));
      kernels::add_bf16(u16(d_r1), u16(d_r1_norm), u16(d_r1), d_r1.numel());
    }
    DTensor d_att_p = alloc(DType::BF16, {B, P, DV});
    linear_backward(c.att_p, layer_name(kVlm, layer, "self_attn.o_proj"), false, as_dtype(d_r1, DType::BF16), &d_att_p, false);
    copy_tokens(d_att, J, 0, d_att_p, P, 0, P, DV, B);
    kernels::copy_rows(d_prefix_in.data, 0, d_r1.data, 0, static_cast<int64_t>(d_r1.nbytes()), 1);
  }

  // ---- attention, all samples as one strided batch per block, the probabilities recomputed with the forward's calls ----
  // Block A writes its q/k/v grads straight into the rows [0, K_A); block B writes its q grads into rows [K_A, J) and its
  // gathered key/value grads are added back to the prefix rows and written to its own rows.
  DTensor d_q_rot = alloc(DType::BF16, {B, J, H, HD});  // every row is written by exactly one block
  DTensor d_k_rot = alloc(DType::BF16, {B, J, 1, HD});
  DTensor d_v_all = alloc(DType::BF16, {B, J, 1, HD});
  {
    const size_t mark = arena_.mark();
    const int64_t K_P = key_pitch(), K_P32 = probs_pitch(K_P), probs_a_len = K_A * H * K_P, probs_b_len = S * H * K_P;
    const int64_t q_stride = J * H * HD, kv_stride = J * HD;
    const int64_t K_E = key_extent();  // padded key extent of Q K^T, dO V^T, P V and dS K (see the forward)
    const uint8_t* mask_a = st.mask_a.as<uint8_t>();
    const bool cached = c.p32_a.data != nullptr;
    // block A
    const DType logits_dtype = fp32_attention_logits_ ? DType::F32 : DType::BF16;
    if (!vlm) {
      // The action tokens' S query rows of block A alone: their logits and probabilities recomputed from q and k (the
      // kept probabilities cover every row and are not read), dV and dK of their own keys from these rows.
      const uint8_t* mask_s = st.mask_s.as<uint8_t>();
      const void* q_s = at(c.q_rot, P * H * HD);
      const void* d_out_s = at(d_att, P * DV);
      const int64_t probs_s_len = S * H * K_P;
      DTensor logits_s = alloc(logits_dtype, {B, S * H, K_P}), probs_s = alloc(DType::BF16, {B, S * H, K_P}), d_probs_s = alloc(DType::BF16, {B, S * H, K_P});
      blas_.matmul(DType::BF16, logits_dtype, false, q_s, S * H, HD, HD, q_stride, true, c.k_rot.data, K_E, HD, HD, kv_stride, logits_s.data, K_P,
                   probs_s_len, B);
      joint_softmax(logits_s, mask_s, probs_s, DTensor{}, attn_scale, B, S, H, K_A, K_P, K_P32);
      blas_.matmul(DType::BF16, false, d_out_s, S * H, HD, HD, q_stride, true, c.v_all.data, K_E, HD, HD, kv_stride, d_probs_s.data, K_P, probs_s_len, B);
      blas_.matmul(DType::BF16, true, at(probs_s, P), S * H, S, K_P, probs_s_len, false, d_out_s, S * H, HD, HD, q_stride, at(d_v_all, P * HD), HD,
                   kv_stride, B);
      joint_softmax_backward(logits_s, mask_s, d_probs_s, attn_scale, B, S, H, K_A, K_P);
      if (K_E > K_A) kernels::zero_row_tail_bf16(u16(d_probs_s), B * S * H, K_A, K_P);
      blas_.matmul(DType::BF16, false, d_probs_s.data, S * H, K_E, K_P, probs_s_len, false, c.k_rot.data, K_E, HD, HD, kv_stride, at(d_q_rot, P * H * HD), HD,
                   q_stride, B);
      blas_.matmul(DType::BF16, true, at(d_probs_s, P), S * H, S, K_P, probs_s_len, false, q_s, S * H, HD, HD, q_stride, at(d_k_rot, P * HD), HD, kv_stride,
                   B);
    }
    DTensor probs, d_probs, logits;
    if (vlm) {
      probs = alloc(DType::BF16, {B, K_A * H, K_P});
      d_probs = alloc(DType::BF16, {B, K_A * H, K_P});
    }
    if (!vlm) {
    } else if (cached) {  // bf16 probabilities are exactly the rounded fp32 ones
      kernels::cast_f32_to_bf16_rows(f32(c.p32_a), K_P32, u16(probs), K_P, B * K_A * H, K_P);
    } else {
      logits = c.logits_a;
      if (!logits.data) {
        logits = alloc(logits_dtype, {B, K_A * H, K_P});
        blas_.matmul(DType::BF16, logits_dtype, false, c.q_rot.data, K_A * H, HD, HD, q_stride, true, c.k_rot.data, K_E, HD, HD, kv_stride, logits.data,
                     K_P, probs_a_len, B);
      }
      joint_softmax(logits, mask_a, probs, DTensor{}, attn_scale, B, K_A, H, K_A, K_P, K_P32);
    }
    if (vlm) {
      blas_.matmul(DType::BF16, false, d_att.data, K_A * H, HD, HD, q_stride, true, c.v_all.data, K_E, HD, HD, kv_stride, d_probs.data, K_P, probs_a_len, B);
      blas_.matmul(DType::BF16, true, probs.data, K_A * H, K_A, K_P, probs_a_len, false, d_att.data, K_A * H, HD, HD, q_stride, d_v_all.data, HD, kv_stride, B);
      if (cached) {
        kernels::masked_softmax_backward_from_probs_bf16(f32(c.p32_a), mask_a, u16(d_probs), u16(d_probs), attn_scale, B, K_A, H, K_A, K_P, K_P32);
      } else {
        joint_softmax_backward(logits, mask_a, d_probs, attn_scale, B, K_A, H, K_A, K_P);
      }
      if (K_E > K_A) kernels::zero_row_tail_bf16(u16(d_probs), B * K_A * H, K_A, K_P);
      blas_.matmul(DType::BF16, false, d_probs.data, K_A * H, K_E, K_P, probs_a_len, false, c.k_rot.data, K_E, HD, HD, kv_stride, d_q_rot.data, HD, q_stride, B);
      blas_.matmul(DType::BF16, true, d_probs.data, K_A * H, K_A, K_P, probs_a_len, false, c.q_rot.data, K_A * H, HD, HD, q_stride, d_k_rot.data, HD, kv_stride,
                   B);
    }
    if (blocks_ == 2) {
      const uint8_t* mask_b = st.mask_b.as<uint8_t>();
      DTensor k_b = alloc(DType::BF16, {B, K_E, HD}), v_b = alloc(DType::BF16, {B, K_E, HD});
      gather_block_b_kv(c, k_b, v_b, K_E);
      DTensor probs_b = alloc(DType::BF16, {B, S * H, K_P}), d_probs_b = alloc(DType::BF16, {B, S * H, K_P}), logits_b;
      const void* q_b = at(c.q_rot, K_A * H * HD);
      const void* d_out_b = at(d_att, K_A * H * HD);
      if (cached) {
        kernels::cast_f32_to_bf16_rows(f32(c.p32_b), K_P32, u16(probs_b), K_P, B * S * H, K_P);
      } else {
        logits_b = c.logits_b;
        if (!logits_b.data) {
          logits_b = alloc(logits_dtype, {B, S * H, K_P});
          blas_.matmul(DType::BF16, logits_dtype, false, q_b, S * H, HD, HD, q_stride, true, k_b.data, K_E, HD, HD, K_E * HD, logits_b.data, K_P,
                       probs_b_len, B);
        }
        joint_softmax(logits_b, mask_b, probs_b, DTensor{}, attn_scale, B, S, H, K_A, K_P, K_P32);
      }
      DTensor d_k_b = alloc(DType::BF16, {B, K_A, HD}), d_v_b = alloc(DType::BF16, {B, K_A, HD});
      blas_.matmul(DType::BF16, false, d_out_b, S * H, HD, HD, q_stride, true, v_b.data, K_E, HD, HD, K_E * HD, d_probs_b.data, K_P, probs_b_len, B);
      blas_.matmul(DType::BF16, true, probs_b.data, S * H, K_A, K_P, probs_b_len, false, d_out_b, S * H, HD, HD, q_stride, d_v_b.data, HD, K_A * HD, B);
      if (cached) {
        kernels::masked_softmax_backward_from_probs_bf16(f32(c.p32_b), mask_b, u16(d_probs_b), u16(d_probs_b), attn_scale, B, S, H, K_A, K_P, K_P32);
      } else {
        joint_softmax_backward(logits_b, mask_b, d_probs_b, attn_scale, B, S, H, K_A, K_P);
      }
      if (K_E > K_A) kernels::zero_row_tail_bf16(u16(d_probs_b), B * S * H, K_A, K_P);
      blas_.matmul(DType::BF16, false, d_probs_b.data, S * H, K_E, K_P, probs_b_len, false, k_b.data, K_E, HD, HD, K_E * HD, at(d_q_rot, K_A * H * HD), HD,
                   q_stride, B);
      blas_.matmul(DType::BF16, true, d_probs_b.data, S * H, K_A, K_P, probs_b_len, false, q_b, S * H, HD, HD, q_stride, d_k_b.data, HD, K_A * HD, B);
      // the gathered grads return: added to the prefix rows (when the prefix's gradient is walked), written to the
      // block's own rows
      for (const auto& [grad_all, grad_b] : {std::pair<const DTensor*, const DTensor*>{&d_k_rot, &d_k_b}, {&d_v_all, &d_v_b}}) {
        if (vlm) kernels::add_bf16_rows(u16(*grad_all), u16(*grad_b), u16(*grad_all), B, P * HD, kv_stride, K_A * HD, kv_stride);
        kernels::copy_rows(at(*grad_all, K_A * HD), kv_stride * 2, at(*grad_b, P * HD), K_A * HD * 2, S * HD * 2, B);
      }
    }
    arena_.release(mark);
  }
  DTensor d_q_all = alloc(DType::BF16, {B, J, H, HD}), d_k_all = alloc(DType::BF16, {B, J, 1, HD});
  if (vlm) {
    kernels::rope_backward_bf16(u16(d_q_rot), u16(st.rope_cos), u16(st.rope_sin), u16(d_q_all), B, J, H, HD);
    kernels::rope_backward_bf16(u16(d_k_rot), u16(st.rope_cos), u16(st.rope_sin), u16(d_k_all), B, J, 1, HD);
  } else {  // the action tokens' rows alone were written above and are read below
    kernels::rope_backward_tokens_bf16(u16(d_q_rot), u16(st.rope_cos), u16(st.rope_sin), u16(d_q_all), B, J, H, HD, P, J - P);
    kernels::rope_backward_tokens_bf16(u16(d_k_rot), u16(st.rope_cos), u16(st.rope_sin), u16(d_k_all), B, J, 1, HD, P, J - P);
  }

  // ---- VLM input branch ----
  if (vlm) {
    DTensor d_q = alloc(DType::BF16, {B, P, H * HD}), d_k = alloc(DType::BF16, {B, P, HD}), d_v = alloc(DType::BF16, {B, P, HD});
    copy_tokens(d_q, P, 0, d_q_all, J, 0, P, H * HD, B);
    copy_tokens(d_k, P, 0, d_k_all, J, 0, P, HD, B);
    copy_tokens(d_v, P, 0, d_v_all, J, 0, P, HD, B);
    DTensor d_hn = alloc(sd, {B, P, DV}), d_norm = alloc(sd, {B, P, DV});
    const std::string in_norm_w = layer_name(kVlm, layer, "input_layernorm.weight");
    if (sd == DType::F32) {  // the three projections' input gradients return to fp32 and are summed there
      linear_backward_f32_input(c.hn_p, layer_name(kVlm, layer, "self_attn.q_proj"), false, d_q, d_hn, false);
      linear_backward_f32_input(c.hn_p, layer_name(kVlm, layer, "self_attn.k_proj"), false, d_k, d_hn, true);
      linear_backward_f32_input(c.hn_p, layer_name(kVlm, layer, "self_attn.v_proj"), false, d_v, d_hn, true);
      kernels::rms_norm_backward_f32(f32(prefix_in), f32(c.inv_p), static_cast<const float*>(param(in_norm_w)), f32(d_hn), f32(d_norm),
                                     f32(grad_slot(in_norm_w)), B * P, DV, touch(in_norm_w));
      kernels::add_f32(f32(d_prefix_in), f32(d_norm), f32(d_prefix), d_prefix.numel());
    } else {
      linear_backward(c.hn_p, layer_name(kVlm, layer, "self_attn.q_proj"), false, d_q, &d_hn, false);
      linear_backward(c.hn_p, layer_name(kVlm, layer, "self_attn.k_proj"), false, d_k, &d_hn, true);
      linear_backward(c.hn_p, layer_name(kVlm, layer, "self_attn.v_proj"), false, d_v, &d_hn, true);
      kernels::rms_norm_backward_bf16(u16(prefix_in), f32(c.inv_p), param_tensor(in_norm_w), u16(d_hn), u16(d_norm), grad_slot(in_norm_w), B * P, DV,
                                      touch(in_norm_w));
      kernels::add_bf16(u16(d_prefix_in), u16(d_norm), u16(d_prefix), d_prefix.numel());
    }
  }

  // ---- expert input branch, per block ----
  for (int blk = 0; blk < blocks_; ++blk) {
    const ExpertBlockCache& e = c.blocks[blk];
    DTensor d_q = alloc(DType::BF16, {B, S, H * HD}), d_k = alloc(DType::BF16, {B, S, HD}), d_v = alloc(DType::BF16, {B, S, HD});
    copy_tokens(d_q, S, 0, d_q_all, J, P + blk * S, S, H * HD, B);
    copy_tokens(d_k, S, 0, d_k_all, J, P + blk * S, S, HD, B);
    copy_tokens(d_v, S, 0, d_v_all, J, P + blk * S, S, HD, B);
    DTensor d_hn = alloc(DType::BF16, {B, S, DE});
    linear_backward(e.hn, layer_name(kExpert, layer, "self_attn.q_proj"), false, d_q, &d_hn, false);
    linear_backward(e.hn, layer_name(kExpert, layer, "self_attn.k_proj"), false, d_k, &d_hn, true);
    linear_backward(e.hn, layer_name(kExpert, layer, "self_attn.v_proj"), false, d_v, &d_hn, true);
    DTensor d_mod = alloc(e.mod_in.dtype, {B, 3 * DE}), d_norm = alloc(DType::BF16, {B, S, DE});
    kernels::ada_rms_norm_backward_bf16(u16(e.x_in), f32(e.inv_in), e.mod_in, u16(d_hn), u16(d_gate_in[blk]), u16(d_norm), d_mod, B, S, DE);
    if (capture) capture("grad.adarms_mod." + std::to_string(layer) + ".input." + std::to_string(blk), d_mod);
    dense_backward(st, blk, layer_name(kExpert, layer, "input_layernorm.dense"), d_mod, d_cond);
    kernels::add_bf16(u16(d_x_in[blk]), u16(d_norm), u16(d_x_in[blk]), d_x_in[blk].numel());
    copy_tokens(d_suffix, blocks_ * S, blk * S, d_x_in[blk], S, 0, S, DE, B);
  }
}

// ---- host part of a step ---------------------------------------------------------------------------------
void Step::prepare(const StepInputs& in, StepState& st, bool tables) {
  const int64_t B = in.batch;
  text_len_ = config_.text_tokens;
  if (dynamic_text_) {  // columns past every sample's last valid token are padding in all samples
    text_len_ = 1;
    for (int64_t b = 0; b < B; ++b) {
      for (int64_t t = config_.text_tokens - 1; t >= text_len_; --t) {
        if (in.lang_masks[b * config_.text_tokens + t]) {
          text_len_ = t + 1;
          break;
        }
      }
    }
    text_len_ = std::min<int64_t>(config_.text_tokens, (text_len_ + text_bucket_ - 1) / text_bucket_ * text_bucket_);
  }
  const int64_t P = prefix_len(), S = config_.suffix_len, J = joint_len(), HD = kHeadDim, DE = kExpertDim, K_A = P + S;
  const int64_t BT = B * text_len_;
  st = StepState{};
  st.batch = B;
  st.text_len = text_len_;
  st.prepared = true;
  for (auto* v : {&st.x, &st.time_embedding, &st.conditions, &st.dense_conditions, &st.final_modulation, &st.final_normed, &st.pi}) {
    v->assign(blocks_, DTensor{});
  }
  st.text_ids = alloc(DType::I64, {BT});
  const DType time_dtype = compute_dtype("model.time_mlp_in");  // the time MLP runs in its compute dtype (its weights', or bf16 under autocast)
  for (int blk = 0; blk < blocks_; ++blk) st.time_embedding[blk] = alloc(time_dtype, {B, DE});
  if (!in.time.empty()) {
    if (static_cast<int64_t>(in.time.size()) != B) throw std::runtime_error("StepInputs::time must hold one value per sample");
    st.time_dev = alloc(DType::F32, {B});
  }
  st.mask_a = alloc(DType::U8, {B, K_A, key_pitch()});
  if (blocks_ == 2) st.mask_b = alloc(DType::U8, {B, S, key_pitch()});
  if (restricted_attention_) st.mask_s = alloc(DType::U8, {B, S, key_pitch()});
  st.rope_cos = alloc(DType::BF16, {B, J, HD});
  st.rope_sin = alloc(DType::BF16, {B, J, HD});
  st.embed_unique_ids = alloc(DType::I64, {BT});
  st.embed_group_offsets = alloc(DType::I64, {BT + 1});
  st.embed_group_order = alloc(DType::I64, {BT});
  st.embed_unique_count = alloc(DType::I64, {1});
  for (int cam = 0; cam < config_.cameras; ++cam) {  // [B, 3, 224, 224] with one frame, or [B, frames, 3, 224, 224]
    const auto& s = in.images[cam].shape;
    const bool one = s.size() == 4 && frames() == 1 && s[0] == B && s[1] == 3 && s[2] == kImage && s[3] == kImage;
    const bool many = s.size() == 5 && s[0] == B && s[1] == frames() && s[2] == 3 && s[3] == kImage && s[4] == kImage;
    if (!one && !many)
      throw std::runtime_error("images[" + std::to_string(cam) + "] must be [B, 3, 224, 224] with one frame or [B, " + std::to_string(frames()) +
                               ", 3, 224, 224]");
    if (in.images[cam].dtype != DType::BF16 && in.images[cam].dtype != DType::F32) throw std::runtime_error("images must be bf16 or fp32");
  }
  const int64_t L = soft_len(), BL = B * L;
  if (L > 0) {
    if (static_cast<int64_t>(in.dataset_id.size()) != B) throw std::runtime_error("the soft prompt needs StepInputs::dataset_id, one per sample");
    st.soft_ids = alloc(DType::I64, {BL});
    st.soft_unique_ids = alloc(DType::I64, {BL});
    st.soft_group_offsets = alloc(DType::I64, {BL + 1});
    st.soft_group_order = alloc(DType::I64, {BL});
    st.soft_unique_count = alloc(DType::I64, {1});
  }

  // Token ids of the kept columns (the read synchronizes), and for the text-embedding backward the unique ids with their
  // positions in order. Cut columns are padding with zero gradient, so leaving them out of the groups is exact.
  std::vector<int64_t> kept(BT);
  {
    std::vector<int64_t> tokens(B * config_.text_tokens);
    copy_device_to_host(tokens.data(), in.lang_tokens.data, tokens.size() * sizeof(int64_t));
    for (int64_t b = 0; b < B; ++b) std::copy_n(tokens.data() + b * config_.text_tokens, text_len_, kept.data() + b * text_len_);
    std::map<int64_t, std::vector<int64_t>> groups;
    for (int64_t i = 0; i < BT; ++i) groups[kept[i]].push_back(i);
    st.embed_offsets.push_back(0);
    for (auto& [id, members] : groups) {
      st.embed_unique.push_back(id);
      st.embed_order.insert(st.embed_order.end(), members.begin(), members.end());
      st.embed_offsets.push_back(static_cast<int64_t>(st.embed_order.size()));
    }
  }
  const auto upload = [&](int slot, const DTensor& device, const void* host, size_t nbytes) {
    void* staged = staging(slot, device.nbytes());
    std::memcpy(staged, host, nbytes);
    copy_host_to_device_async(device.data, staged, nbytes);
  };
  const int64_t unique_count = static_cast<int64_t>(st.embed_unique.size());
  if (L > 0) {  // the prompt rows of every sample, and their groups (a dataset id shared by several samples sums in order)
    const ParamView& soft = weights_.get(kSoftPrompt);
    if (soft.shape.size() != 3 || soft.shape[1] != L) throw std::runtime_error("soft prompt parameter shape does not match Config::soft_prompt_tokens");
    std::vector<int64_t> ids(BL);
    for (int64_t b = 0; b < B; ++b) {
      if (in.dataset_id[b] < 0 || in.dataset_id[b] >= soft.shape[0]) throw std::runtime_error("dataset_id outside the soft prompt table");
      for (int64_t t = 0; t < L; ++t) ids[b * L + t] = in.dataset_id[b] * L + t;
    }
    std::map<int64_t, std::vector<int64_t>> groups;
    for (int64_t i = 0; i < BL; ++i) groups[ids[i]].push_back(i);
    st.soft_offsets.assign(1, 0);
    for (auto& [id, members] : groups) {
      st.soft_unique.push_back(id);
      st.soft_order.insert(st.soft_order.end(), members.begin(), members.end());
      st.soft_offsets.push_back(static_cast<int64_t>(st.soft_order.size()));
    }
    const int64_t soft_count = static_cast<int64_t>(st.soft_unique.size());
    upload(kStageSoftIds, st.soft_ids, ids.data(), ids.size() * sizeof(int64_t));
    upload(kStageSoftUnique, st.soft_unique_ids, st.soft_unique.data(), st.soft_unique.size() * sizeof(int64_t));
    upload(kStageSoftOffsets, st.soft_group_offsets, st.soft_offsets.data(), st.soft_offsets.size() * sizeof(int64_t));
    upload(kStageSoftOrder, st.soft_group_order, st.soft_order.data(), st.soft_order.size() * sizeof(int64_t));
    upload(kStageSoftCount, st.soft_unique_count, &soft_count, sizeof soft_count);
  }
  upload(kStageTokens, st.text_ids, kept.data(), kept.size() * sizeof(int64_t));
  upload(kStageUnique, st.embed_unique_ids, st.embed_unique.data(), st.embed_unique.size() * sizeof(int64_t));
  upload(kStageOffsets, st.embed_group_offsets, st.embed_offsets.data(), st.embed_offsets.size() * sizeof(int64_t));
  upload(kStageOrder, st.embed_group_order, st.embed_order.data(), st.embed_order.size() * sizeof(int64_t));
  upload(kStageCount, st.embed_unique_count, &unique_count, sizeof unique_count);
  if (st.time_dev.data) upload(kStageTime, st.time_dev, in.time.data(), in.time.size() * sizeof(float));
  for (int blk = 0; blk < blocks_; ++blk) {
    const std::vector<float> times = objective_.block_times(blk, in);
    if (static_cast<int64_t>(times.size()) != B) throw std::runtime_error("objective block_times must return one value per sample");
    if (time_dtype == DType::F32) {
      const auto host = sinusoid_f32(times);
      upload(kStageTimeEmbed0 + blk, st.time_embedding[blk], host.data(), host.size() * sizeof(float));
    } else {
      const auto host = sinusoid_bf16(times);
      upload(kStageTimeEmbed0 + blk, st.time_embedding[blk], host.data(), host.size() * sizeof(uint16_t));
    }
  }
  if (tables) upload_tables(in, st);
}

namespace {
// Rotary tables (bf16 [B, rows, HD], cos and sin) of `rows` tokens per sample starting at token `row0` of the [B, J]
// position ids: the frequencies rounded to bf16 as the host holds them, the angle in fp32, its cos and sin rounded.
void fill_rope_tables(const std::vector<int64_t>& positions, int64_t B, int64_t J, int64_t row0, int64_t rows, uint16_t* cos_host, uint16_t* sin_host) {
  const int64_t HD = kHeadDim;
  for (int64_t j = 0; j < HD / 2; ++j) {
    const float inv_freq = 1.0f / static_cast<float>(std::pow(10000.0, static_cast<double>(2 * j) / static_cast<double>(HD)));
    const float inv_freq_bf16 = bf16_to_f32(f32_to_bf16(inv_freq));
    for (int64_t b = 0; b < B; ++b)
      for (int64_t t = 0; t < rows; ++t) {
        const float freq = inv_freq_bf16 * static_cast<float>(positions[b * J + row0 + t]);
        const uint16_t cv = f32_to_bf16(static_cast<float>(std::cos(freq)));
        const uint16_t sv = f32_to_bf16(static_cast<float>(std::sin(freq)));
        cos_host[(b * rows + t) * HD + j] = cos_host[(b * rows + t) * HD + j + HD / 2] = cv;
        sin_host[(b * rows + t) * HD + j] = sin_host[(b * rows + t) * HD + j + HD / 2] = sv;
      }
  }
}
}  // namespace

// Attention masks and RoPE tables into prepare()'s tensors, built on the host and queued as uploads.
void Step::upload_tables(const StepInputs& in, StepState& st) {
  const int64_t B = st.batch, P = prefix_len(), S = config_.suffix_len, J = joint_len(), K_A = P + S;
  const auto allowed = build_attention_allowed(in.lang_masks, B, config_, text_len_, blocks_, soft_len(), in.image_masks);
  const auto positions = build_position_ids(in.lang_masks, B, config_, text_len_, blocks_, soft_len(), in.image_masks);
  auto* const allowed_a = static_cast<uint8_t*>(staging(kStageMaskA, st.mask_a.nbytes()));
  auto* const allowed_b = blocks_ == 2 ? static_cast<uint8_t*>(staging(kStageMaskB, st.mask_b.nbytes())) : nullptr;
  auto* const allowed_s = st.mask_s.data ? static_cast<uint8_t*>(staging(kStageMaskS, st.mask_s.nbytes())) : nullptr;
  const int64_t K_P = key_pitch();
  for (int64_t b = 0; b < B; ++b) {
    const uint8_t* rows = allowed.data() + b * J * J;
    for (int64_t q = 0; q < K_A; ++q)
      for (int64_t k = 0; k < K_A; ++k) allowed_a[(b * K_A + q) * K_P + k] = rows[q * J + k];
    for (int64_t q = 0; allowed_s && q < S; ++q)  // block A's action-token rows
      for (int64_t k = 0; k < K_A; ++k) allowed_s[(b * S + q) * K_P + k] = rows[(P + q) * J + k];
    for (int64_t q = 0; blocks_ == 2 && q < S; ++q) {
      const int64_t row = K_A + q;
      for (int64_t k = 0; k < P; ++k) allowed_b[(b * S + q) * K_P + k] = rows[row * J + k];
      for (int64_t k = 0; k < S; ++k) allowed_b[(b * S + q) * K_P + P + k] = rows[row * J + K_A + k];
    }
  }
  copy_host_to_device_async(st.mask_a.data, allowed_a, st.mask_a.nbytes());
  if (blocks_ == 2) copy_host_to_device_async(st.mask_b.data, allowed_b, st.mask_b.nbytes());
  if (allowed_s) copy_host_to_device_async(st.mask_s.data, allowed_s, st.mask_s.nbytes());
  auto* const cos_host = static_cast<uint16_t*>(staging(kStageCos, st.rope_cos.nbytes()));
  auto* const sin_host = static_cast<uint16_t*>(staging(kStageSin, st.rope_sin.nbytes()));
  fill_rope_tables(positions, B, J, 0, J, cos_host, sin_host);
  copy_host_to_device_async(st.rope_cos.data, cos_host, st.rope_cos.nbytes());
  copy_host_to_device_async(st.rope_sin.data, sin_host, st.rope_sin.nbytes());
  st.tables_uploaded = true;
}

double Step::loss_mean(const StepState& st) const {
  std::vector<float> host(st.loss_elements.numel());
  copy_device_to_host(host.data(), st.loss_elements.data, host.size() * sizeof(float));
  if (!st.loss_mask.data) {
    double sum = 0.0;
    for (float v : host) sum += v;
    return sum / static_cast<double>(host.size());
  }
  // weighted: sum(l * w) / max(bf16(sum(w)), 1), the host's masked mean over a bf16 mask
  std::vector<float> w(host.size());
  if (st.loss_mask.dtype == DType::F32) {
    copy_device_to_host(w.data(), st.loss_mask.data, w.size() * sizeof(float));
  } else {
    std::vector<uint16_t> w16(host.size());
    copy_device_to_host(w16.data(), st.loss_mask.data, w16.size() * sizeof(uint16_t));
    for (size_t i = 0; i < w.size(); ++i) w[i] = bf16_to_f32(w16[i]);
  }
  float count = 0.0f;
  copy_device_to_host(&count, st.loss_count.data, sizeof(float));
  double sum = 0.0;
  for (size_t i = 0; i < host.size(); ++i) sum += static_cast<double>(host[i]) * w[i];
  return sum / static_cast<double>(count);
}

// ---- prefix embeddings -----------------------------------------------------------------------------------
DTensor Step::embed_prefix(const StepInputs& in, StepState& st, const ActivationPlan* plan, SavedActivations* saved, bool for_backward,
                           const CaptureFn& capture, const ForwardHooks& hooks) {
  const int64_t B = in.batch, P = prefix_len(), DV = kVlmDim, T = kVisionTokens, VD = kVisionDim;
  // prefix: the SigLIP tower over the three cameras as one batch (camera-major rows), then text
  const int64_t BV = config_.cameras * B;
  const int64_t F = frames(), BF = B * F;  // image history: every camera's frames, (camera, sample, frame) rows
  const DType sd = f32_stream_ ? DType::F32 : DType::BF16;  // the VLM's residual streams
  DTensor prefix = alloc(sd, {B, P, DV});
  DTensor h = alloc(sd, {BV * F, T, VD});
  {
    NvtxRange embed_range("fwd.siglip.embed");
    // The patch embedding runs in its weights' dtype (pixel_values.to(weight.dtype)), adds the position embedding in
    // that dtype and hands the encoder bf16; one camera at a time into its rows of h.
    const size_t mark = arena_.mark();
    const DTensor patch_w = param_tensor(kVision + "embeddings.patch_embedding.weight");
    const DTensor pos = param_tensor(kVision + "embeddings.position_embedding.weight");
    if (pos.dtype != patch_w.dtype) throw std::runtime_error("patch and position embeddings must share a dtype");
    if (f32_stream_ && pos.dtype != DType::F32) throw std::runtime_error("fp32 streams need an fp32 position embedding");
    for (int cam = 0; cam < config_.cameras; ++cam) {
      const size_t cam_mark = arena_.mark();
      DTensor h_cam = view(h, cam * BF * T * VD, {BF, T, VD});
      if (f32_stream_) {
        // autocast: the convolution in bf16 from bf16 casts of the pixels and the weights, its bf16 output plus the fp32
        // position embedding is the tower's fp32 input
        DTensor patches = alloc(DType::BF16, {BF, T, 3 * kPatch * kPatch});
        kernels::im2col_patches(in.images[cam], patches, BF, 3, kImage, kPatch);
        DTensor embedded = alloc(DType::BF16, {BF, T, VD});
        linear_into(patches, kVision + "embeddings.patch_embedding", true, embedded, 3 * kPatch * kPatch);
        kernels::add_broadcast_rows_bf16_f32(u16(embedded), f32(pos), f32(h_cam), BF, T, VD);
        arena_.release(cam_mark);
        if (hooks.after_patch_embedding) hooks.after_patch_embedding(cam, h_cam);
        continue;
      }
      DTensor patches = alloc(patch_w.dtype, {BF, T, 3 * kPatch * kPatch});
      kernels::im2col_patches(in.images[cam], patches, BF, 3, kImage, kPatch);
      DTensor embedded = patch_w.dtype == DType::BF16 ? h_cam : alloc(DType::F32, {BF, T, VD});
      linear_into(patches, kVision + "embeddings.patch_embedding", true, embedded, 3 * kPatch * kPatch);
      if (patch_w.dtype == DType::BF16) {
        kernels::add_broadcast_rows_bf16(u16(h_cam), u16(pos), u16(h_cam), BF, T, VD);
      } else {
        kernels::add_broadcast_rows_f32(f32(embedded), f32(pos), f32(embedded), BF, T, VD);
        kernels::cast_f32_to_bf16(f32(embedded), u16(h_cam), h_cam.numel());
      }
      arena_.release(cam_mark);
      if (hooks.after_patch_embedding) hooks.after_patch_embedding(cam, h_cam);
    }
    arena_.release(mark);
  }
  {
    NvtxRange tower_range("fwd.siglip");
    if (F > 1) {  // image history: the temporal embedding table and the causal mask over frames, once per step
      st.frame_posemb = alloc(DType::BF16, {F, VD});
      kernels::temporal_posemb_bf16(u16(st.frame_posemb), F, VD);
      st.causal_frames = alloc(DType::U8, {BV * T * kVisionHeads, F, F});
      kernels::causal_mask(st.causal_frames.as<uint8_t>(), BV * T * kVisionHeads, F);
    }
    st_causal_frames_ = st.causal_frames;
    for (int64_t layer = 0; layer < kVisionLayers; ++layer) {
      const int64_t Fl = vision_frames_at(layer), BVl = BV * Fl;
      // the host adds the temporal embedding to the residual stream at the top of every layer that sees several frames;
      // the layer input kept for the backward is the sum (the embedding is a constant: its gradient passes through)
      if (Fl > 1) kernels::add_frame_table_bf16(u16(h), u16(st.frame_posemb), BV, Fl, T, VD);
      // the layer input is kept for the backward where the tower's backward walks; elsewhere it is layer scratch
      const bool keep_input = for_backward && tower_backward_ && layer >= tower_backward_from_;
      if (keep_input) st.siglip_inputs.push_back(copy_of(h));
      const size_t mark = arena_.mark();
      if (!keep_input) st.siglip_inputs.push_back(copy_of(h));
      SiglipCache cache;
      const bool keep = plan && plan->siglip[layer];
      // lean: the kept cache leaves out what the backward rebuilds; a layer no backward walks keeps nothing either way
      siglip_layer(st.siglip_inputs.back(), h, BVl, layer, cache, true, keep || !keep_input);
      if (keep) {
        saved->siglip[layer] = cache;
      } else {
        arena_.release(mark);
        if (!keep_input) st.siglip_inputs.back() = DTensor{};
      }
      if (capture) {
        for (int cam = 0; cam < config_.cameras; ++cam)
          capture("siglip.cam" + std::to_string(cam) + ".layer" + std::to_string(layer) + ".out", view(h, cam * B * Fl * T * VD, {B * Fl, T, VD}));
      }
      if (Fl > 1 && layer + 1 == vision_drop_layer()) {  // MEM: from here on the current frame only (the past is sliced off)
        DTensor current = alloc(sd, {BV, T, VD});
        const int64_t row = T * VD * dtype_size(sd);
        kernels::copy_rows(current.data, row, static_cast<const char*>(h.data) + (Fl - 1) * row, Fl * row, row, BV);
        h = current;
      }
    }
    st.siglip_outputs = h;
    const size_t mark = arena_.mark();
    DTensor post = alloc(DType::BF16, {BV, T, VD});
    if (f32_stream_) {
      kernels::layer_norm_f32_to_bf16(f32(h), static_cast<const float*>(param(kVision + "post_layernorm.weight")),
                                      static_cast<const float*>(param(kVision + "post_layernorm.bias")), u16(post), kEps, BV * T, VD);
    } else {
      kernels::layer_norm_bf16(u16(h), static_cast<uint16_t*>(param(kVision + "post_layernorm.weight")),
                               static_cast<uint16_t*>(param(kVision + "post_layernorm.bias")), u16(post), kEps, BV * T, VD);
    }
    DTensor features = linear(post, kProjector, true, DV);
    for (int cam = 0; cam < config_.cameras; ++cam) {
      const DTensor features_cam = view(features, cam * B * T * DV, {B, T, DV});
      if (capture) capture("image_features.cam" + std::to_string(cam), features_cam);
      copy_tokens(prefix, P, cam * T, as_dtype(features_cam, sd), T, 0, T, DV, B);  // bf16 features into the fp32 prefix
    }
    arena_.release(mark);
  }
  {
    const size_t mark = arena_.mark();
    DTensor text = alloc(sd, {B, st.text_len, DV});
    if (f32_stream_) {  // the fp32 embedding table, scaled in fp32 (the embedding is not autocast)
      kernels::embedding_gather_f32(static_cast<const float*>(param(kEmbed)), st.text_ids.as<int64_t>(), f32(text), B * st.text_len, DV);
      kernels::scale_f32(f32(text), f32(text), static_cast<float>(std::sqrt(double(DV))), text.numel());
    } else {
      kernels::embedding_gather_bf16(static_cast<uint16_t*>(param(kEmbed)), st.text_ids.as<int64_t>(), u16(text), B * st.text_len, DV);
      kernels::scale_bf16(u16(text), u16(text), static_cast<float>(std::sqrt(double(DV))), text.numel());
    }
    copy_tokens(prefix, P, config_.cameras * T, text, st.text_len, 0, st.text_len, DV, B);
    if (soft_len() > 0) {  // the learned prompt rows of each sample's dataset, after the text (not scaled)
      const int64_t L = soft_len();
      DTensor soft = alloc(sd, {B, L, DV});
      if (sd == DType::F32) {
        kernels::embedding_gather_f32(static_cast<const float*>(param(kSoftPrompt)), st.soft_ids.as<int64_t>(), f32(soft), B * L, DV);
      } else {
        kernels::embedding_gather_bf16(static_cast<uint16_t*>(param(kSoftPrompt)), st.soft_ids.as<int64_t>(), u16(soft), B * L, DV);
      }
      copy_tokens(prefix, P, config_.cameras * T + st.text_len, soft, L, 0, L, DV, B);
    }
    arena_.release(mark);
  }
  return prefix;
}

// ---- training forward ------------------------------------------------------------------------------------
StepOutputs Step::forward(const StepInputs& in, StepState& st, const CaptureFn& capture, const ForwardHooks& hooks) {
  const int64_t B = in.batch, S = config_.suffix_len, DE = kExpertDim;
  const int64_t A = in.actions.shape[2];
  blas_.set_samples(B);
  if (!st.prepared) prepare(in, st, false);
  if (activation_budget_ == kAutoBudget && B != auto_budget_batch_) {  // calibrate: recompute everything, measure the peak
    calibrating_budget_ = true;
    arena_.reset_peak();
  }
  if (in.loss_mask.data) {  // the loss weights and their bf16-rounded count, for the mean and the backward
    if (in.loss_mask.numel() != B * S * A) throw std::runtime_error("loss_mask must be [batch, suffix_len, action_dim]");
    st.loss_mask = in.loss_mask;
    st.loss_count = alloc(DType::F32, {1});
    kernels::loss_mask_count(in.loss_mask, st.loss_count.as<float>());
  } else {
    st.loss_mask = {};
    st.loss_count = {};
  }
  const ActivationPlan plan = plan_activations(B);
  std::shared_ptr<SavedActivations> saved;
  if (plan.bytes > 0) {
    saved = std::make_shared<SavedActivations>();
    saved->siglip.resize(kVisionLayers);
    saved->joint.resize(kLayers);
    st.saved = saved;
  }
  NvtxRange forward_range("forward");

  DTensor prefix = embed_prefix(in, st, &plan, saved.get(), true, capture, hooks);
  if (capture) capture("prefix_embs", prefix);
  if (hooks.after_prefix) hooks.after_prefix(prefix);

  // suffix blocks and AdaRMS conditions: the action projection and the time MLP run in their weights' dtype; the
  // expert takes the projected actions in bf16 (suffix_embs.to(bf16)) and the conditions as the time MLP leaves them
  const DType action_dtype = compute_dtype("model.action_in_proj");
  for (int blk = 0; blk < blocks_; ++blk) {
    st.x[blk] = alloc(action_dtype, {B, S, A});
    objective_.block_input(blk, in, st.time_dev, st.x[blk]);
  }
  DTensor suffix = alloc(DType::BF16, {B, blocks_ * S, DE});
  for (int blk = 0; blk < blocks_; ++blk) {
    const size_t mark = arena_.mark();
    DTensor emb = as_dtype(linear(st.x[blk], "model.action_in_proj", true, DE), DType::BF16);
    copy_tokens(suffix, blocks_ * S, blk * S, emb, S, 0, S, DE, B);
    arena_.release(mark);
  }
  for (int blk = 0; blk < blocks_; ++blk) {
    DTensor h1 = linear(st.time_embedding[blk], "model.time_mlp_in", true, DE);
    silu(h1, h1);
    st.conditions[blk] = linear(h1, "model.time_mlp_out", true, DE);
    silu(st.conditions[blk], st.conditions[blk]);
    // the adaptive-norm dense layers read the condition in their compute dtype (the JAX host casts it to bf16 there)
    st.dense_conditions[blk] = as_dtype(st.conditions[blk], compute_dtype(kExpertNorm));
  }
  if (capture) {
    const size_t mark = arena_.mark();
    for (int blk = 0; blk < blocks_; ++blk) capture("suffix_embs." + std::to_string(blk), gather_block(suffix, blk));
    arena_.release(mark);
    for (int blk = 0; blk < blocks_; ++blk) capture("adarms_cond." + std::to_string(blk), st.conditions[blk]);
  }
  if (hooks.after_suffix) hooks.after_suffix(suffix);

  // masks and RoPE tables (allocated by prepare(); filled here, while the towers run, unless already uploaded)
  if (!st.tables_uploaded) upload_tables(in, st);

  // joint layers
  for (int64_t layer = 0; layer < kLayers; ++layer) {
    NvtxRange layer_range("fwd.joint." + std::to_string(layer));
    st.joint_prefix_inputs.push_back(copy_of(prefix));
    st.joint_suffix_inputs.push_back(copy_of(suffix));
    const size_t mark = arena_.mark();
    JointCache cache;
    const bool keep = plan.joint_core[layer];
    joint_layer(st.joint_prefix_inputs.back(), st.joint_suffix_inputs.back(), prefix, suffix, layer, st, cache, true, keep,
                keep && plan.joint_mlp[layer]);
    if (capture) {  // the layer's adaptive-norm modulations live in its cache: captured before the cache may be released
      for (int blk = 0; blk < blocks_; ++blk) {
        capture("adarms_mod." + std::to_string(layer) + ".input." + std::to_string(blk), cache.blocks[blk].mod_in);
        capture("adarms_mod." + std::to_string(layer) + ".post." + std::to_string(blk), cache.blocks[blk].mod2);
      }
    }
    if (keep) {
      saved->joint[layer] = cache;
    } else {
      arena_.release(mark);
    }
    if (hooks.after_joint_layer) {
      DTensor none;
      hooks.after_joint_layer(layer, layer != kLayers - 1 ? prefix : none, suffix);
    }
    if (capture) {
      if (layer != kLayers - 1) capture("joint." + std::to_string(layer) + ".prefix_out", prefix);
      capture("joint." + std::to_string(layer) + ".suffix_out", suffix);
    }
  }
  st.suffix_final = suffix;

  // final expert norm, action head, loss
  const DType head_dtype = compute_dtype("model.action_out_proj");
  for (int blk = 0; blk < blocks_; ++blk) {
    // Persistent tensors first; the scratch (x_c, gate, the head's input cast) sits above them and is released.
    st.final_modulation[blk] = linear(st.dense_conditions[blk], kExpertNorm, true, 3 * DE);
    st.final_normed[blk] = alloc(DType::BF16, {B, S, DE});
    st.pi[blk] = alloc(head_dtype, {B, S, A});
    {
      const size_t mark = arena_.mark();
      DTensor x_c = gather_block(suffix, blk);
      DTensor gate = alloc(DType::BF16, {B, DE});
      kernels::ada_rms_norm_bf16(u16(x_c), st.final_modulation[blk], u16(st.final_normed[blk]), u16(gate), kEps, B, S, DE);
      // the action head runs in its weights' dtype (suffix_out.to(float32) ahead of an f32 head)
      linear_into(as_dtype(st.final_normed[blk], head_dtype), "model.action_out_proj", true, st.pi[blk]);
      arena_.release(mark);
    }
    if (capture) {
      capture("adarms_mod.final." + std::to_string(blk), st.final_modulation[blk]);
      capture("action_out_in." + std::to_string(blk), st.final_normed[blk]);
      capture("action_out." + std::to_string(blk), st.pi[blk]);
    }
  }
  StepOutputs outputs;
  st.loss_elements = alloc(DType::F32, {B, S, A});
  objective_.loss(in, st.pi, st.loss_elements);
  outputs.loss_elements = st.loss_elements;
  if (!st.defer_loss_read) outputs.loss_mean = loss_mean(st);
  if (capture) capture("losses_after_forward", st.loss_elements);
  return outputs;
}

// ---- training backward -----------------------------------------------------------------------------------
void Step::backward(const StepInputs& in, const StepState& st, DeviceBuffer& grads, const CaptureFn& capture) {
  const int64_t B = st.batch, P = prefix_len(), S = config_.suffix_len, DV = kVlmDim, DE = kExpertDim, T = kVisionTokens, VD = kVisionDim;
  const int64_t A = in.actions.shape[2];
  if (grads.nbytes() != weights_.grad_total_bytes()) {
    throw std::runtime_error("grad buffer must match the gradient layout (ModelWeights::grad_total_bytes)");
  }
  grads_ = static_cast<uint16_t*>(grads.data());
  grads_written_.clear();
  blas_.set_samples(B);
  const SavedActivations* saved = static_cast<SavedActivations*>(st.saved.get());
  const size_t backward_mark = arena_.mark();
  NvtxRange backward_range("backward");

  // loss -> action head -> final expert norm
  std::vector<DTensor> d_pi(blocks_);
  for (int blk = 0; blk < blocks_; ++blk) d_pi[blk] = alloc(st.pi[blk].dtype, {B, S, A});
  objective_.loss_backward(in, st.pi, d_pi, st.loss_mask, st.loss_count);
  const DType sd = f32_stream_ ? DType::F32 : DType::BF16;  // the VLM's residual streams
  DTensor d_suffix = zeros(DType::BF16, {B, blocks_ * S, DE});
  // the prefix rows' gradient: read by the layers that walk the language model and by what lies below the prefix
  bool prefix_read = capture || prefix_grad_ || soft_len() > 0;
  for (int64_t layer = 0; layer < kLayers; ++layer) prefix_read = prefix_read || vlm_backward_[layer];
  DTensor d_prefix = prefix_read ? zeros(sd, {B, P, DV}) : alloc(sd, {B, P, DV});
  std::vector<DTensor> d_cond(blocks_);
  for (int blk = 0; blk < blocks_; ++blk) d_cond[blk] = zeros(st.conditions[blk].dtype, {B, DE});
  for (int blk = 0; blk < blocks_; ++blk) {
    const size_t mark = arena_.mark();
    DTensor d_normed = alloc(DType::BF16, {B, S, DE});
    {
      // the head's input is the final norm's bf16 output in the head's dtype; its gradient comes back through the cast
      const size_t head_mark = arena_.mark();
      const DTensor head_in = as_dtype(st.final_normed[blk], st.pi[blk].dtype);
      DTensor d_head_in = head_in.dtype == DType::BF16 ? d_normed : alloc(head_in.dtype, {B, S, DE});
      linear_backward(head_in, "model.action_out_proj", true, d_pi[blk], &d_head_in, false);
      if (head_in.dtype != DType::BF16) kernels::cast_f32_to_bf16(f32(d_head_in), u16(d_normed), d_normed.numel());
      arena_.release(head_mark);
    }
    if (capture) capture("grad.action_out_in." + std::to_string(blk), d_normed);
    DTensor x_c = gather_block(st.suffix_final, blk);
    DTensor inv = alloc(DType::F32, {B * S});
    kernels::row_inv_rms(u16(x_c), f32(inv), kEps, B * S, DE);
    DTensor d_gate = zeros(DType::BF16, {B, DE});
    DTensor d_mod = alloc(st.final_modulation[blk].dtype, {B, 3 * DE}), d_x = alloc(DType::BF16, {B, S, DE});
    kernels::ada_rms_norm_backward_bf16(u16(x_c), f32(inv), st.final_modulation[blk], u16(d_normed), u16(d_gate), u16(d_x), d_mod, B, S, DE);
    if (capture) capture("grad.adarms_mod.final." + std::to_string(blk), d_mod);
    dense_backward(st, blk, kExpertNorm, d_mod, d_cond);
    copy_tokens(d_suffix, blocks_ * S, blk * S, d_x, S, 0, S, DE, B);
    arena_.release(mark);
  }

  // joint layers, recomputing each layer's internals from its saved inputs
  for (int64_t layer = kLayers - 1; layer >= 0; --layer) {
    if (capture) {
      if (layer != kLayers - 1) capture("grad.joint." + std::to_string(layer) + ".prefix_out", d_prefix);
      capture("grad.joint." + std::to_string(layer) + ".suffix_out", d_suffix);
    }
    const size_t mark = arena_.mark();
    JointCache recomputed;
    const JointCache* cache = saved && saved->joint[layer].hn_p.data ? &saved->joint[layer] : nullptr;
    if (!cache) {
      NvtxRange recompute_range("bwd.joint.recompute." + std::to_string(layer));
      DTensor prefix_out, suffix_out;  // not written by the recompute
      joint_layer(st.joint_prefix_inputs[layer], st.joint_suffix_inputs[layer], prefix_out, suffix_out, layer, st, recomputed, false);
      cache = &recomputed;
    }
    NvtxRange grad_range("bwd.joint.grad." + std::to_string(layer));
    joint_layer_backward(st.joint_prefix_inputs[layer], st.joint_suffix_inputs[layer], *cache, layer, st, d_prefix, d_suffix, d_cond, capture);
    arena_.release(mark);
    if (gradients_ready_) {
      gradients_ready_(kVlm + std::to_string(layer) + ".");
      gradients_ready_(kExpert + std::to_string(layer) + ".");
    }
  }

  if (capture) {
    capture("grad.prefix_embs", d_prefix);
    for (int blk = 0; blk < blocks_; ++blk) capture("grad.adarms_cond." + std::to_string(blk), d_cond[blk]);
  }

  // suffix embeddings and time MLP
  for (int blk = 0; blk < blocks_; ++blk) {
    const size_t mark = arena_.mark();
    DTensor d_emb = gather_block(d_suffix, blk);
    if (capture) capture("grad.suffix_embs." + std::to_string(blk), d_emb);
    // the gradient of suffix_embs.to(bf16) returns to the projection's dtype
    linear_backward(st.x[blk], "model.action_in_proj", true, as_dtype(d_emb, st.x[blk].dtype), nullptr, false);
    DTensor h1 = linear(st.time_embedding[blk], "model.time_mlp_in", true, DE);
    DTensor a1 = alloc(h1.dtype, h1.shape);
    silu(h1, a1);
    DTensor h2 = linear(a1, "model.time_mlp_out", true, DE);
    DTensor d_h2 = alloc(h2.dtype, h2.shape);
    silu_backward(h2, d_cond[blk], d_h2);
    DTensor d_a1 = alloc(a1.dtype, a1.shape);
    linear_backward(a1, "model.time_mlp_out", true, d_h2, &d_a1, false);
    silu_backward(h1, d_a1, d_a1);
    linear_backward(st.time_embedding[blk], "model.time_mlp_in", true, d_a1, nullptr, false);
    arena_.release(mark);
  }
  if (gradients_ready_) {
    for (const char* name : {"model.action_in_proj.", "model.time_mlp_in.", "model.time_mlp_out.", "model.action_out_proj.", kExpertNorm.c_str()}) {
      gradients_ready_(name);
    }
  }

  // text embeddings (tied with paligemma.lm_head)
  if (weights_.get(kEmbed).in_graph) {
    const size_t mark = arena_.mark();
    DTensor d_text = alloc(sd, {B, st.text_len, DV});
    copy_tokens(d_text, st.text_len, 0, d_prefix, P, config_.cameras * T, st.text_len, DV, B);
    const DTensor table_grad = grad_tensor(kEmbed);
    if (table_grad.dtype != sd) throw std::runtime_error("embedding gradient dtype must match the text stream");
    {  // the scatter writes the rows of the ids in the batch; the rest of the table's gradient is zero
      if (touch(kEmbed)) throw std::runtime_error("embedding gradient produced twice");
      kernels::zero_bytes(table_grad.data, static_cast<int64_t>(table_grad.nbytes()));
    }
    if (sd == DType::F32) {
      kernels::scale_f32(f32(d_text), f32(d_text), static_cast<float>(std::sqrt(double(DV))), d_text.numel());
      kernels::embedding_backward_accumulate_f32(f32(d_text), st.embed_unique_ids.as<int64_t>(), st.embed_group_offsets.as<int64_t>(),
                                                 st.embed_group_order.as<int64_t>(), f32(table_grad), st.embed_unique_count.as<int64_t>(),
                                                 st.embed_unique_ids.numel(), DV);
    } else {
      kernels::scale_bf16(u16(d_text), u16(d_text), static_cast<float>(std::sqrt(double(DV))), d_text.numel());
      kernels::embedding_backward_accumulate_bf16(u16(d_text), st.embed_unique_ids.as<int64_t>(), st.embed_group_offsets.as<int64_t>(),
                                                  st.embed_group_order.as<int64_t>(), grad(kEmbed), st.embed_unique_count.as<int64_t>(),
                                                  st.embed_unique_ids.numel(), DV);
    }
    arena_.release(mark);
    if (gradients_ready_) gradients_ready_(weights_.get(kEmbed).name);
  }
  if (soft_len() > 0 && weights_.get(kSoftPrompt).in_graph) {  // soft prompt rows: the prompt columns' gradient summed per table row, in group order
    const int64_t L = soft_len();
    const size_t mark = arena_.mark();
    DTensor d_soft = alloc(sd, {B, L, DV});
    copy_tokens(d_soft, L, 0, d_prefix, P, config_.cameras * T + st.text_len, L, DV, B);
    const DTensor table_grad = grad_tensor(kSoftPrompt);
    if (table_grad.dtype != sd) throw std::runtime_error("soft prompt gradient dtype must match the text stream");
    if (touch(kSoftPrompt)) throw std::runtime_error("soft prompt gradient produced twice");
    kernels::zero_bytes(table_grad.data, static_cast<int64_t>(table_grad.nbytes()));
    if (sd == DType::F32) {
      kernels::embedding_backward_accumulate_f32(f32(d_soft), st.soft_unique_ids.as<int64_t>(), st.soft_group_offsets.as<int64_t>(),
                                                 st.soft_group_order.as<int64_t>(), f32(table_grad), st.soft_unique_count.as<int64_t>(),
                                                 st.soft_unique_ids.numel(), DV);
    } else {
      kernels::embedding_backward_accumulate_bf16(u16(d_soft), st.soft_unique_ids.as<int64_t>(), st.soft_group_offsets.as<int64_t>(),
                                                  st.soft_group_order.as<int64_t>(), grad(kSoftPrompt), st.soft_unique_count.as<int64_t>(),
                                                  st.soft_unique_ids.numel(), DV);
    }
    arena_.release(mark);
    if (gradients_ready_) gradients_ready_(weights_.get(kSoftPrompt).name);
  }

  // vision tower: the three cameras as one batch (camera-major rows), the patch embedding per camera. A frozen tower
  // under a trainable projector gets the projector's weight gradient alone; a frozen tower and projector get nothing.
  if (tower_backward_ || projector_backward_) {
    NvtxRange tower_range("bwd.siglip");
    const int64_t BV = config_.cameras * B;
    const size_t mark = arena_.mark();
    // the image features are bf16 (the projector's output); their gradient leaves the fp32 prefix stream through that cast
    DTensor d_features = alloc(DType::BF16, {BV, T, DV});
    const DTensor d_prefix_b = as_dtype(d_prefix, DType::BF16);
    for (int cam = 0; cam < config_.cameras; ++cam) {
      DTensor d_cam = view(d_features, cam * B * T * DV, {B, T, DV});
      copy_tokens(d_cam, T, 0, d_prefix_b, P, cam * T, T, DV, B);
      if (capture) capture("grad.image_features.cam" + std::to_string(cam), d_cam);
    }
    const DTensor& tower_out = st.siglip_outputs;
    if (tower_out.dtype != sd) throw std::runtime_error("vision tower output dtype must match the stream");
    DTensor mean = alloc(DType::F32, {BV * T}), inv = alloc(DType::F32, {BV * T});
    DTensor post = alloc(DType::BF16, {BV, T, VD});
    const std::string post_ln_w = kVision + "post_layernorm.weight", post_ln_b = kVision + "post_layernorm.bias";
    if (sd == DType::F32) {
      kernels::row_mean_inv_std_f32(f32(tower_out), f32(mean), f32(inv), kEps, BV * T, VD);
      kernels::layer_norm_from_stats_f32_to_bf16(f32(tower_out), f32(mean), f32(inv), static_cast<const float*>(param(post_ln_w)),
                                                 static_cast<const float*>(param(post_ln_b)), u16(post), BV * T, VD);
    } else {
      kernels::row_mean_inv_std(u16(tower_out), f32(mean), f32(inv), kEps, BV * T, VD);
      kernels::layer_norm_bf16(u16(tower_out), static_cast<uint16_t*>(param(post_ln_w)), static_cast<uint16_t*>(param(post_ln_b)), u16(post), kEps,
                               BV * T, VD);
    }
    if (!tower_backward_) {  // the projector's weight gradient alone; its input gradient reaches nothing trainable
      linear_backward(post, kProjector, true, d_features, nullptr, false);
      arena_.release(mark);
    }
    DTensor d_h = tower_backward_ ? alloc(sd, {BV, T, VD}) : DTensor{};
    if (!tower_backward_) {
    } else if (sd == DType::F32) {
      DTensor d_post = alloc(DType::F32, {BV, T, VD});
      linear_backward_f32_input(post, kProjector, true, d_features, d_post, false);
      kernels::layer_norm_backward_f32(f32(tower_out), f32(mean), f32(inv), static_cast<const float*>(param(post_ln_w)), f32(d_post), f32(d_h),
                                       f32(grad_slot(post_ln_w)), f32(grad_slot(post_ln_b)), BV * T, VD, ln_touch(post_ln_w, post_ln_b));
    } else {
      DTensor d_post = alloc(DType::BF16, {BV, T, VD});
      linear_backward(post, kProjector, true, d_features, &d_post, false);
      kernels::layer_norm_backward_bf16(u16(tower_out), f32(mean), f32(inv), static_cast<uint16_t*>(param(post_ln_w)), u16(d_post), u16(d_h),
                                        u16(grad_slot(post_ln_w)), u16(grad_slot(post_ln_b)), BV * T, VD, ln_touch(post_ln_w, post_ln_b));
    }
    st_causal_frames_ = st.causal_frames;
    const int64_t F = frames(), BF = B * F;
    for (int64_t layer = kVisionLayers - 1; tower_backward_ && layer >= tower_backward_from_; --layer) {
      const int64_t Fl = vision_frames_at(layer), BVl = BV * Fl;
      if (Fl > 1 && layer + 1 == vision_drop_layer()) {
        // MEM: the past frames were sliced off after this layer, so their output gradient is zero; the current frame's
        // gradient goes to its rows
        DTensor d_full = alloc(sd, {BVl, T, VD});
        kernels::zero_bytes(d_full.data, static_cast<int64_t>(d_full.nbytes()));
        const int64_t row = T * VD * dtype_size(sd);
        kernels::copy_rows(static_cast<char*>(d_full.data) + (Fl - 1) * row, Fl * row, d_h.data, row, row, BV);
        d_h = d_full;
      }
      const size_t lmark = arena_.mark();
      SiglipCache recomputed;
      const SiglipCache* cache = saved && saved->siglip[layer].ln1.data ? &saved->siglip[layer] : nullptr;
      if (!cache) {
        DTensor h_out;  // not written by the recompute
        siglip_layer(st.siglip_inputs[layer], h_out, BVl, layer, recomputed, false);
        cache = &recomputed;
      }
      DTensor d_in = alloc(sd, {BVl, T, VD});
      siglip_layer_backward(st.siglip_inputs[layer], *cache, BVl, layer, d_h, d_in);
      copy_device_to_device(d_h.data, d_in.data, d_in.nbytes());
      arena_.release(lmark);
      if (gradients_ready_) gradients_ready_(kVision + "encoder.layers." + std::to_string(layer) + ".");
    }
    if (tower_backward_ && tower_embed_backward_) {
      // the gradient of the embedding's cast to the stream dtype returns to the convolution's compute dtype
      const std::string patch_embedding = kVision + "embeddings.patch_embedding";
      const DType patch_dtype = compute_dtype(patch_embedding);
      const DTensor d_embedded = as_dtype(d_h, patch_dtype);
      for (int cam = 0; cam < config_.cameras; ++cam) {
        const size_t cam_mark = arena_.mark();
        DTensor patches = alloc(patch_dtype, {BF, T, 3 * kPatch * kPatch});
        kernels::im2col_patches(in.images[cam], patches, BF, 3, kImage, kPatch);
        linear_backward(patches, patch_embedding, true, view(d_embedded, cam * BF * T * VD, {BF, T, VD}), nullptr, false, 3 * kPatch * kPatch);
        arena_.release(cam_mark);
      }
      // the position embedding is added in the stream's dtype: its gradient is the stream gradient summed over the batch
      // (every frame of every camera)
      const std::string pos_name = kVision + "embeddings.position_embedding.weight";
      if (weights_.get(pos_name).in_graph) {
        const DTensor pos_grad = grad_tensor(pos_name);
        kernels::sum_rows_accumulate(pos_grad.dtype == d_h.dtype ? d_h : as_dtype(d_h, pos_grad.dtype), pos_grad, BV * F, T * VD, touch(pos_name));
      }
    }
    if (tower_backward_) arena_.release(mark);
  }
  // Gradients no producer wrote are zero (the buffer is not zeroed between steps).
  grads_unproduced_.clear();
  for (const auto& p : weights_.params()) {
    if (!p.in_graph || grads_written_.count(p.name)) continue;
    grads_unproduced_.push_back(p.name);
    kernels::zero_bytes(grads_ + p.grad_offset / sizeof(uint16_t), static_cast<int64_t>(p.nbytes));
  }
  if (calibrating_budget_) {  // what the arena holds above the recompute-everything high-water mark goes to kept activations
    const size_t margin = static_cast<size_t>(512) << 20;
    auto_budget_bytes_ = arena_.capacity() > arena_.peak() + margin ? arena_.capacity() - arena_.peak() - margin : 0;
    auto_budget_batch_ = in.batch;
    calibrating_budget_ = false;
  }
  arena_.release(backward_mark);
}

// ---- the policy schedule (rollout) -----------------------------------------------------------------------
// The training forward split along its rows. A joint layer runs the language model's half over the prefix rows and
// the action expert's half over the action rows, and joins them only in the attention, where every query reads the
// keys and values of both. The prefix rows never read an action token (the mask), so their half can run once per
// observation; the action rows then run per evaluation against the kept keys and values. Each function below issues
// the calls joint_layer issues for its rows, on the same operand layouts (keys and values as [B, prefix + suffix, 256]
// rows, logits and probabilities on the same key pitch), so with width-invariant GEMM algorithms the results are the
// training forward's bits.
void Step::policy_vlm_layer(const DTensor& prefix_in, DTensor& prefix_out, int64_t layer, const DTensor& mask_p, const DTensor& cos_p,
                            const DTensor& sin_p, PolicyState& ps, const DTensor* valid_p) {
  // R rows of every sample are computed (the prefix's, or its rows up to the batch's last valid text column); the keys
  // and values keep the whole prefix's layout, the rows that hold no token as zeros.
  const int64_t B = prefix_in.shape[0], R = prefix_in.shape[1], P = prefix_len(), S = config_.suffix_len, H = kHeads, HD = kHeadDim, DV = kVlmDim;
  const int64_t K_A = P + S, K_P = key_pitch(), K_P32 = probs_pitch(K_P);
  DTensor inv_p = alloc(DType::F32, {B * R}), hn_p = alloc(DType::BF16, {B, R, DV});
  kernels::rms_norm_rows_bf16(u16(prefix_in), param_tensor(layer_name(kVlm, layer, "input_layernorm.weight")), u16(hn_p), f32(inv_p), kEps, B * R, DV);
  {  // keys (rotated) and values of the prefix rows, kept for every evaluation
    const size_t mark = arena_.mark();
    DTensor k_p = linear(hn_p, layer_name(kVlm, layer, "self_attn.k_proj"), false, HD);
    DTensor v_p = linear(hn_p, layer_name(kVlm, layer, "self_attn.v_proj"), false, HD);
    DTensor k_rot = alloc(DType::BF16, {B, R, 1, HD});
    kernels::rope_bf16(u16(k_p), u16(cos_p), u16(sin_p), u16(k_rot), B, R, 1, HD);
    if (valid_p) {
      kernels::copy_tokens_where(ps.k[layer].data, K_A, k_rot.data, R, valid_p->as<uint8_t>(), R, HD * 2, B);
      kernels::copy_tokens_where(ps.v[layer].data, K_A, v_p.data, R, valid_p->as<uint8_t>(), R, HD * 2, B);
    } else {
      copy_tokens(ps.k[layer], K_A, 0, k_rot, R, 0, R, HD, B);
      copy_tokens(ps.v[layer], K_A, 0, v_p, R, 0, R, HD, B);
    }
    arena_.release(mark);
  }
  if (layer == kLayers - 1) return;  // the last layer's prefix output has no reader: only its keys and values are needed

  DTensor att_p = alloc(DType::BF16, {B, R, DV});
  {
    const size_t mark = arena_.mark();
    DTensor q_p = linear(hn_p, layer_name(kVlm, layer, "self_attn.q_proj"), false, H * HD);
    DTensor q_rot = alloc(DType::BF16, {B, R, H, HD});
    kernels::rope_bf16(u16(q_p), u16(cos_p), u16(sin_p), u16(q_rot), B, R, H, HD);
    const DType logits_dtype = fp32_attention_logits_ ? DType::F32 : DType::BF16;
    const float att_scale = 1.0f / std::sqrt(static_cast<float>(HD));
    DTensor logits = alloc(logits_dtype, {B, R * H, K_P}), probs = alloc(DType::BF16, {B, R * H, K_P});
    blas_.matmul(DType::BF16, logits_dtype, false, q_rot.data, R * H, HD, HD, R * H * HD, true, ps.k[layer].data, K_A, HD, HD, K_A * HD, logits.data,
                 K_P, R * H * K_P, B);
    joint_softmax(logits, mask_p.as<uint8_t>(), probs, DTensor{}, att_scale, B, R, H, K_A, K_P, K_P32);
    blas_.matmul(DType::BF16, false, probs.data, R * H, K_A, K_P, R * H * K_P, false, ps.v[layer].data, K_A, HD, HD, K_A * HD, att_p.data, HD,
                 R * H * HD, B);
    arena_.release(mark);
  }
  DTensor r1 = alloc(DType::BF16, {B, R, DV}), inv2 = alloc(DType::F32, {B * R}), hn2 = alloc(DType::BF16, {B, R, DV});
  {
    const size_t mark = arena_.mark();
    DTensor o = linear(att_p, layer_name(kVlm, layer, "self_attn.o_proj"), false, DV);
    kernels::add_bf16(u16(prefix_in), u16(o), u16(r1), r1.numel());
    arena_.release(mark);
  }
  kernels::rms_norm_rows_bf16(u16(r1), param_tensor(layer_name(kVlm, layer, "post_attention_layernorm.weight")), u16(hn2), f32(inv2), kEps, B * R, DV);
  const ParamView& gate_w = weights_.get(layer_name(kVlm, layer, "mlp.gate_proj.weight"));
  const ParamView& up_w = weights_.get(layer_name(kVlm, layer, "mlp.up_proj.weight"));
  const bool fused = fused_gate_up(gate_w, up_w);
  // The training forward's chunks, so that without invariant algorithms the two schedules make the same GEMM calls.
  // With them a row's product does not depend on its call's rows, and nothing here is kept for a backward: the
  // rollout then runs kPolicyMlpChunkSamples at a time (the same bits, fewer and larger products).
  const int64_t chunk = blas_.invariant() ? std::max(kMlpChunkSamples, kPolicyMlpChunkSamples) : kMlpChunkSamples;
  for (int64_t s0 = 0; s0 < B; s0 += chunk) {
    const int64_t n = std::min(chunk, B - s0);
    const Blas::SampleScope chunk_samples(blas_, n);
    const size_t mark = arena_.mark();
    const DTensor x = view(hn2, s0 * R * DV, {n, R, DV});
    DTensor prod;
    if (fused) {
      DTensor gu = alloc(DType::BF16, {n, R, 2 * kVlmMlp});
      blas_.linear_bf16(x.data, operand_ptr(gate_w.name), nullptr, gu.data, n * R, DV, 2 * kVlmMlp);
      prod = alloc(DType::BF16, {n, R, kVlmMlp});
      kernels::geglu_rows_bf16(u16(gu), u16(gu) + kVlmMlp, 2 * kVlmMlp, u16(prod), kVlmMlp, n * R, kVlmMlp);
    } else {
      DTensor g_pre = alloc(DType::BF16, {n, R, kVlmMlp}), up = alloc(DType::BF16, {n, R, kVlmMlp});
      blas_.linear_bf16(x.data, operand_ptr(gate_w.name), nullptr, g_pre.data, n * R, DV, kVlmMlp);
      blas_.linear_bf16(x.data, operand_ptr(up_w.name), nullptr, up.data, n * R, DV, kVlmMlp);
      prod = g_pre;
      kernels::geglu_bf16(u16(g_pre), u16(up), u16(prod), prod.numel());
    }
    DTensor down = linear(prod, layer_name(kVlm, layer, "mlp.down_proj"), false, DV);
    kernels::add_bf16(u16(view(r1, s0 * R * DV, {n, R, DV})), u16(down), u16(view(prefix_out, s0 * R * DV, {n, R, DV})), n * R * DV);
    arena_.release(mark);
  }
}

void Step::policy_expert_layer(const DTensor& suffix_in, DTensor& suffix_out, int64_t layer, const DTensor& dense_condition, PolicyState& ps,
                               JointCache* keep) {
  const int64_t B = suffix_in.shape[0], P = prefix_len(), S = config_.suffix_len, H = kHeads, HD = kHeadDim, DV = kVlmDim, DE = kExpertDim, K_A = P + S;
  const int64_t K_P = key_pitch(), K_P32 = probs_pitch(K_P);
  DTensor mod_in = linear(dense_condition, layer_name(kExpert, layer, "input_layernorm.dense"), true, 3 * DE);
  DTensor inv_in = alloc(DType::F32, {B * S}), hn = alloc(DType::BF16, {B, S, DE}), gate_in = alloc(DType::BF16, {B, DE});
  kernels::row_inv_rms(u16(suffix_in), f32(inv_in), kEps, B * S, DE);
  kernels::ada_rms_norm_from_inv_bf16(u16(suffix_in), f32(inv_in), mod_in, u16(hn), u16(gate_in), B, S, DE);
  DTensor att_s = alloc(DType::BF16, {B, S, DV});
  // kept for the backward: the rotated queries in the joint layout the backward reads ([B, prefix + suffix, heads, 256],
  // the action rows written; the prefix rows are never read with a frozen prefix)
  DTensor q_kept = keep ? alloc(DType::BF16, {B, K_A, H, HD}) : DTensor{};
  {
    const size_t mark = arena_.mark();
    DTensor q = linear(hn, layer_name(kExpert, layer, "self_attn.q_proj"), false, H * HD);
    DTensor k = linear(hn, layer_name(kExpert, layer, "self_attn.k_proj"), false, HD);
    DTensor v = linear(hn, layer_name(kExpert, layer, "self_attn.v_proj"), false, HD);
    DTensor q_rot = alloc(DType::BF16, {B, S, H, HD}), k_rot = alloc(DType::BF16, {B, S, 1, HD});
    kernels::rope_bf16(u16(q), u16(ps.rope_cos_s), u16(ps.rope_sin_s), u16(q_rot), B, S, H, HD);
    kernels::rope_bf16(u16(k), u16(ps.rope_cos_s), u16(ps.rope_sin_s), u16(k_rot), B, S, 1, HD);
    copy_tokens(ps.k[layer], K_A, P, k_rot, S, 0, S, HD, B);  // the action rows behind the prefix's
    copy_tokens(ps.v[layer], K_A, P, v, S, 0, S, HD, B);
    if (keep) copy_tokens(q_kept, K_A, P, q_rot, S, 0, S, H * HD, B);
    const DType logits_dtype = fp32_attention_logits_ ? DType::F32 : DType::BF16;
    const float att_scale = 1.0f / std::sqrt(static_cast<float>(HD));
    DTensor logits = alloc(logits_dtype, {B, S * H, K_P}), probs = alloc(DType::BF16, {B, S * H, K_P});
    blas_.matmul(DType::BF16, logits_dtype, false, q_rot.data, S * H, HD, HD, S * H * HD, true, ps.k[layer].data, K_A, HD, HD, K_A * HD, logits.data,
                 K_P, S * H * K_P, B);
    joint_softmax(logits, ps.mask_s.as<uint8_t>(), probs, DTensor{}, att_scale, B, S, H, K_A, K_P, K_P32);
    blas_.matmul(DType::BF16, false, probs.data, S * H, K_A, K_P, S * H * K_P, false, ps.v[layer].data, K_A, HD, HD, K_A * HD, att_s.data, HD,
                 S * H * HD, B);
    arena_.release(mark);
  }
  DTensor o = linear(att_s, layer_name(kExpert, layer, "self_attn.o_proj"), false, DE);
  DTensor r1 = alloc(DType::BF16, {B, S, DE});
  kernels::gated_residual_bf16(u16(suffix_in), u16(o), u16(gate_in), u16(r1), B, S, DE);
  DTensor mod2 = linear(dense_condition, layer_name(kExpert, layer, "post_attention_layernorm.dense"), true, 3 * DE);
  DTensor inv2 = alloc(DType::F32, {B * S}), hn2 = alloc(DType::BF16, {B, S, DE}), gate_post = alloc(DType::BF16, {B, DE});
  kernels::row_inv_rms(u16(r1), f32(inv2), kEps, B * S, DE);
  kernels::ada_rms_norm_from_inv_bf16(u16(r1), f32(inv2), mod2, u16(hn2), u16(gate_post), B, S, DE);
  DTensor g_pre = linear(hn2, layer_name(kExpert, layer, "mlp.gate_proj"), false, kExpertMlp);
  DTensor up = linear(hn2, layer_name(kExpert, layer, "mlp.up_proj"), false, kExpertMlp);
  DTensor prod = alloc(DType::BF16, g_pre.shape);
  kernels::geglu_bf16(u16(g_pre), u16(up), u16(prod), prod.numel());
  DTensor down = linear(prod, layer_name(kExpert, layer, "mlp.down_proj"), false, DE);
  kernels::gated_residual_bf16(u16(r1), u16(down), u16(gate_post), u16(suffix_out), B, S, DE);
  if (keep) {  // the layer's internals as joint_layer leaves them for joint_layer_backward (the frozen-prefix path reads these)
    keep->blocks.resize(1);
    ExpertBlockCache& e = keep->blocks[0];
    e.x_in = suffix_in;
    e.inv_in = inv_in;
    e.mod_in = mod_in;
    e.hn = hn;
    e.gate_in = gate_in;
    e.att_s = att_s;
    e.o = o;
    e.r1 = r1;
    e.mod2 = mod2;
    e.inv2 = inv2;
    e.hn2 = hn2;
    e.gate_post = gate_post;
    e.g_pre = g_pre;
    e.up = up;
    e.prod = prod;
    e.down = down;
    keep->q_rot = q_kept;
    keep->k_rot = ps.k[layer];
    keep->v_all = ps.v[layer];
    keep->hn_p = ps.k[layer];  // marks the cache as present (the prefix's normed input is not read with a frozen prefix)
  }
}

bool Step::policy_tape_ready() const {
  if (blocks_ != 1 || prefix_grad_ || tower_backward_ || projector_backward_) return false;
  for (int64_t layer = 0; layer < kLayers; ++layer) {
    if (vlm_backward_[layer]) return false;
  }
  return true;
}

void Step::policy_allocate(int64_t B, PolicyState& ps, bool zero_keys) {
  text_len_ = config_.text_tokens;
  const int64_t P = prefix_len(), S = config_.suffix_len, HD = kHeadDim, K_A = P + S, K_P = key_pitch();
  ps = PolicyState{};
  ps.batch = B;
  ps.text_len = text_len_;
  ps.k.resize(kLayers);
  ps.v.resize(kLayers);
  for (int64_t layer = 0; layer < kLayers; ++layer) {  // the action rows read as zeros until an evaluation writes them (never attended by the prefix)
    ps.k[layer] = zero_keys ? zeros(DType::BF16, {B, K_A, HD}) : alloc(DType::BF16, {B, K_A, HD});
    ps.v[layer] = zero_keys ? zeros(DType::BF16, {B, K_A, HD}) : alloc(DType::BF16, {B, K_A, HD});
  }
  ps.mask_s = alloc(DType::U8, {B, S, K_P});
  ps.rope_cos = alloc(DType::BF16, {B, K_A, HD});
  ps.rope_sin = alloc(DType::BF16, {B, K_A, HD});
  ps.rope_cos_s = alloc(DType::BF16, {B, S, HD});
  ps.rope_sin_s = alloc(DType::BF16, {B, S, HD});
  ps.feature = alloc(DType::F32, {B, kVlmDim});
}

// A record: every layer's keys then values ([prefix + suffix, 256] bf16 each, the action rows as the last evaluation
// left them and rewritten by the next), the action tokens' mask, the two rotary tables.
int64_t Step::policy_record_bytes() const {
  const int64_t P = config_.cameras * kVisionTokens + config_.text_tokens, S = config_.suffix_len, HD = kHeadDim, K_A = P + S;
  int64_t K_P = K_A;  // key_pitch() at the full text layout
  if (aligned_key_pitch_) {
    K_P = (K_A + 7) / 8 * 8;
    if ((K_P & (K_P - 1)) == 0) K_P += 8;
  }
  const int64_t bytes = 2 * kLayers * K_A * HD * 2 + S * K_P + 2 * K_A * HD * 2;
  return (bytes + 63) / 64 * 64;
}

void Step::policy_export(const PolicyState& ps, void* records) const {
  const int64_t B = ps.batch, S = config_.suffix_len, HD = kHeadDim, K_A = ps.k.at(0).shape[1], K_P = ps.mask_s.shape[2];
  const int64_t pitch = policy_record_bytes(), kv = K_A * HD * 2;
  char* out = static_cast<char*>(records);
  int64_t at_byte = 0;
  for (int64_t layer = 0; layer < kLayers; ++layer) {
    kernels::copy_rows(out + at_byte, pitch, ps.k[layer].data, kv, kv, B);
    kernels::copy_rows(out + at_byte + kv, pitch, ps.v[layer].data, kv, kv, B);
    at_byte += 2 * kv;
  }
  kernels::copy_rows(out + at_byte, pitch, ps.mask_s.data, S * K_P, S * K_P, B);
  at_byte += S * K_P;
  kernels::copy_rows(out + at_byte, pitch, ps.rope_cos.data, kv, kv, B);
  kernels::copy_rows(out + at_byte + kv, pitch, ps.rope_sin.data, kv, kv, B);
}

void Step::policy_import(int64_t B, const void* records, PolicyState& ps, const int64_t* rows) {
  if (B <= 0) throw std::runtime_error("policy schedule: batch must be positive");
  policy_allocate(B, ps, false);  // every key and value row is a record's
  const int64_t P = prefix_len(), S = config_.suffix_len, HD = kHeadDim, K_A = P + S, K_P = key_pitch();
  const int64_t pitch = policy_record_bytes(), kv = K_A * HD * 2;
  const char* in = static_cast<const char*>(records);
  // a part of every record: of records 0 .. B - 1, or of the store's records rows[0 .. B - 1]
  const auto part = [&](const DTensor& dst, int64_t at_byte, int64_t nbytes) {
    if (rows) {
      kernels::gather_row_spans(dst.data, nbytes, in + at_byte, pitch, rows, B, nbytes);
    } else {
      kernels::copy_rows(dst.data, nbytes, in + at_byte, pitch, nbytes, B);
    }
  };
  int64_t at_byte = 0;
  for (int64_t layer = 0; layer < kLayers; ++layer) {
    part(ps.k[layer], at_byte, kv);
    part(ps.v[layer], at_byte + kv, kv);
    at_byte += 2 * kv;
  }
  part(ps.mask_s, at_byte, S * K_P);
  at_byte += S * K_P;
  part(ps.rope_cos, at_byte, kv);
  part(ps.rope_sin, at_byte + kv, kv);
  copy_tokens(ps.rope_cos_s, S, 0, ps.rope_cos, K_A, P, S, HD, B);
  copy_tokens(ps.rope_sin_s, S, 0, ps.rope_sin, K_A, P, S, HD, B);
}

void Step::policy_prefix(const StepInputs& in, PolicyState& ps) {
  if (f32_stream_) throw std::runtime_error("policy schedule: bf16 streams only");
  if (frames() != 1 || soft_len() != 0) throw std::runtime_error("policy schedule: the plain tower without a soft prompt");
  if (dynamic_text_) throw std::runtime_error("policy schedule: dynamic text changes a sample's layout with its batch; turn it off");
  const int64_t B = in.batch;
  if (B <= 0) throw std::runtime_error("policy schedule: batch must be positive");
  text_len_ = config_.text_tokens;
  const int64_t P = prefix_len(), S = config_.suffix_len, HD = kHeadDim, DV = kVlmDim, K_A = P + S, K_P = key_pitch();
  if (static_cast<int64_t>(in.lang_masks.size()) != B * config_.text_tokens) throw std::runtime_error("policy schedule: lang_masks must be [batch, text_tokens]");
  if (!in.image_masks.empty() && static_cast<int64_t>(in.image_masks.size()) != B * config_.cameras) {
    throw std::runtime_error("policy schedule: image_masks must be [batch, cameras]");
  }
  NvtxRange range("policy.prefix");
  blas_.set_samples(B);
  policy_allocate(B, ps);
  const size_t mark = arena_.mark();

  // The rows computed: every text column, or the columns up to the batch's last valid one (a sample's rows do not
  // depend on the batch's other rows under the invariant algorithms, and the columns behind hold padding in all).
  int64_t text_rows = config_.text_tokens;
  if (kPolicyValidTextRows && blas_.invariant()) {
    text_rows = 1;
    for (int64_t b = 0; b < B; ++b) {
      for (int64_t t = config_.text_tokens - 1; t >= text_rows; --t) {
        if (in.lang_masks[static_cast<size_t>(b * config_.text_tokens + t)]) {
          text_rows = t + 1;
          break;
        }
      }
    }
  }
  if (text_rows < config_.text_tokens) {
    const int64_t rows = P - config_.text_tokens + text_rows;
    text_rows = std::min(config_.text_tokens, text_rows + (rows + kPolicyRowMultiple - 1) / kPolicyRowMultiple * kPolicyRowMultiple - rows);
  }
  const bool cut = text_rows < config_.text_tokens;
  const int64_t R = P - config_.text_tokens + text_rows;
  if (std::getenv("FRT_TRAIN_POLICY_ROWS_LOG")) std::fprintf(stderr, "frt policy prefix: %lld of %lld rows\n", static_cast<long long>(R), static_cast<long long>(P));
  // The tower and the embeddings are queued first; the masks and rotary tables (the training step's, one suffix block,
  // split into the prefix rows and the action rows) are built on the host while the device runs them.
  DTensor mask_p = alloc(DType::U8, {B, R, K_P}), cos_p = alloc(DType::BF16, {B, R, HD}), sin_p = alloc(DType::BF16, {B, R, HD});
  DTensor valid_p = alloc(DType::U8, {B, R});  // the real prefix tokens (present cameras, valid text): the feature's mean runs over them
  StepState st;
  st.batch = B;
  st.text_len = text_rows;
  if (cut) {  // the kept columns of the host's ids
    DTensor ids = alloc(DType::I64, {B * text_rows});
    kernels::copy_rows(ids.data, text_rows * 8, in.lang_tokens.data, config_.text_tokens * 8, text_rows * 8, B);
    st.text_ids = ids;
  } else {
    st.text_ids = {in.lang_tokens.data, {B * text_len_}, DType::I64};  // every text column is kept: the host's ids as they are
  }
  text_len_ = text_rows;  // the embedding's layout: the rows computed
  DTensor prefix = embed_prefix(in, st, nullptr, nullptr, false, {}, {});
  text_len_ = config_.text_tokens;
  {
    const auto allowed = build_attention_allowed(in.lang_masks, B, config_, text_len_, 1, 0, in.image_masks);  // [B, K_A, K_A]
    const auto positions = build_position_ids(in.lang_masks, B, config_, text_len_, 1, 0, in.image_masks);     // [B, K_A]
    std::vector<uint8_t> host_p(static_cast<size_t>(B * R * K_P), 0), host_s(static_cast<size_t>(B * S * K_P), 0);
    std::vector<uint8_t> host_valid(static_cast<size_t>(B * R), 0);
    for (int64_t b = 0; b < B; ++b) {
      const uint8_t* rows = allowed.data() + b * K_A * K_A;
      for (int64_t q = 0; q < R; ++q) host_valid[static_cast<size_t>(b * R + q)] = rows[q * K_A + q];  // a real token attends itself
      for (int64_t q = 0; q < R; ++q) std::copy_n(rows + q * K_A, K_A, host_p.data() + (b * R + q) * K_P);
      for (int64_t q = 0; q < S; ++q) std::copy_n(rows + (P + q) * K_A, K_A, host_s.data() + (b * S + q) * K_P);
    }
    // a token's table row depends on its position alone: one row per position, computed once, gathered per sample
    if (static_cast<int64_t>(policy_rope_cos_.size()) < K_A * HD) {
      std::vector<int64_t> every(K_A);
      std::iota(every.begin(), every.end(), int64_t{0});
      policy_rope_cos_.assign(static_cast<size_t>(K_A * HD), 0);
      policy_rope_sin_.assign(static_cast<size_t>(K_A * HD), 0);
      fill_rope_tables(every, 1, K_A, 0, K_A, policy_rope_cos_.data(), policy_rope_sin_.data());
    }
    std::vector<uint16_t> cos_host(static_cast<size_t>(B * K_A * HD)), sin_host(cos_host.size());  // [B, prefix + suffix, HD]
    for (int64_t b = 0; b < B; ++b) {
      for (int64_t t = 0; t < K_A; ++t) {
        const int64_t pos = positions[b * K_A + t];
        if (pos < 0 || pos >= K_A) throw std::runtime_error("policy schedule: position id outside the table");
        std::copy_n(policy_rope_cos_.data() + pos * HD, HD, cos_host.data() + (b * K_A + t) * HD);
        std::copy_n(policy_rope_sin_.data() + pos * HD, HD, sin_host.data() + (b * K_A + t) * HD);
      }
    }
    copy_host_to_device(mask_p.data, host_p.data(), host_p.size());
    copy_host_to_device(valid_p.data, host_valid.data(), host_valid.size());
    copy_host_to_device(ps.mask_s.data, host_s.data(), host_s.size());
    copy_host_to_device(ps.rope_cos.data, cos_host.data(), cos_host.size() * 2);
    copy_host_to_device(ps.rope_sin.data, sin_host.data(), sin_host.size() * 2);
    // the prefix rows and the action rows of the tables, each contiguous for its half's kernels
    copy_tokens(cos_p, R, 0, ps.rope_cos, K_A, 0, R, HD, B);
    copy_tokens(sin_p, R, 0, ps.rope_sin, K_A, 0, R, HD, B);
    copy_tokens(ps.rope_cos_s, S, 0, ps.rope_cos, K_A, P, S, HD, B);
    copy_tokens(ps.rope_sin_s, S, 0, ps.rope_sin, K_A, P, S, HD, B);
  }
  DTensor other = alloc(DType::BF16, {B, R, DV});
  // The layers' linears are declared at the whole layout's rows per sample: the algorithms pinned for it, whatever
  // rows this batch computes (a sample's bits must not follow the batch's longest prompt).
  const Blas::UnitScope whole_layout(blas_, P);
  for (int64_t layer = 0; layer < kLayers; ++layer) {
    NvtxRange layer_range("policy.vlm." + std::to_string(layer));
    const size_t layer_mark = arena_.mark();
    if (layer == kLayers - 1) {  // the last hidden state of the prefix: its mean over the real tokens, for a value function
      kernels::masked_mean_tokens_bf16(u16(prefix), valid_p.as<uint8_t>(), f32(ps.feature), B, R, DV);
      ps.has_feature = true;
    }
    // with columns cut, the rows without a token (a sample's padding before the batch's last column, an absent camera)
    // leave zeros in the keys and values, so that a record is its sample's alone
    policy_vlm_layer(prefix, other, layer, mask_p, cos_p, sin_p, ps, cut ? &valid_p : nullptr);
    arena_.release(layer_mark);
    std::swap(prefix, other);
  }
  arena_.release(mark);
}

DType Step::policy_time_dtype() const { return compute_dtype("model.time_mlp_in"); }

void Step::policy_time_embedding(const std::vector<float>& times, void* dst) const {
  if (policy_time_dtype() == DType::F32) {
    const auto host = sinusoid_f32(times);
    copy_host_to_device(dst, host.data(), host.size() * sizeof(float));
  } else {
    const auto host = sinusoid_bf16(times);
    copy_host_to_device(dst, host.data(), host.size() * sizeof(uint16_t));
  }
}

void Step::policy_velocity(PolicyState& ps, const DTensor& x, const std::vector<float>& times, const DTensor& v, StepState* tape) {
  const int64_t B = ps.batch;
  if (static_cast<int64_t>(times.size()) != B) throw std::runtime_error("policy schedule: one time per sample");
  const size_t mark = arena_.mark();
  DTensor time_embedding = alloc(policy_time_dtype(), {B, kExpertDim});
  policy_time_embedding(times, time_embedding.data);
  policy_velocity(ps, x, time_embedding, v, tape);
  if (!tape) arena_.release(mark);  // a taped evaluation is freed by the caller's mark
}

void Step::policy_velocity(PolicyState& ps, const DTensor& x, const DTensor& time_embedding, const DTensor& v, StepState* tape) {
  const int64_t B = ps.batch, S = config_.suffix_len, DE = kExpertDim, DV = kVlmDim;
  if (B <= 0 || ps.k.size() != static_cast<size_t>(kLayers)) throw std::runtime_error("policy schedule: no prefix (policy_prefix first)");
  if (time_embedding.dtype != policy_time_dtype() || time_embedding.numel() != B * DE) {
    throw std::runtime_error("policy schedule: the time embedding must be [batch, expert dim] in the time MLP's dtype");
  }
  if (x.shape.size() != 3 || x.shape[0] != B || x.shape[1] != S) throw std::runtime_error("policy schedule: x must be [batch, suffix_len, action_dim]");
  const int64_t A = x.shape[2];
  if (v.dtype != DType::F32 || v.numel() != B * S * A) throw std::runtime_error("policy schedule: v must be f32 [batch, suffix_len, action_dim]");
  if (tape && !policy_tape_ready()) {
    throw std::runtime_error("policy schedule: a taped evaluation needs every prefix parameter frozen (the action expert, or adapters over it, train)");
  }
  text_len_ = ps.text_len;
  const int64_t P = prefix_len();
  NvtxRange range("policy.velocity");
  blas_.set_samples(B);
  const size_t mark = arena_.mark();
  // the time MLP and the action projection: the training forward's calls and cast points
  const DTensor x_in = as_dtype(x, compute_dtype("model.action_in_proj"));
  DTensor suffix = as_dtype(linear(x_in, "model.action_in_proj", true, DE), DType::BF16);
  DTensor h1 = linear(time_embedding, "model.time_mlp_in", true, DE);
  silu(h1, h1);
  DTensor condition = linear(h1, "model.time_mlp_out", true, DE);
  silu(condition, condition);
  const DTensor dense_condition = as_dtype(condition, compute_dtype(kExpertNorm));
  std::shared_ptr<SavedActivations> saved;
  if (tape) {
    *tape = StepState{};
    tape->batch = B;
    tape->text_len = ps.text_len;
    tape->prepared = true;
    tape->tables_uploaded = true;
    tape->x = {x_in};
    tape->time_embedding = {time_embedding};
    tape->conditions = {condition};
    tape->dense_conditions = {dense_condition};
    tape->mask_s = ps.mask_s;
    tape->rope_cos = ps.rope_cos;
    tape->rope_sin = ps.rope_sin;
    saved = std::make_shared<SavedActivations>();
    saved->siglip.resize(kVisionLayers);
    saved->joint.resize(kLayers);
    tape->saved = saved;
  }
  DTensor other = tape ? DTensor{} : alloc(DType::BF16, {B, S, DE});
  for (int64_t layer = 0; layer < kLayers; ++layer) {
    if (tape) {  // every layer's input and internals stay
      DTensor out = alloc(DType::BF16, {B, S, DE});
      tape->joint_prefix_inputs.push_back(DTensor{nullptr, {B, P, DV}, DType::BF16});  // shape and dtype only: a frozen prefix is not walked
      tape->joint_suffix_inputs.push_back(suffix);
      policy_expert_layer(suffix, out, layer, dense_condition, ps, &saved->joint[layer]);
      suffix = out;
      continue;
    }
    const size_t layer_mark = arena_.mark();
    policy_expert_layer(suffix, other, layer, dense_condition, ps);
    arena_.release(layer_mark);
    std::swap(suffix, other);
  }
  // final adaptive norm and the action head (in its weights' dtype), the velocity out in fp32
  DTensor modulation = linear(dense_condition, kExpertNorm, true, 3 * DE);
  DTensor normed = alloc(DType::BF16, {B, S, DE}), gate = alloc(DType::BF16, {B, DE});
  kernels::ada_rms_norm_bf16(u16(suffix), modulation, u16(normed), u16(gate), kEps, B, S, DE);
  const DType head_dtype = compute_dtype("model.action_out_proj");
  DTensor pi = alloc(head_dtype, {B, S, A});
  linear_into(as_dtype(normed, head_dtype), "model.action_out_proj", true, pi);
  if (head_dtype == DType::F32) {
    kernels::copy_rows(v.data, static_cast<int64_t>(pi.nbytes()), pi.data, static_cast<int64_t>(pi.nbytes()), static_cast<int64_t>(pi.nbytes()), 1);
  } else {
    kernels::cast_bf16_to_f32(u16(pi), f32(v), pi.numel());
  }
  if (tape) {
    tape->suffix_final = suffix;
    tape->final_modulation = {modulation};
    tape->final_normed = {normed};
    tape->pi = {pi};
    return;  // the caller's mark frees the tape
  }
  arena_.release(mark);
}

bool Step::policy_fused() const {
  return policy_fused_ && kernels::policy_fused_fits(1, kExpertDim, kHeadDim) && compute_dtype(layer_name(kExpert, 0, "input_layernorm.dense")) ==
                                                                                      compute_dtype(kExpertNorm);
}

bool Step::policy_hoists() const { return blas_.invariant(); }

PolicyConditions Step::policy_conditions(const DTensor& time_embedding, int steps, int64_t batch) {
  const int64_t DE = kExpertDim, rows = static_cast<int64_t>(steps) * batch;
  if (steps <= 0 || batch <= 0 || time_embedding.dtype != policy_time_dtype() || time_embedding.numel() != rows * DE) {
    throw std::runtime_error("policy schedule: the time embeddings must be [steps * batch, expert dim] in the time MLP's dtype");
  }
  NvtxRange range("policy.conditions");
  // one row per sample whatever the number of evaluations: every linear here runs the algorithm of its per-evaluation call
  Blas::SampleScope scope(blas_, rows);
  const DTensor te{time_embedding.data, {rows, DE}, time_embedding.dtype};
  DTensor h1 = linear(te, "model.time_mlp_in", true, DE);
  silu(h1, h1);
  DTensor condition = linear(h1, "model.time_mlp_out", true, DE);
  silu(condition, condition);
  const DTensor dense_condition = as_dtype(condition, compute_dtype(kExpertNorm));
  PolicyConditions c;
  c.batch = batch;
  c.steps = steps;
  c.modulation.reserve(2 * kLayers + 1);
  for (int64_t layer = 0; layer < kLayers; ++layer) {
    c.modulation.push_back(linear(dense_condition, layer_name(kExpert, layer, "input_layernorm.dense"), true, 3 * DE));
    c.modulation.push_back(linear(dense_condition, layer_name(kExpert, layer, "post_attention_layernorm.dense"), true, 3 * DE));
  }
  c.modulation.push_back(linear(dense_condition, kExpertNorm, true, 3 * DE));
  return c;
}

void Step::policy_velocity(PolicyState& ps, const DTensor& x, const PolicyConditions& conditions, int step, const DTensor& v) {
  const int64_t B = ps.batch, S = config_.suffix_len, DE = kExpertDim, H = kHeads, HD = kHeadDim, DV = kVlmDim;
  if (B <= 0 || ps.k.size() != static_cast<size_t>(kLayers)) throw std::runtime_error("policy schedule: no prefix (policy_prefix first)");
  if (conditions.batch != B || step < 0 || step >= conditions.steps || conditions.modulation.size() != static_cast<size_t>(2 * kLayers + 1)) {
    throw std::runtime_error("policy schedule: the conditions are not this rollout's");
  }
  if (x.shape.size() != 3 || x.shape[0] != B || x.shape[1] != S) throw std::runtime_error("policy schedule: x must be [batch, suffix_len, action_dim]");
  const int64_t A = x.shape[2];
  if (v.dtype != DType::F32 || v.numel() != B * S * A) throw std::runtime_error("policy schedule: v must be f32 [batch, suffix_len, action_dim]");
  if (!kernels::policy_fused_fits(B * S, DE, HD)) throw std::runtime_error("policy schedule: the fused evaluation does not take this layout");
  text_len_ = ps.text_len;
  const int64_t P = prefix_len(), K_A = P + S, K_P = key_pitch(), K_P32 = probs_pitch(K_P);
  NvtxRange range("policy.velocity");
  blas_.set_samples(B);
  const size_t mark = arena_.mark();
  // this evaluation's rows of a modulation
  const auto modulation = [&](size_t i) {
    const DTensor& all = conditions.modulation[i];
    return DTensor{static_cast<char*>(all.data) + static_cast<size_t>(step) * static_cast<size_t>(B * 3 * DE) * dtype_size(all.dtype), {B, 3 * DE},
                   all.dtype};
  };
  const DTensor x_in = as_dtype(x, compute_dtype("model.action_in_proj"));
  const DTensor embedded = as_dtype(linear(x_in, "model.action_in_proj", true, DE), DType::BF16);
  // the residual stream between two sublayers is never materialized by a launch of its own: a sublayer's output `y`
  // waits with the stream it adds to (`base`) and its gate for the next norm's launch, which writes the sum
  DTensor stream = alloc(DType::BF16, {B, S, DE}), r1 = alloc(DType::BF16, {B, S, DE}), down = alloc(DType::BF16, {B, S, DE});
  DTensor hn = alloc(DType::BF16, {B, S, DE}), att_s = alloc(DType::BF16, {B, S, DV});
  const DType logits_dtype = fp32_attention_logits_ ? DType::F32 : DType::BF16;
  const float att_scale = 1.0f / std::sqrt(static_cast<float>(HD));
  for (int64_t layer = 0; layer < kLayers; ++layer) {
    const size_t layer_mark = arena_.mark();
    const DTensor mod_in = modulation(static_cast<size_t>(2 * layer)), mod_post = modulation(static_cast<size_t>(2 * layer + 1));
    const uint16_t* in = u16(embedded);
    if (layer > 0) {  // the layer's input = the previous layer's r1 + its MLP output, gated by its post-attention modulation
      const DTensor gate_mod = modulation(static_cast<size_t>(2 * layer - 1));
      kernels::policy_ada_norm_bf16(u16(r1), u16(down), &gate_mod, u16(stream), mod_in, u16(hn), kEps, B, S, DE);
      in = u16(stream);
    } else {
      kernels::policy_ada_norm_bf16(in, nullptr, nullptr, nullptr, mod_in, u16(hn), kEps, B, S, DE);
    }
    {
      DTensor q = linear(hn, layer_name(kExpert, layer, "self_attn.q_proj"), false, H * HD);
      DTensor k = linear(hn, layer_name(kExpert, layer, "self_attn.k_proj"), false, HD);
      DTensor val = linear(hn, layer_name(kExpert, layer, "self_attn.v_proj"), false, HD);
      DTensor q_rot = alloc(DType::BF16, {B, S, H, HD});
      kernels::policy_rope_keys_bf16(u16(q), u16(k), u16(val), u16(ps.rope_cos_s), u16(ps.rope_sin_s), u16(q_rot), u16(ps.k[layer]), u16(ps.v[layer]), B,
                                     S, H, HD, K_A, P);
      DTensor logits = alloc(logits_dtype, {B, S * H, K_P}), probs = alloc(DType::BF16, {B, S * H, K_P});
      blas_.matmul(DType::BF16, logits_dtype, false, q_rot.data, S * H, HD, HD, S * H * HD, true, ps.k[layer].data, K_A, HD, HD, K_A * HD, logits.data,
                   K_P, S * H * K_P, B);
      joint_softmax(logits, ps.mask_s.as<uint8_t>(), probs, DTensor{}, att_scale, B, S, H, K_A, K_P, K_P32);
      blas_.matmul(DType::BF16, false, probs.data, S * H, K_A, K_P, S * H * K_P, false, ps.v[layer].data, K_A, HD, HD, K_A * HD, att_s.data, HD,
                   S * H * HD, B);
    }
    DTensor o = linear(att_s, layer_name(kExpert, layer, "self_attn.o_proj"), false, DE);
    DTensor hn2 = alloc(DType::BF16, {B, S, DE});
    kernels::policy_ada_norm_bf16(in, u16(o), &mod_in, u16(r1), mod_post, u16(hn2), kEps, B, S, DE);
    DTensor g_pre = linear(hn2, layer_name(kExpert, layer, "mlp.gate_proj"), false, kExpertMlp);
    DTensor up = linear(hn2, layer_name(kExpert, layer, "mlp.up_proj"), false, kExpertMlp);
    DTensor prod = alloc(DType::BF16, g_pre.shape);
    kernels::geglu_bf16(u16(g_pre), u16(up), u16(prod), prod.numel());
    linear_into(prod, layer_name(kExpert, layer, "mlp.down_proj"), false, down);
    arena_.release(layer_mark);
  }
  // the last layer's output and the final adaptive norm in one launch; the action head (in its weights' dtype), v in fp32
  const DTensor gate_mod = modulation(static_cast<size_t>(2 * kLayers - 1));
  kernels::policy_ada_norm_bf16(u16(r1), u16(down), &gate_mod, u16(stream), modulation(static_cast<size_t>(2 * kLayers)), u16(hn), kEps, B, S, DE);
  const DType head_dtype = compute_dtype("model.action_out_proj");
  DTensor pi = alloc(head_dtype, {B, S, A});
  linear_into(as_dtype(hn, head_dtype), "model.action_out_proj", true, pi);
  if (head_dtype == DType::F32) {
    kernels::copy_rows(v.data, static_cast<int64_t>(pi.nbytes()), pi.data, static_cast<int64_t>(pi.nbytes()), static_cast<int64_t>(pi.nbytes()), 1);
  } else {
    kernels::cast_bf16_to_f32(u16(pi), f32(v), pi.numel());
  }
  arena_.release(mark);
}

}  // namespace pi05
}  // namespace flashrt_train
