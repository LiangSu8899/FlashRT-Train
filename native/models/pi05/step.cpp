#include "models/pi05/step.h"

#include "models/pi05/step_internal.h"

#include <cstdio>

namespace flashrt_train {
namespace pi05 {

using namespace arch;
using namespace internal;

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

  // The ordered time path is defined over fp32 parameters. A precision profile that keeps the adaptive norms' dense
  // layers in bf16 (openpi_jax, the JAX host's arithmetic) has no inference pipeline to align with: the bundle's
  // default yields to the profile (one line on stderr), and asking for the ordered path explicitly is refused.
  if (time_path_ordered_ && compute_dtype(layer_name(kExpert, 0, "input_layernorm.dense")) != DType::F32) {
    if (std::getenv("FRT_TRAIN_TIME_PATH")) {
      throw std::runtime_error("pi05 step: FRT_TRAIN_TIME_PATH=ordered needs the time path's parameters in fp32; this profile keeps the adaptive "
                               "norms' dense layers in bf16");
    }
    std::fprintf(stderr, "pi05 step: the profile keeps the adaptive norms' dense layers in bf16: the time path is the library's\n");
    time_path_ordered_ = false;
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
  plan.joint_logits.assign(kLayers, false);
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
  for (int64_t n : {B * P * 4, B * P * DV * 2, B * J * H * HD * 2, B * J * HD * 2, B * J * HD * 2, B * J * DV * 2}) core += arena_bytes(n);
  // The attention logits: part of the core, or an item of their own taken last (kept_logits_last_setting), sized as
  // joint_layer allocates them; the stated attention keeps none.
  const bool logits_last = kept_logits_last_setting();
  size_t logits = 0;
  if (!logits_last) {
    for (int64_t n : {B * K_A * H * K_A * logits_elem, B * S * H * K_A * logits_elem}) core += arena_bytes(n);
  } else if (!attention_stated_) {
    const int64_t K_P = key_pitch();
    logits = arena_bytes(B * K_A * H * K_P * logits_elem) + (blocks_ == 2 ? arena_bytes(B * S * H * K_P * logits_elem) : 0);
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

  // Greedy by recompute time saved per byte (B=16 profile: joint cores ~14-21 ms/GB, VLM MLP ~9, SigLIP ~7); the
  // attention logits, one product from the kept q and k, last when they are an item of their own.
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
  for (int64_t l = 0; l < kLayers; ++l) plan.joint_logits[l] = plan.joint_core[l] && (!logits_last || (logits > 0 && take(logits)));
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
bool Step::default_backward_keys_padded() { return backward_keys_padded_setting(); }
bool Step::default_rope_phase_f64() { return rope_phase_f64_setting(); }
bool Step::default_geglu_logistic() { return geglu_logistic_setting(); }
bool Step::default_gated_residual_one_rounding() { return gated_residual_one_rounding_setting(); }
bool Step::default_bias_after_rounding() { return bias_after_rounding_setting(); }
bool Step::default_action_in_rounded() { return action_in_rounded_setting(); }
bool Step::default_layer_norm_tree() { return layer_norm_tree_setting(); }
bool Step::default_rms_norm_tree() { return rms_norm_tree_setting(); }
bool Step::default_ada_norm_tree() { return ada_norm_tree_setting(); }
bool Step::default_patch_embed_bf16() { return patch_embed_bf16_setting(); }
bool Step::default_time_path_ordered() { return time_path_ordered_setting(); }
bool Step::default_action_tail_ordered() { return action_tail_ordered_setting(); }
bool Step::default_joint_attention_stated() { return joint_attention_stated_setting(); }

void Step::attention_stated(const void* q, const void* k, const void* v, void* out, const DTensor& counts, int64_t batch, int64_t rows, int64_t q_group,
                            int64_t kv_group, const DTensor* p32, const DTensor* probs, int64_t tail, int64_t dst_rows, int64_t dst_row0,
                            const DTensor* rank) {
  if (!counts.data) throw std::runtime_error("the stated attention needs the samples' key counts");
  const float scale = 1.0f / std::sqrt(static_cast<float>(kHeadDim));
  const int32_t* n = counts.as<int32_t>();
  if (!p32) {
    kernels::attention_stated_bf16(static_cast<const uint16_t*>(q), static_cast<const uint16_t*>(k), static_cast<const uint16_t*>(v),
                                   static_cast<uint16_t*>(out), n, nullptr, nullptr, nullptr, 0, scale, batch, 1, rows, kHeadDim, q_group, kv_group);
    return;
  }
  // the kernel's weights and their sums, then the probabilities over the step's key columns. w is not zeroed: the
  // kernel writes every key below a sample's count (its segments' columns), and the probabilities read no other
  const size_t mark = arena_.mark();
  const int64_t K_P = key_pitch(), K_P32 = probs_pitch(K_P);
  DTensor w = alloc(DType::BF16, {batch, rows, K_P}), l = alloc(DType::F32, {batch, rows});
  kernels::attention_stated_bf16(static_cast<const uint16_t*>(q), static_cast<const uint16_t*>(k), static_cast<const uint16_t*>(v),
                                 static_cast<uint16_t*>(out), n, u16(w), f32(l), nullptr, K_P, scale, batch, 1, rows, kHeadDim, q_group, kv_group);
  if (!rank || !rank->data || rank->numel() != batch * prefix_len()) throw std::runtime_error("the stated attention's probabilities need the key ranks");
  kernels::attention_probs_by_rank(u16(w), f32(l), n, rank->as<int32_t>(), f32(*p32), probs ? u16(*probs) : nullptr, batch, rows, K_P, K_P32, K_P, tail,
                                   prefix_len(), dst_rows > 0 ? dst_rows : rows, dst_row0);
  arena_.release(mark);
}

void Step::joint_attention_stated(const StepState& st, const DTensor& q_rot, const DTensor& k_rot, const DTensor& v_all, const DTensor& out, int group,
                                  const DTensor* p32, const DTensor* probs, int64_t dst_rows, int64_t dst_row0) {
  const int64_t B = st.batch, P = prefix_len(), S = config_.suffix_len, K_A = P + S, H = kHeads, HD = kHeadDim, DV = kVlmDim;
  const int64_t J = q_rot.numel() / (B * H * HD), q_stride = J * H * HD;
  // the group's keys compact: a sample's valid prefix rows in their order, the block's own rows right behind them
  const int64_t row0 = group == 0 ? 0 : group == 1 ? P : K_A;
  const size_t mark = arena_.mark();
  DTensor kc = alloc(DType::BF16, {B, K_A, HD}), vc = alloc(DType::BF16, {B, K_A, HD});
  for (const auto& [dst, src] : {std::pair<const DTensor*, const DTensor*>{&kc, &k_rot}, {&vc, &v_all}}) {
    kernels::gather_rows_index(dst->data, K_A, src->data, J, st.key_index.as<int32_t>(), P, st.key_count.as<int32_t>(), P, HD * 2, B);
    if (group > 0) kernels::copy_rows_at(dst->data, K_A, at(*src, row0 * HD), J, st.key_count.as<int32_t>(), S, HD * 2, B);
  }
  if (group == 0) {
    attention_stated(q_rot.data, kc.data, vc.data, out.data, st.key_count, B, P * H, q_stride, K_A * HD, p32, probs, 0, dst_rows, dst_row0, &st.key_rank);
  } else {
    attention_stated(at(q_rot, row0 * H * HD), kc.data, vc.data, at(out, row0 * DV), st.key_count_s, B, S * H, q_stride, K_A * HD, p32, probs, S,
                     dst_rows, dst_row0, &st.key_rank);
  }
  arena_.release(mark);
}

void Step::linear_ordered_into(const DTensor& x, const std::string& prefix, bool has_bias, const DTensor& y, int lanes) {
  const auto& w = weights_.get(prefix + ".weight");
  const int64_t out_features = w.shape[0], in_features = w.shape[1];
  if (compute_dtype(prefix) != DType::F32 || y.dtype != DType::F32 || (has_bias && weights_.get(prefix + ".bias").dtype != DType::F32)) {
    throw std::runtime_error("the ordered linear computes in fp32 over fp32 parameters: " + prefix);
  }
  if (y.shape.back() != out_features || x.shape.back() != in_features || y.numel() / out_features != x.numel() / in_features) {
    throw std::runtime_error("linear shape mismatch at " + prefix + ": weight " + shape_str(w.shape) + " input " + shape_str(x.shape) + " output " +
                             shape_str(y.shape));
  }
  kernels::linear_ordered_f32(x, static_cast<const float*>(operand_ptr(prefix + ".weight")),
                              has_bias ? static_cast<const float*>(operand_ptr(prefix + ".bias")) : nullptr, f32(y), x.numel() / in_features,
                              in_features, out_features, lanes);
  if (const Lora* l = lora(w.name)) lora_forward(as_dtype(x, DType::F32), *l, y);
}

DTensor Step::linear_ordered(const DTensor& x, const std::string& prefix, bool has_bias, int64_t out_features, int lanes) {
  std::vector<int64_t> shape = x.shape;
  shape.back() = out_features;
  DTensor y = alloc(DType::F32, shape);
  linear_ordered_into(x, prefix, has_bias, y, lanes);
  return y;
}

DTensor Step::time_linear(const DTensor& x, const std::string& prefix, int64_t out_features) {
  return time_path_ordered_ ? linear_ordered(x, prefix, true, out_features, kOrderedLanes) : linear(x, prefix, true, out_features);
}

std::vector<DTensor> Step::time_linears(const DTensor& x, const std::vector<std::string>& prefixes, int64_t out_features) {
  std::vector<DTensor> out;
  const int64_t in_features = x.shape.back(), rows = x.numel() / in_features;
  if (!time_path_ordered_ || !kernels::linear_ordered_list_fits(in_features, static_cast<int>(prefixes.size()))) {
    for (const auto& p : prefixes) out.push_back(time_linear(x, p, out_features));
    return out;
  }
  std::vector<const float*> w, b;
  std::vector<float*> o;
  for (const auto& p : prefixes) {
    const auto& wt = weights_.get(p + ".weight");
    if (compute_dtype(p) != DType::F32 || wt.shape[0] != out_features || wt.shape[1] != in_features || weights_.get(p + ".bias").dtype != DType::F32) {
      throw std::runtime_error("the ordered linear computes in fp32 over fp32 parameters: " + p);
    }
    std::vector<int64_t> shape = x.shape;
    shape.back() = out_features;
    out.push_back(alloc(DType::F32, shape));
    w.push_back(static_cast<const float*>(operand_ptr(p + ".weight")));
    b.push_back(static_cast<const float*>(operand_ptr(p + ".bias")));
    o.push_back(f32(out.back()));
  }
  kernels::linear_ordered_list_f32(x, w.data(), b.data(), o.data(), static_cast<int>(prefixes.size()), rows, in_features, out_features);
  for (size_t i = 0; i < prefixes.size(); ++i)  // each layer's adapter joins its own output, as linear_ordered_into adds it
    if (const Lora* l = lora(weights_.get(prefixes[i] + ".weight").name)) lora_forward(as_dtype(x, DType::F32), *l, out[i]);
  return out;
}

std::vector<std::string> Step::modulation_prefixes() const {
  std::vector<std::string> p;
  for (int64_t layer = 0; layer < kLayers; ++layer) {
    p.push_back(layer_name(kExpert, layer, "input_layernorm.dense"));
    p.push_back(layer_name(kExpert, layer, "post_attention_layernorm.dense"));
  }
  p.push_back(kExpertNorm);
  return p;
}

void Step::action_head(const DTensor& normed, const DTensor& pi) {
  const std::string prefix = "model.action_out_proj";
  if (action_tail_ordered_) {
    linear_ordered_into(normed, prefix, true, pi, kOrderedLanes);
  } else {
    linear_into(as_dtype(normed, compute_dtype(prefix)), prefix, true, pi);
  }
}

void Step::layer_norm_rows(const uint16_t* x, const uint16_t* weight, const uint16_t* bias, uint16_t* out, float* mean, float* inv, float eps,
                           int64_t rows, int64_t dim) {
  if (layer_norm_tree_) {
    kernels::row_mean_inv_std_tree(x, mean, inv, eps, rows, dim);
    kernels::layer_norm_fma_from_stats_bf16(x, mean, inv, weight, bias, out, rows, dim);
  } else {
    kernels::layer_norm_rows_bf16(x, weight, bias, out, mean, inv, eps, rows, dim);
  }
}

void Step::rms_norm_rows(const uint16_t* x, const DTensor& weight, uint16_t* out, float* inv, float eps, int64_t rows, int64_t dim) {
  if (rms_norm_tree_) {  // the apply x * inv * (1 + w) is the same product either way
    kernels::row_inv_rms_tree(x, inv, eps, rows, dim);
    kernels::rms_norm_from_inv_bf16(x, inv, weight, out, rows, dim);
  } else {
    kernels::rms_norm_rows_bf16(x, weight, out, inv, eps, rows, dim);
  }
}

void Step::row_inv_rms_expert(const uint16_t* x, float* inv, int64_t rows, int64_t dim, bool after_projection) {
  if (ada_norm_tree_) {
    kernels::row_inv_rms_tree(x, inv, kEps, rows, dim, after_projection ? 4 : 2);
  } else {
    kernels::row_inv_rms(x, inv, kEps, rows, dim);
  }
}

void Step::ada_norm_rows(const uint16_t* x, float* inv, const DTensor& modulation, uint16_t* out, uint16_t* gate_out, int64_t batch, int64_t len,
                         int64_t dim, bool after_projection) {
  row_inv_rms_expert(x, inv, batch * len, dim, after_projection);
  if (ada_norm_tree_) {
    kernels::ada_rms_norm_fma_from_inv_bf16(x, inv, modulation, out, gate_out, batch, len, dim);
  } else {
    kernels::ada_rms_norm_from_inv_bf16(x, inv, modulation, out, gate_out, batch, len, dim);
  }
}

DTensor Step::action_operand(const DTensor& x) {
  const DType cd = compute_dtype("model.action_in_proj");
  if (!action_in_rounded_ || cd != DType::F32 || x.dtype != DType::F32) return as_dtype(x, cd);
  return as_dtype(as_dtype(x, DType::BF16), DType::F32);
}

DTensor Step::action_in(const DTensor& x) {
  const std::string prefix = "model.action_in_proj";
  if (!action_in_rounded_) return as_dtype(linear(x, prefix, true, kExpertDim), DType::BF16);
  if (compute_dtype(prefix) == DType::BF16) {  // the product alone, rounded to bf16; then the bf16 bias, rounded again
    DTensor y = linear(x, prefix, false, kExpertDim);
    kernels::add_broadcast_rows_bf16(u16(y), bias_bf16(prefix), u16(y), y.numel() / kExpertDim, 1, kExpertDim);
    return y;
  }
  // An fp32 layer: the operand rounded to bf16 (action_operand), the product alone as one chain over the fp32 weights
  // in the columns' order, rounded to bf16; then the bias in fp32, rounded to bf16 again.
  DTensor y = as_dtype(linear_ordered(as_dtype(x, DType::BF16), prefix, false, kExpertDim, 1), DType::BF16);
  const int64_t rows = y.numel() / kExpertDim;
  DTensor sum = alloc(DType::F32, y.shape);
  kernels::add_broadcast_rows_bf16_f32(u16(y), static_cast<const float*>(operand_ptr(prefix + ".bias")), f32(sum), rows, 1, kExpertDim);
  return as_dtype(sum, DType::BF16);
}

const uint16_t* Step::bias_bf16(const std::string& prefix) const {
  if (compute_dtype(prefix) != DType::BF16 || weights_.get(prefix + ".bias").dtype != DType::BF16) {
    throw std::runtime_error("a bias added after the product's rounding needs a bf16 linear with a bf16 bias: " + prefix);
  }
  return static_cast<const uint16_t*>(operand_ptr(prefix + ".bias"));
}

DTensor Step::linear_bias(const DTensor& x, const std::string& prefix, int64_t out_features, bool bias_late) {
  if (!bias_late) return linear(x, prefix, true, out_features);
  DTensor y = linear(x, prefix, false, out_features);
  kernels::add_broadcast_rows_bf16(u16(y), bias_bf16(prefix), u16(y), y.numel() / out_features, 1, out_features);
  return y;
}

void Step::gated_residual(const uint16_t* x, const uint16_t* y, const uint16_t* gate, uint16_t* out, int64_t batch, int64_t len, int64_t dim) {
  if (gated_residual_one_rounding_) {
    kernels::gated_residual_fma_bf16(x, y, gate, out, batch, len, dim);
  } else {
    kernels::gated_residual_bf16(x, y, gate, out, batch, len, dim);
  }
}

void Step::geglu(const uint16_t* gate, const uint16_t* up, uint16_t* out, int64_t n) {
  if (geglu_logistic_) {
    kernels::geglu_logistic_bf16(gate, up, out, n);
  } else {
    kernels::geglu_bf16(gate, up, out, n);
  }
}

void Step::geglu_rows(const uint16_t* gate, const uint16_t* up, int64_t in_stride, uint16_t* out, int64_t out_stride, int64_t rows, int64_t width) {
  if (geglu_logistic_) {
    kernels::geglu_logistic_rows_bf16(gate, up, in_stride, out, out_stride, rows, width);
  } else {
    kernels::geglu_rows_bf16(gate, up, in_stride, out, out_stride, rows, width);
  }
}

void Step::geglu_backward(const uint16_t* gate, const uint16_t* up, const uint16_t* grad_out, uint16_t* grad_up, uint16_t* grad_gate, int64_t n) {
  if (geglu_logistic_) {
    kernels::geglu_logistic_backward_bf16(gate, up, grad_out, grad_up, grad_gate, n);
  } else {
    kernels::geglu_backward_bf16(gate, up, grad_out, grad_up, grad_gate, n);
  }
}

void Step::geglu_backward_with_product_rows(const uint16_t* gate, const uint16_t* up, int64_t in_stride, const uint16_t* grad_out, int64_t grad_out_stride,
                                            uint16_t* prod, int64_t prod_stride, uint16_t* grad_up, uint16_t* grad_gate, int64_t grad_stride, int64_t rows,
                                            int64_t width) {
  if (geglu_logistic_) {
    kernels::geglu_logistic_backward_with_product_rows_bf16(gate, up, in_stride, grad_out, grad_out_stride, prod, prod_stride, grad_up, grad_gate,
                                                            grad_stride, rows, width);
  } else {
    kernels::geglu_backward_with_product_rows_bf16(gate, up, in_stride, grad_out, grad_out_stride, prod, prod_stride, grad_up, grad_gate, grad_stride,
                                                   rows, width);
  }
}

void Step::geglu_backward_rows(const uint16_t* gate, const uint16_t* up, int64_t in_stride, const uint16_t* grad_out, int64_t grad_out_stride,
                               uint16_t* grad_up, uint16_t* grad_gate, int64_t grad_stride, int64_t rows, int64_t width) {
  if (geglu_logistic_) {
    kernels::geglu_logistic_backward_rows_bf16(gate, up, in_stride, grad_out, grad_out_stride, grad_up, grad_gate, grad_stride, rows, width);
  } else {
    kernels::geglu_backward_rows_bf16(gate, up, in_stride, grad_out, grad_out_stride, grad_up, grad_gate, grad_stride, rows, width);
  }
}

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
  // the biases after the products' rounding, and a residual as (h + product) + bias (bf16 streams)
  const bool late_bias = bias_after_rounding_ && !f32s;
  const bool fold_bias = late_bias && bias_fold_setting();  // those biases added by the passes that read the products next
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
    layer_norm_rows(u16(h_in), static_cast<uint16_t*>(param(base + "layer_norm1.weight")),
                                  static_cast<uint16_t*>(param(base + "layer_norm1.bias")), u16(c.ln1), f32(c.ln1_mean), f32(c.ln1_inv), kEps, B * T,
                                  D);
  }
  // Temporaries the backward never reads (q/k/v before the head permute, the mixed values, the projections) are scoped
  // so a cache the forward keeps holds only what the backward uses.
  const float scale = 1.0f / std::sqrt(static_cast<float>(HD));
  if (fused_vision_attention_) {
    // q, k, v stay in the token-major rows the projections wrote; the fused kernels attend per head on them and write
    // the mixed rows the out projection reads, keeping only the softmax rows' max and sum for the backward
    c.qh = linear_bias(c.ln1, base + "self_attn.q_proj", D, late_bias);
    c.kh = linear_bias(c.ln1, base + "self_attn.k_proj", D, late_bias);
    c.vh = linear_bias(c.ln1, base + "self_attn.v_proj", D, late_bias);
    c.att_m = alloc(DType::F32, {B * H * T});
    c.att_l = alloc(DType::F32, {B * H * T});
    c.attn = alloc(DType::BF16, {B, T, D});
    kernels::vision_attention_forward_bf16(u16(c.qh), u16(c.kh), u16(c.vh), u16(c.attn), f32(c.att_m), f32(c.att_l), scale, B, T, H, HD, D);
    c.h_mid = alloc(h_in.dtype, {B, T, D});
    const size_t mark = arena_.mark();
    DTensor attn_out = linear(c.attn, base + "self_attn.out_proj", !late_bias, D);
    if (f32s) {
      kernels::add_f32_bf16(f32(h_in), u16(attn_out), f32(c.h_mid), c.h_mid.numel());
    } else if (late_bias) {
      kernels::add_rows_bias_bf16(u16(h_in), u16(attn_out), bias_bf16(base + "self_attn.out_proj"), u16(c.h_mid), B * T, D);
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
    DTensor q = linear_bias(c.ln1, base + "self_attn.q_proj", D, late_bias);
    DTensor k = linear_bias(c.ln1, base + "self_attn.k_proj", D, late_bias);
    DTensor v = linear_bias(c.ln1, base + "self_attn.v_proj", D, late_bias);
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
    DTensor attn_out = linear(c.attn, base + "self_attn.out_proj", !late_bias, D);
    if (f32s) {
      kernels::add_f32_bf16(f32(h_in), u16(attn_out), f32(c.h_mid), c.h_mid.numel());
    } else if (late_bias) {
      kernels::add_rows_bias_bf16(u16(h_in), u16(attn_out), bias_bf16(base + "self_attn.out_proj"), u16(c.h_mid), B * T, D);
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
    layer_norm_rows(u16(c.h_mid), static_cast<uint16_t*>(param(base + "layer_norm2.weight")),
                                  static_cast<uint16_t*>(param(base + "layer_norm2.bias")), u16(c.ln2), f32(c.ln2_mean), f32(c.ln2_inv), kEps, B * T,
                                  D);
  }
  // folded: fc1's bias by the GELU's pass (the biased product written back in place: the backward reads it)
  c.fc1_pre = fold_bias ? linear(c.ln2, base + "mlp.fc1", false, kVisionMlp) : linear_bias(c.ln2, base + "mlp.fc1", kVisionMlp, late_bias);
  const auto gelu_fc1 = [&](const DTensor& act) {
    if (fold_bias) {
      kernels::bias_gelu_tanh_bf16(u16(c.fc1_pre), bias_bf16(base + "mlp.fc1"), act.data ? u16(act) : nullptr, B * T, kVisionMlp);
    } else {
      kernels::gelu_tanh_bf16(u16(c.fc1_pre), u16(act), c.fc1_pre.numel());
    }
  };
  if (!lean) {
    c.fc1_act = alloc(DType::BF16, c.fc1_pre.shape);
    gelu_fc1(c.fc1_act);
  } else if (fold_bias && !outputs) {
    gelu_fc1(DTensor{});  // the bias alone
  }
  if (!outputs) return;
  const size_t mark = arena_.mark();
  DTensor act = c.fc1_act;
  if (lean) {
    act = alloc(DType::BF16, c.fc1_pre.shape);
    gelu_fc1(act);
  }
  DTensor fc2 = linear(act, base + "mlp.fc2", !late_bias, D);
  if (f32s) {
    kernels::add_f32_bf16(f32(c.h_mid), u16(fc2), f32(h_out), h_out.numel());
  } else if (late_bias) {
    kernels::add_rows_bias_bf16(u16(c.h_mid), u16(fc2), bias_bf16(base + "mlp.fc2"), u16(h_out), B * T, D);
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
  // A lean cache rebuilds the GELU output and the softmax probabilities with the forward's kernels; or
  // (gelu_backward_one_pass_setting, fc2 without a LoRA pair) the GELU output comes from the GELU backward's pass below.
  const std::string fc2_w = base + "mlp.fc2.weight";
  const bool gelu_one_pass = !c.fc1_act.data && gelu_backward_one_pass_setting() && lora(weights_.get(fc2_w).name) == nullptr;
  DTensor fc1_act = c.fc1_act, probs = c.probs;
  if (!fc1_act.data && !gelu_one_pass) {
    fc1_act = alloc(DType::BF16, c.fc1_pre.shape);
    kernels::gelu_tanh_bf16(u16(c.fc1_pre), u16(fc1_act), c.fc1_pre.numel());
  }
  if (!probs.data && !fused_vision_attention_) {
    probs = alloc(DType::BF16, {B * H, T, T});
    kernels::masked_softmax_bf16(u16(c.logits), nullptr, u16(probs), scale, B * H, T, 1, T);
  }
  // h_out = h_mid + fc2(gelu(fc1(ln2(h_mid))))
  DTensor d_h_mid = copy_of(d_out);
  DTensor d_fc1 = alloc(DType::BF16, c.fc1_pre.shape);
  if (gelu_one_pass) {  // fc2's input gradient first, then the GELU output and its gradient in one pass, then fc2's dW
    const DTensor dy = as_dtype(d_out, DType::BF16);
    const int64_t rows = c.fc1_pre.numel() / kVisionMlp;
    blas_.linear_input_grad(compute_dtype(base + "mlp.fc2"), dy.data, operand_ptr(fc2_w), d_fc1.data, rows, kVisionMlp, D, 0.0f);
    fc1_act = alloc(DType::BF16, c.fc1_pre.shape);
    kernels::gelu_tanh_backward_with_act_bf16(u16(c.fc1_pre), u16(d_fc1), u16(fc1_act), u16(d_fc1), d_fc1.numel());
    linear_backward(fc1_act, base + "mlp.fc2", true, dy, nullptr, false);
  } else {
    linear_backward(fc1_act, base + "mlp.fc2", true, as_dtype(d_out, DType::BF16), &d_fc1, false);
    kernels::gelu_tanh_backward_bf16(u16(c.fc1_pre), u16(d_fc1), u16(d_fc1), d_fc1.numel());
  }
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
    const bool into = norm_backward_residual_setting();  // the input gradient written into the residual's in the same pass
    kernels::layer_norm_backward_bf16(u16(c.h_mid), f32(c.ln2_mean), f32(c.ln2_inv), static_cast<uint16_t*>(param(base + "layer_norm2.weight")),
                                      u16(d_ln2), into ? u16(d_h_mid) : u16(d_norm2), u16(grad_slot(base + "layer_norm2.weight")),
                                      u16(grad_slot(base + "layer_norm2.bias")), B * T, D, ln_touch(base + "layer_norm2.weight", base + "layer_norm2.bias"),
                                      into ? u16(d_h_mid) : nullptr);
    if (!into) kernels::add_bf16(u16(d_h_mid), u16(d_norm2), u16(d_h_mid), d_h_mid.numel());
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
    const bool into = norm_backward_residual_setting();
    kernels::layer_norm_backward_bf16(u16(h_in), f32(c.ln1_mean), f32(c.ln1_inv), static_cast<uint16_t*>(param(base + "layer_norm1.weight")),
                                      u16(d_ln1), into ? u16(d_in) : u16(d_norm1), u16(grad_slot(base + "layer_norm1.weight")),
                                      u16(grad_slot(base + "layer_norm1.bias")), B * T, D, ln_touch(base + "layer_norm1.weight", base + "layer_norm1.bias"),
                                      into ? u16(d_h_mid) : nullptr);
    if (!into) kernels::add_bf16(u16(d_h_mid), u16(d_norm1), u16(d_in), d_in.numel());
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
  const bool into = norm_backward_residual_setting();
  kernels::layer_norm_backward_bf16(u16(h_in), f32(c.t_ln1_mean), f32(c.t_ln1_inv), static_cast<uint16_t*>(param(base + "layer_norm1.weight")),
                                    u16(d_ln1), into ? u16(d_in) : u16(d_norm1), grad(base + "layer_norm1.weight"), grad(base + "layer_norm1.bias"), R, D,
                                    ln_touch(base + "layer_norm1.weight", base + "layer_norm1.bias"), into ? u16(d_out) : nullptr);
  if (!into) kernels::add_bf16(u16(d_out), u16(d_norm1), u16(d_in), d_in.numel());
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
                              int64_t layer, const StepState& st, JointCache& c, bool outputs, bool save, bool save_mlp, bool save_logits) {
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
    rms_norm_rows(u16(prefix_in), param_tensor(layer_name(kVlm, layer, "input_layernorm.weight")), u16(c.hn_p), f32(c.inv_p), kEps, B * P, DV);
  }
  for (int blk = 0; blk < blocks_; ++blk) {
    ExpertBlockCache& e = c.blocks[blk];
    e.x_in = gather_block(suffix_in, blk);
    e.mod_in = time_linear(st.dense_conditions[blk], layer_name(kExpert, layer, "input_layernorm.dense"), 3 * DE);
    e.inv_in = alloc(DType::F32, {B * S});
    e.hn = alloc(DType::BF16, {B, S, DE});
    e.gate_in = alloc(DType::BF16, {B, DE});
    ada_norm_rows(u16(e.x_in), f32(e.inv_in), e.mod_in, u16(e.hn), u16(e.gate_in), B, S, DE, layer == 0);
  }

  // q/k/v in joint token order, RoPE
  c.q_rot = alloc(DType::BF16, {B, J, H, HD});
  c.k_rot = alloc(DType::BF16, {B, J, 1, HD});
  c.v_all = alloc(DType::BF16, {B, J, 1, HD});
  if (joint_rows_direct_setting()) {
    // RoPE straight from each projection's rows into the joint layout (no [B, J] copy of q and k first); the same GEMM
    // calls in the same order
    const size_t mark = arena_.mark();
    const auto rope_into = [&](const DTensor& x, int64_t len, const DTensor& out, int64_t first, int64_t heads) {
      if (!kernels::rope_rows_bf16(u16(x), len, 0, u16(st.rope_cos), u16(st.rope_sin), u16(out), J, first, B, len, heads, HD)) {
        throw std::logic_error("joint layer: RoPE rows need 16-byte aligned operands (arena tensors are)");
      }
    };
    DTensor q_p = linear(c.hn_p, layer_name(kVlm, layer, "self_attn.q_proj"), false, H * HD);
    DTensor k_p = linear(c.hn_p, layer_name(kVlm, layer, "self_attn.k_proj"), false, HD);
    DTensor v_p = linear(c.hn_p, layer_name(kVlm, layer, "self_attn.v_proj"), false, HD);
    rope_into(q_p, P, c.q_rot, 0, H);
    rope_into(k_p, P, c.k_rot, 0, 1);
    copy_tokens(c.v_all, J, 0, v_p, P, 0, P, HD, B);
    for (int blk = 0; blk < blocks_; ++blk) {
      const ExpertBlockCache& e = c.blocks[blk];
      DTensor q = linear(e.hn, layer_name(kExpert, layer, "self_attn.q_proj"), false, H * HD);
      DTensor k = linear(e.hn, layer_name(kExpert, layer, "self_attn.k_proj"), false, HD);
      DTensor v = linear(e.hn, layer_name(kExpert, layer, "self_attn.v_proj"), false, HD);
      rope_into(q, S, c.q_rot, P + blk * S, H);
      rope_into(k, S, c.k_rot, P + blk * S, 1);
      copy_tokens(c.v_all, J, P + blk * S, v, S, 0, S, HD, B);
    }
    arena_.release(mark);
  } else {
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
  // attention buffers. A saving forward keeps them where the plan does (save_logits).
  const DType logits_dtype = fp32_attention_logits_ ? DType::F32 : DType::BF16;
  const size_t logits_elem = dtype_size(logits_dtype);
  bool keep_logits = save && save_logits;
  if (!outputs && !save) {
    const size_t logits_bytes = static_cast<size_t>(B * (probs_a_len + probs_b_len)) * logits_elem;
    const size_t headroom = static_cast<size_t>(B * J * DV) * 2 * 8 + static_cast<size_t>(std::min(B, kMlpChunkSamples) * P * kVlmMlp) * 2 * 3 +
                            static_cast<size_t>(B * (probs_a_len + probs_b_len)) * 2 * 4 + (size_t{256} << 20);
    keep_logits = arena_.capacity() - arena_.used() >= logits_bytes + headroom;
  }
  if (attention_stated_) keep_logits = false;  // the backward recomputes the probabilities with the forward's kernel
  if (keep_logits) {  // the logits are computed straight into the kept tensors
    c.logits_a = alloc(logits_dtype, {B, K_A * H, K_P});
    if (blocks_ == 2) c.logits_b = alloc(logits_dtype, {B, S * H, K_P});
  }
  // The stated attention under a recompute: its calls write the probabilities the backward reads (fp32 and bf16, the
  // rows that backward walks: the prefix's and block A's action rows when the VLM half is walked, else the action rows
  // alone; block B's) when they fit next to the backward's peak as the logits above; the kernel's output is the same
  // bits with and without them (stated_probs_from_recompute_setting).
  if (attention_stated_ && !outputs && !save && stated_probs_from_recompute_setting()) {
    const int64_t rows_a = vlm_backward_[layer] ? K_A * H : S * H;
    const size_t bytes = static_cast<size_t>(B * (rows_a + (blocks_ == 2 ? S * H : 0))) * static_cast<size_t>(K_P32 * 4 + K_P * 2);
    const size_t headroom = static_cast<size_t>(B * J * DV) * 2 * 8 + static_cast<size_t>(std::min(B, kMlpChunkSamples) * P * kVlmMlp) * 2 * 3 +
                            static_cast<size_t>(B * (probs_a_len + probs_b_len)) * 2 * 4 + (size_t{256} << 20);
    if (arena_.capacity() - arena_.used() >= bytes + headroom) {
      c.w32_a = alloc(DType::F32, {B, rows_a, K_P32});
      c.w_a = alloc(DType::BF16, {B, rows_a, K_P});
      if (blocks_ == 2) {
        c.w32_b = alloc(DType::F32, {B, S * H, K_P32});
        c.w_b = alloc(DType::BF16, {B, S * H, K_P});
      }
    }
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
    if (attention_stated_ && c.w_a.data) {  // with the backward's probabilities, in the layouts it reads them
      if (vlm_backward_[layer]) {
        joint_attention_stated(st, c.q_rot, c.k_rot, c.v_all, c.att, 0, &c.w32_a, &c.w_a, K_A * H, 0);
        joint_attention_stated(st, c.q_rot, c.k_rot, c.v_all, c.att, 1, &c.w32_a, &c.w_a, K_A * H, P * H);
      } else {
        joint_attention_stated(st, c.q_rot, c.k_rot, c.v_all, c.att, 0);
        joint_attention_stated(st, c.q_rot, c.k_rot, c.v_all, c.att, 1, &c.w32_a, &c.w_a);
      }
      if (blocks_ == 2) joint_attention_stated(st, c.q_rot, c.k_rot, c.v_all, c.att, 2, &c.w32_b, &c.w_b);
    } else if (attention_stated_) {  // the prefix rows, block A's action rows, block B's: each over its sample's compact keys
      for (int group = 0; group < 1 + blocks_; ++group) joint_attention_stated(st, c.q_rot, c.k_rot, c.v_all, c.att, group);
    } else {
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
      rms_norm_rows(u16(c.r1_p), param_tensor(layer_name(kVlm, layer, "post_attention_layernorm.weight")), u16(c.hn2_p), f32(c.inv2_p),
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
        geglu_rows(u16(gu), u16(gu) + kVlmMlp, 2 * kVlmMlp, u16(prod), kVlmMlp, n * P, kVlmMlp);
      } else {
        DTensor g_pre = save_mlp && keep_vlm ? view(c.g_pre_p, s0 * P * kVlmMlp, {n, P, kVlmMlp}) : alloc(DType::BF16, {n, P, kVlmMlp});
        DTensor up = save_mlp && keep_vlm ? view(c.up_p, s0 * P * kVlmMlp, {n, P, kVlmMlp}) : alloc(DType::BF16, {n, P, kVlmMlp});
        blas_.linear_bf16(x.data, operand_ptr(gate_w.name), nullptr, g_pre.data, n * P, DV, kVlmMlp);
        blas_.linear_bf16(x.data, operand_ptr(up_w.name), nullptr, up.data, n * P, DV, kVlmMlp);
        prod = save_mlp && keep_vlm ? alloc(DType::BF16, g_pre.shape) : g_pre;  // without saving, the product goes in place
        geglu(u16(g_pre), u16(up), u16(prod), prod.numel());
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
    gated_residual(u16(e.x_in), u16(e.o), u16(e.gate_in), u16(e.r1), B, S, DE);
    e.mod2 = time_linear(st.dense_conditions[blk], layer_name(kExpert, layer, "post_attention_layernorm.dense"), 3 * DE);
    e.inv2 = alloc(DType::F32, {B * S});
    e.hn2 = alloc(DType::BF16, {B, S, DE});
    e.gate_post = alloc(DType::BF16, {B, DE});
    ada_norm_rows(u16(e.r1), f32(e.inv2), e.mod2, u16(e.hn2), u16(e.gate_post), B, S, DE, false);
    e.g_pre = linear(e.hn2, layer_name(kExpert, layer, "mlp.gate_proj"), false, kExpertMlp);
    e.up = linear(e.hn2, layer_name(kExpert, layer, "mlp.up_proj"), false, kExpertMlp);
    e.prod = alloc(DType::BF16, e.g_pre.shape);
    geglu(u16(e.g_pre), u16(e.up), u16(e.prod), e.prod.numel());
    e.down = linear(e.prod, layer_name(kExpert, layer, "mlp.down_proj"), false, DE);  // the gate's grad needs it
    if (!outputs) continue;
    const size_t mark = arena_.mark();
    DTensor out = alloc(DType::BF16, {B, S, DE});
    gated_residual(u16(e.r1), u16(e.down), u16(e.gate_post), u16(out), B, S, DE);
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

  // Zero where some rows stay unwritten: the prefix rows of the last layer (its prefix output is not read). Below it the
  // VLM post-attention half writes the prefix rows and the expert blocks the rest; joint_rows_direct_setting skips
  // the fill there.
  DTensor d_att = vlm && (last || !joint_rows_direct_setting()) ? zeros(DType::BF16, {B, J, DV}) : alloc(DType::BF16, {B, J, DV});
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
    geglu_backward(u16(e.g_pre), u16(e.up), u16(d_prod), u16(d_up), u16(d_prod), d_prod.numel());  // d_prod: d(g_pre)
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
  // The prefix gradient below the input norm: zero above the last layer; below it the post-attention residual's,
  // summed in d_prefix itself when the streams are handed over (the stream's own gradient is not read after it).
  const bool in_place = joint_streams_hand_off_setting() && !last && vlm;
  DTensor d_prefix_in = vlm && !in_place ? zeros(sd, {B, P, DV}) : DTensor{};
  if (!last && vlm) {
    // MLP: recompute and backpropagate per forward chunk; the GeGLU grads overwrite up and g_pre. One pass: d_prod
    // first, then the product and the GeGLU grads in one kernel, then down_proj's dW (prod and d_prod live together);
    // recompute: prod is freed after down_proj's dW, before d_prod exists.
    DTensor d_hn2 = alloc(sd, {B, P, DV});
    const std::string down_w = layer_name(kVlm, layer, "mlp.down_proj.weight");
    const ParamView& gate_w = weights_.get(layer_name(kVlm, layer, "mlp.gate_proj.weight"));
    const ParamView& up_w = weights_.get(layer_name(kVlm, layer, "mlp.up_proj.weight"));
    const bool fused = fused_gate_up(gate_w, up_w) && sd == DType::BF16;
    const bool one_pass = geglu_backward_one_pass_setting();  // the GeGLU product and gradients in one pass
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
        if (one_pass) {  // d_prod, then the product and both GeGLU gradients in one pass, then down_proj's dW
          DTensor d_prod = alloc(DType::BF16, {n, P, kVlmMlp}), prod = alloc(DType::BF16, {n, P, kVlmMlp});
          blas_.matmul_bf16(false, dy.data, n * P, DV, false, operand_ptr(down_w), DV, kVlmMlp, d_prod.data, 1);
          geglu_backward_with_product_rows(gate, up, 2 * kVlmMlp, u16(d_prod), kVlmMlp, u16(prod), kVlmMlp, up, gate, 2 * kVlmMlp, n * P, kVlmMlp);
          linear_backward(prod, layer_name(kVlm, layer, "mlp.down_proj"), false, dy, nullptr, false);
        } else {
          {
            const size_t prod_mark = arena_.mark();
            DTensor prod = alloc(DType::BF16, {n, P, kVlmMlp});
            geglu_rows(gate, up, 2 * kVlmMlp, u16(prod), kVlmMlp, n * P, kVlmMlp);
            linear_backward(prod, layer_name(kVlm, layer, "mlp.down_proj"), false, dy, nullptr, false);
            arena_.release(prod_mark);
          }
          DTensor d_prod = alloc(DType::BF16, {n, P, kVlmMlp});
          blas_.matmul_bf16(false, dy.data, n * P, DV, false, operand_ptr(down_w), DV, kVlmMlp, d_prod.data, 1);
          geglu_backward_rows(gate, up, 2 * kVlmMlp, u16(d_prod), kVlmMlp, up, gate, 2 * kVlmMlp, n * P, kVlmMlp);
        }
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
      if (one_pass) {
        DTensor d_prod = alloc(DType::BF16, g_pre.shape), prod = alloc(DType::BF16, g_pre.shape);
        blas_.matmul_bf16(false, dy.data, n * P, DV, false, operand_ptr(down_w), DV, kVlmMlp, d_prod.data, 1);
        geglu_backward_with_product_rows(u16(g_pre), u16(up), kVlmMlp, u16(d_prod), kVlmMlp, u16(prod), kVlmMlp, u16(up), u16(g_pre), kVlmMlp, n * P,
                                         kVlmMlp);
        linear_backward(prod, layer_name(kVlm, layer, "mlp.down_proj"), false, dy, nullptr, false);
      } else {
        {
          const size_t prod_mark = arena_.mark();
          DTensor prod = alloc(DType::BF16, g_pre.shape);
          geglu(u16(g_pre), u16(up), u16(prod), prod.numel());
          linear_backward(prod, layer_name(kVlm, layer, "mlp.down_proj"), false, dy, nullptr, false);
          arena_.release(prod_mark);
        }
        DTensor d_prod = alloc(DType::BF16, g_pre.shape);
        blas_.matmul_bf16(false, dy.data, n * P, DV, false, operand_ptr(down_w), DV, kVlmMlp, d_prod.data, 1);
        geglu_backward(u16(g_pre), u16(up), u16(d_prod), u16(up), u16(g_pre), d_prod.numel());
      }
      if (sd == DType::F32) {
        linear_backward_f32_input(x, layer_name(kVlm, layer, "mlp.up_proj"), false, up, d_x, false);
        linear_backward_f32_input(x, layer_name(kVlm, layer, "mlp.gate_proj"), false, g_pre, d_x, true);
      } else {
        linear_backward(x, layer_name(kVlm, layer, "mlp.up_proj"), false, up, &d_x, false);
        linear_backward(x, layer_name(kVlm, layer, "mlp.gate_proj"), false, g_pre, &d_x, true);
      }
      arena_.release(mark);
    }
    DTensor d_r1 = in_place ? d_prefix : copy_of(d_prefix);
    DTensor d_r1_norm = alloc(sd, {B, P, DV});
    const std::string post_norm_w = layer_name(kVlm, layer, "post_attention_layernorm.weight");
    if (sd == DType::F32) {
      kernels::rms_norm_backward_f32(f32(c.r1_p), f32(c.inv2_p), static_cast<const float*>(param(post_norm_w)), f32(d_hn2), f32(d_r1_norm),
                                     f32(grad_slot(post_norm_w)), B * P, DV, touch(post_norm_w));
      kernels::add_f32(f32(d_r1), f32(d_r1_norm), f32(d_r1), d_r1.numel());
    } else {
      const bool into = norm_backward_residual_setting();
      kernels::rms_norm_backward_bf16(u16(c.r1_p), f32(c.inv2_p), param_tensor(post_norm_w), u16(d_hn2), into ? u16(d_r1) : u16(d_r1_norm),
                                      grad_slot(post_norm_w), B * P, DV, touch(post_norm_w), into ? u16(d_r1) : nullptr);
      if (!into) kernels::add_bf16(u16(d_r1), u16(d_r1_norm), u16(d_r1), d_r1.numel());
    }
    DTensor d_att_p = alloc(DType::BF16, {B, P, DV});
    linear_backward(c.att_p, layer_name(kVlm, layer, "self_attn.o_proj"), false, as_dtype(d_r1, DType::BF16), &d_att_p, false);
    copy_tokens(d_att, J, 0, d_att_p, P, 0, P, DV, B);
    if (in_place) {
      d_prefix_in = d_r1;  // the final sum below adds into d_prefix in place (add_bf16 / add_f32 allow out == a)
    } else {
      kernels::copy_rows(d_prefix_in.data, 0, d_r1.data, 0, static_cast<int64_t>(d_r1.nbytes()), 1);
    }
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
    // From logits (neither the stated attention's backward nor kept fp32 probabilities), the softmax backward writes the
    // probabilities: d_probs before dV, and no forward softmax here (softmax_backward_probs_out_setting).
    const bool probs_out = softmax_backward_probs_out_setting() && !attention_stated_;
    if (!vlm) {
      // The action tokens' S query rows of block A alone: their logits and probabilities recomputed from q and k (the
      // kept probabilities cover every row and are not read), dV and dK of their own keys from these rows.
      const uint8_t* mask_s = st.mask_s.as<uint8_t>();
      const void* q_s = at(c.q_rot, P * H * HD);
      const void* d_out_s = at(d_att, P * DV);
      const int64_t probs_s_len = S * H * K_P;
      const bool reuse_s = attention_stated_ && c.w_a.data;  // the recompute's call wrote them
      DTensor logits_s, probs_s = reuse_s ? c.w_a : alloc(DType::BF16, {B, S * H, K_P}), d_probs_s = alloc(DType::BF16, {B, S * H, K_P}), p32_s;
      if (reuse_s) {
        p32_s = c.w32_a;
      } else if (attention_stated_) {  // the forward's kernel again, for its probabilities
        p32_s = alloc(DType::F32, {B, S * H, K_P32});
        DTensor again = alloc(DType::BF16, {B, J, DV});
        joint_attention_stated(st, c.q_rot, c.k_rot, c.v_all, again, 1, &p32_s, &probs_s);
      } else {
        logits_s = alloc(logits_dtype, {B, S * H, K_P});
        blas_.matmul(DType::BF16, logits_dtype, false, q_s, S * H, HD, HD, q_stride, true, c.k_rot.data, K_E, HD, HD, kv_stride, logits_s.data, K_P,
                     probs_s_len, B);
        if (!probs_out) joint_softmax(logits_s, mask_s, probs_s, DTensor{}, attn_scale, B, S, H, K_A, K_P, K_P32);
      }
      blas_.matmul(DType::BF16, false, d_out_s, S * H, HD, HD, q_stride, true, c.v_all.data, K_E, HD, HD, kv_stride, d_probs_s.data, K_P, probs_s_len, B);
      if (probs_out) joint_softmax_backward_with_probs(logits_s, mask_s, d_probs_s, probs_s, attn_scale, B, S, H, K_A, K_P);
      blas_.matmul(DType::BF16, true, at(probs_s, P), S * H, S, K_P, probs_s_len, false, d_out_s, S * H, HD, HD, q_stride, at(d_v_all, P * HD), HD,
                   kv_stride, B);
      if (attention_stated_) {
        kernels::masked_softmax_backward_from_probs_bf16(f32(p32_s), mask_s, u16(d_probs_s), u16(d_probs_s), attn_scale, B, S, H, K_A, K_P, K_P32);
      } else if (!probs_out) {
        joint_softmax_backward(logits_s, mask_s, d_probs_s, attn_scale, B, S, H, K_A, K_P);
      }
      if (K_E > K_A) kernels::zero_row_tail_bf16(u16(d_probs_s), B * S * H, K_A, K_P);
      blas_.matmul(DType::BF16, false, d_probs_s.data, S * H, K_E, K_P, probs_s_len, false, c.k_rot.data, K_E, HD, HD, kv_stride, at(d_q_rot, P * H * HD), HD,
                   q_stride, B);
      blas_.matmul(DType::BF16, true, at(d_probs_s, P), S * H, S, K_P, probs_s_len, false, q_s, S * H, HD, HD, q_stride, at(d_k_rot, P * HD), HD, kv_stride,
                   B);
    }
    DTensor probs, d_probs, logits;
    const bool reuse_a = vlm && attention_stated_ && c.w_a.data;  // the recompute's calls wrote them
    if (vlm) {
      probs = reuse_a ? c.w_a : alloc(DType::BF16, {B, K_A * H, K_P});
      d_probs = alloc(DType::BF16, {B, K_A * H, K_P});
    }
    DTensor p32_a = c.p32_a;
    if (!vlm) {
    } else if (reuse_a) {
      p32_a = c.w32_a;
    } else if (attention_stated_) {  // the forward's kernel again, for the probabilities of the prefix rows and of block A's action rows
      p32_a = alloc(DType::F32, {B, K_A * H, K_P32});
      DTensor again = alloc(DType::BF16, {B, J, DV});
      joint_attention_stated(st, c.q_rot, c.k_rot, c.v_all, again, 0, &p32_a, &probs, K_A * H, 0);
      joint_attention_stated(st, c.q_rot, c.k_rot, c.v_all, again, 1, &p32_a, &probs, K_A * H, P * H);
    } else if (cached) {  // bf16 probabilities are exactly the rounded fp32 ones
      kernels::cast_f32_to_bf16_rows(f32(c.p32_a), K_P32, u16(probs), K_P, B * K_A * H, K_P);
    } else {
      logits = c.logits_a;
      if (!logits.data) {
        logits = alloc(logits_dtype, {B, K_A * H, K_P});
        blas_.matmul(DType::BF16, logits_dtype, false, c.q_rot.data, K_A * H, HD, HD, q_stride, true, c.k_rot.data, K_E, HD, HD, kv_stride, logits.data,
                     K_P, probs_a_len, B);
      }
      if (!probs_out) joint_softmax(logits, mask_a, probs, DTensor{}, attn_scale, B, K_A, H, K_A, K_P, K_P32);
    }
    if (vlm) {
      const bool probs_out_a = probs_out && !cached;
      // the products' keys: in place over the forward's extent, or (backward_keys_padded_) a sample's K_A keys and values
      // copied into rows of the pitch with zero rows behind, and dK, dV over the pitch, their K_A rows copied back
      const bool padded = backward_keys_padded_ && K_E < K_P;
      const int64_t K_X = padded ? K_P : K_E, kv_x = padded ? K_P * HD : kv_stride, kv_bytes = K_A * HD * 2;
      DTensor k_x = c.k_rot, v_x = c.v_all, dk_x = d_k_rot, dv_x = d_v_all;
      if (padded) {
        k_x = zeros(DType::BF16, {B, K_P, HD}), v_x = zeros(DType::BF16, {B, K_P, HD});
        dk_x = alloc(DType::BF16, {B, K_P, HD}), dv_x = alloc(DType::BF16, {B, K_P, HD});
        kernels::copy_rows(k_x.data, kv_x * 2, c.k_rot.data, kv_stride * 2, kv_bytes, B);
        kernels::copy_rows(v_x.data, kv_x * 2, c.v_all.data, kv_stride * 2, kv_bytes, B);
      }
      blas_.matmul(DType::BF16, false, d_att.data, K_A * H, HD, HD, q_stride, true, v_x.data, K_X, HD, HD, kv_x, d_probs.data, K_P, probs_a_len, B);
      if (probs_out_a) joint_softmax_backward_with_probs(logits, mask_a, d_probs, probs, attn_scale, B, K_A, H, K_A, K_P);
      blas_.matmul(DType::BF16, true, probs.data, K_A * H, padded ? K_P : K_A, K_P, probs_a_len, false, d_att.data, K_A * H, HD, HD, q_stride, dv_x.data, HD,
                   kv_x, B);
      if (cached || attention_stated_) {
        kernels::masked_softmax_backward_from_probs_bf16(f32(p32_a), mask_a, u16(d_probs), u16(d_probs), attn_scale, B, K_A, H, K_A, K_P, K_P32);
      } else if (!probs_out_a) {
        joint_softmax_backward(logits, mask_a, d_probs, attn_scale, B, K_A, H, K_A, K_P);
      }
      if (K_X > K_A) kernels::zero_row_tail_bf16(u16(d_probs), B * K_A * H, K_A, K_P);
      blas_.matmul(DType::BF16, false, d_probs.data, K_A * H, K_X, K_P, probs_a_len, false, k_x.data, K_X, HD, HD, kv_x, d_q_rot.data, HD, q_stride, B);
      blas_.matmul(DType::BF16, true, d_probs.data, K_A * H, padded ? K_P : K_A, K_P, probs_a_len, false, c.q_rot.data, K_A * H, HD, HD, q_stride, dk_x.data,
                   HD, kv_x, B);
      if (padded) {
        kernels::copy_rows(d_k_rot.data, kv_stride * 2, dk_x.data, kv_x * 2, kv_bytes, B);
        kernels::copy_rows(d_v_all.data, kv_stride * 2, dv_x.data, kv_x * 2, kv_bytes, B);
      }
    }
    if (blocks_ == 2) {
      const uint8_t* mask_b = st.mask_b.as<uint8_t>();
      DTensor k_b = alloc(DType::BF16, {B, K_E, HD}), v_b = alloc(DType::BF16, {B, K_E, HD});
      gather_block_b_kv(c, k_b, v_b, K_E);
      const bool reuse_b = attention_stated_ && c.w_b.data;  // the recompute's call wrote them
      DTensor probs_b = reuse_b ? c.w_b : alloc(DType::BF16, {B, S * H, K_P}), d_probs_b = alloc(DType::BF16, {B, S * H, K_P}), logits_b;
      const void* q_b = at(c.q_rot, K_A * H * HD);
      const void* d_out_b = at(d_att, K_A * H * HD);
      DTensor p32_b = c.p32_b;
      if (reuse_b) {
        p32_b = c.w32_b;
      } else if (attention_stated_) {
        p32_b = alloc(DType::F32, {B, S * H, K_P32});
        DTensor again = alloc(DType::BF16, {B, J, DV});
        joint_attention_stated(st, c.q_rot, c.k_rot, c.v_all, again, 2, &p32_b, &probs_b);
      } else if (cached) {
        kernels::cast_f32_to_bf16_rows(f32(c.p32_b), K_P32, u16(probs_b), K_P, B * S * H, K_P);
      } else {
        logits_b = c.logits_b;
        if (!logits_b.data) {
          logits_b = alloc(logits_dtype, {B, S * H, K_P});
          blas_.matmul(DType::BF16, logits_dtype, false, q_b, S * H, HD, HD, q_stride, true, k_b.data, K_E, HD, HD, K_E * HD, logits_b.data, K_P,
                       probs_b_len, B);
        }
        if (!probs_out) joint_softmax(logits_b, mask_b, probs_b, DTensor{}, attn_scale, B, S, H, K_A, K_P, K_P32);
      }
      const bool probs_out_b = probs_out && !cached;
      DTensor d_k_b = alloc(DType::BF16, {B, K_A, HD}), d_v_b = alloc(DType::BF16, {B, K_A, HD});
      blas_.matmul(DType::BF16, false, d_out_b, S * H, HD, HD, q_stride, true, v_b.data, K_E, HD, HD, K_E * HD, d_probs_b.data, K_P, probs_b_len, B);
      if (probs_out_b) joint_softmax_backward_with_probs(logits_b, mask_b, d_probs_b, probs_b, attn_scale, B, S, H, K_A, K_P);
      blas_.matmul(DType::BF16, true, probs_b.data, S * H, K_A, K_P, probs_b_len, false, d_out_b, S * H, HD, HD, q_stride, d_v_b.data, HD, K_A * HD, B);
      if (cached || attention_stated_) {
        kernels::masked_softmax_backward_from_probs_bf16(f32(p32_b), mask_b, u16(d_probs_b), u16(d_probs_b), attn_scale, B, S, H, K_A, K_P, K_P32);
      } else if (!probs_out_b) {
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
  // RoPE's backward: into the [B, J] layout, then each segment's rows copied out; or (joint_rows_direct_setting) from
  // the [B, J] layout straight into each segment's rows where they are read below
  const bool direct = joint_rows_direct_setting();
  const auto rope_back = [&](const DTensor& grad_rot, int64_t first, int64_t len, const DTensor& out, int64_t heads) {
    if (!kernels::rope_backward_rows_bf16(u16(grad_rot), J, first, u16(st.rope_cos), u16(st.rope_sin), u16(out), len, 0, B, len, heads, HD)) {
      throw std::logic_error("joint layer backward: RoPE rows need 16-byte aligned operands (arena tensors are)");
    }
  };
  DTensor d_q_all, d_k_all;
  if (direct) {
  } else if (vlm) {
    d_q_all = alloc(DType::BF16, {B, J, H, HD});
    d_k_all = alloc(DType::BF16, {B, J, 1, HD});
    kernels::rope_backward_bf16(u16(d_q_rot), u16(st.rope_cos), u16(st.rope_sin), u16(d_q_all), B, J, H, HD);
    kernels::rope_backward_bf16(u16(d_k_rot), u16(st.rope_cos), u16(st.rope_sin), u16(d_k_all), B, J, 1, HD);
  } else {  // the action tokens' rows alone were written above and are read below
    d_q_all = alloc(DType::BF16, {B, J, H, HD});
    d_k_all = alloc(DType::BF16, {B, J, 1, HD});
    kernels::rope_backward_tokens_bf16(u16(d_q_rot), u16(st.rope_cos), u16(st.rope_sin), u16(d_q_all), B, J, H, HD, P, J - P);
    kernels::rope_backward_tokens_bf16(u16(d_k_rot), u16(st.rope_cos), u16(st.rope_sin), u16(d_k_all), B, J, 1, HD, P, J - P);
  }

  // ---- VLM input branch ----
  if (vlm) {
    DTensor d_q = alloc(DType::BF16, {B, P, H * HD}), d_k = alloc(DType::BF16, {B, P, HD}), d_v = alloc(DType::BF16, {B, P, HD});
    if (direct) {
      rope_back(d_q_rot, 0, P, d_q, H);
      rope_back(d_k_rot, 0, P, d_k, 1);
    } else {
      copy_tokens(d_q, P, 0, d_q_all, J, 0, P, H * HD, B);
      copy_tokens(d_k, P, 0, d_k_all, J, 0, P, HD, B);
    }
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
      const bool into = norm_backward_residual_setting();
      kernels::rms_norm_backward_bf16(u16(prefix_in), f32(c.inv_p), param_tensor(in_norm_w), u16(d_hn), into ? u16(d_prefix) : u16(d_norm),
                                      grad_slot(in_norm_w), B * P, DV, touch(in_norm_w), into ? u16(d_prefix_in) : nullptr);
      if (!into) kernels::add_bf16(u16(d_prefix_in), u16(d_norm), u16(d_prefix), d_prefix.numel());
    }
  }

  // ---- expert input branch, per block ----
  for (int blk = 0; blk < blocks_; ++blk) {
    const ExpertBlockCache& e = c.blocks[blk];
    DTensor d_q = alloc(DType::BF16, {B, S, H * HD}), d_k = alloc(DType::BF16, {B, S, HD}), d_v = alloc(DType::BF16, {B, S, HD});
    if (direct) {
      rope_back(d_q_rot, P + blk * S, S, d_q, H);
      rope_back(d_k_rot, P + blk * S, S, d_k, 1);
    } else {
      copy_tokens(d_q, S, 0, d_q_all, J, P + blk * S, S, H * HD, B);
      copy_tokens(d_k, S, 0, d_k_all, J, P + blk * S, S, HD, B);
    }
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
  if (attention_stated_) {
    st.key_count = alloc(DType::I32, {B});
    st.key_count_s = alloc(DType::I32, {B});
    st.key_index = alloc(DType::I32, {B, P});
    st.key_rank = alloc(DType::I32, {B, P});
  }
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
  if (attention_stated_) {
    // Compact keys: a sample's valid prefix columns (present cameras, valid text) in their order, from the first action
    // token's row of the mask; the attention gathers them (an absent camera or padded text in between leaves a gap).
    for (int64_t b = 0; b < B; ++b) {
      const uint8_t* row = allowed.data() + b * J * J + P * J;
      if (std::none_of(row, row + P, [](uint8_t v) { return v != 0; })) throw std::runtime_error("the stated attention: a sample without a real prefix token");
    }
    kernels::compact_keys_u8(st.mask_a.as<uint8_t>() + P * K_P, K_A * K_P, P, st.key_index.as<int32_t>(), st.key_rank.as<int32_t>(), P,
                             st.key_count.as<int32_t>(), B);
    kernels::add_to_counts(st.key_count.as<int32_t>(), st.key_count_s.as<int32_t>(), static_cast<int32_t>(S), B);
  }
  auto* const cos_host = static_cast<uint16_t*>(staging(kStageCos, st.rope_cos.nbytes()));
  auto* const sin_host = static_cast<uint16_t*>(staging(kStageSin, st.rope_sin.nbytes()));
  fill_rope_tables(positions, B, J, 0, J, cos_host, sin_host, rope_phase_f64_);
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
      if (patch_embed_bf16_ && patch_w.dtype == DType::F32) {
        // The form of a native inference pipeline: a bf16 product whose operands are the pixels and the fp32 weight
        // rounded to bf16, the patch's elements with the channel last; then (product + position) + bias, the fp32
        // position and bias rounded to bf16, the two sums in that order and one rounding. The parameters stay the
        // fp32 ones: the casts are made here, from their current values, and the backward is the host form's
        // (the gradient of a product, a table and a bias does not depend on these roundings). The form's pixels are bf16:
        // fp32 images (a host's training form) are rounded to bf16 first, to nearest even, as the product's operand.
        const int64_t K = 3 * kPatch * kPatch;
        const DTensor& image = in.images[cam];
        if (image.dtype != DType::BF16 && image.dtype != DType::F32) throw std::runtime_error("the bf16 patch embedding takes bf16 or fp32 images");
        DTensor patches = alloc(DType::BF16, {BF, T, K}), weight = alloc(DType::BF16, {VD, K}), product = alloc(DType::BF16, {BF, T, VD});
        DTensor table = alloc(DType::BF16, {T, VD}), bias = alloc(DType::BF16, {VD});
        const DTensor pixels = image.dtype == DType::BF16 ? image : as_dtype(image, DType::BF16);
        kernels::im2col_patches_channels_last_bf16(u16(pixels), u16(patches), BF, 3, kImage, kPatch);
        kernels::conv_weight_channels_last_bf16(f32(patch_w), u16(weight), VD, 3, kPatch);
        kernels::cast_f32_to_bf16(f32(pos), u16(table), table.numel());
        kernels::cast_f32_to_bf16(static_cast<const float*>(param(kVision + "embeddings.patch_embedding.bias")), u16(bias), VD);
        blas_.linear_bf16(patches.data, weight.data, nullptr, product.data, BF * T, K, VD);
        kernels::add_table_bias_bf16(u16(product), u16(table), u16(bias), u16(h_cam), BF, T, VD);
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
      if (layer_norm_tree_) {
        DTensor mean = alloc(DType::F32, {BV * T}), inv = alloc(DType::F32, {BV * T});
        layer_norm_rows(u16(h), static_cast<uint16_t*>(param(kVision + "post_layernorm.weight")), static_cast<uint16_t*>(param(kVision + "post_layernorm.bias")),
                        u16(post), f32(mean), f32(inv), kEps, BV * T, VD);
      } else {
        kernels::layer_norm_bf16(u16(h), static_cast<uint16_t*>(param(kVision + "post_layernorm.weight")),
                                 static_cast<uint16_t*>(param(kVision + "post_layernorm.bias")), u16(post), kEps, BV * T, VD);
      }
    }
    const bool late_bias = bias_after_rounding_ && !f32_stream_;
    if (late_bias && bias_fold_setting() && !capture) {  // the projector's bias added by the copy into the prefix rows
      DTensor features = linear(post, kProjector, false, DV);
      for (int cam = 0; cam < config_.cameras; ++cam) {
        kernels::add_bias_rows_to_bf16(u16(features) + cam * B * T * DV, bias_bf16(kProjector), u16(prefix) + cam * T * DV, B, T, DV, T * DV, P * DV);
      }
      arena_.release(mark);
    } else {
    DTensor features = linear_bias(post, kProjector, DV, late_bias);
    for (int cam = 0; cam < config_.cameras; ++cam) {
      const DTensor features_cam = view(features, cam * B * T * DV, {B, T, DV});
      if (capture) capture("image_features.cam" + std::to_string(cam), features_cam);
      copy_tokens(prefix, P, cam * T, as_dtype(features_cam, sd), T, 0, T, DV, B);  // bf16 features into the fp32 prefix
    }
    arena_.release(mark);
    }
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
    if (action_in_rounded_ && action_dtype == DType::F32) {  // the projection's operand (and the backward's) is x rounded to bf16
      const size_t mark = arena_.mark();
      DTensor rounded = as_dtype(st.x[blk], DType::BF16);
      kernels::cast_bf16_to_f32(u16(rounded), f32(st.x[blk]), rounded.numel());
      arena_.release(mark);
    }
  }
  DTensor suffix = alloc(DType::BF16, {B, blocks_ * S, DE});
  for (int blk = 0; blk < blocks_; ++blk) {
    const size_t mark = arena_.mark();
    DTensor emb = action_in(st.x[blk]);
    copy_tokens(suffix, blocks_ * S, blk * S, emb, S, 0, S, DE, B);
    arena_.release(mark);
  }
  for (int blk = 0; blk < blocks_; ++blk) {
    DTensor h1 = time_linear(st.time_embedding[blk], "model.time_mlp_in", DE);
    silu(h1, h1);
    st.conditions[blk] = time_linear(h1, "model.time_mlp_out", DE);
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
  const bool hand_off = joint_streams_hand_off_setting();
  for (int64_t layer = 0; layer < kLayers; ++layer) {
    NvtxRange layer_range("fwd.joint." + std::to_string(layer));
    if (hand_off) {  // the streams become the layer's kept inputs; its outputs go to fresh buffers (the last writes no prefix)
      st.joint_prefix_inputs.push_back(prefix);
      st.joint_suffix_inputs.push_back(suffix);
      if (layer != kLayers - 1) prefix = alloc(prefix.dtype, prefix.shape);
      suffix = alloc(suffix.dtype, suffix.shape);
    } else {
      st.joint_prefix_inputs.push_back(copy_of(prefix));
      st.joint_suffix_inputs.push_back(copy_of(suffix));
    }
    const size_t mark = arena_.mark();
    JointCache cache;
    const bool keep = plan.joint_core[layer];
    joint_layer(st.joint_prefix_inputs.back(), st.joint_suffix_inputs.back(), prefix, suffix, layer, st, cache, true, keep,
                keep && plan.joint_mlp[layer], plan.joint_logits[layer]);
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
    st.final_modulation[blk] = time_linear(st.dense_conditions[blk], kExpertNorm, 3 * DE);
    st.final_normed[blk] = alloc(DType::BF16, {B, S, DE});
    st.pi[blk] = alloc(head_dtype, {B, S, A});
    {
      const size_t mark = arena_.mark();
      DTensor x_c = gather_block(suffix, blk);
      DTensor gate = alloc(DType::BF16, {B, DE});
      if (ada_norm_tree_) {
        DTensor inv = alloc(DType::F32, {B * S});
        ada_norm_rows(u16(x_c), f32(inv), st.final_modulation[blk], u16(st.final_normed[blk]), u16(gate), B, S, DE, false);
      } else {
        kernels::ada_rms_norm_bf16(u16(x_c), st.final_modulation[blk], u16(st.final_normed[blk]), u16(gate), kEps, B, S, DE);
      }
      // the action head runs in its weights' dtype (suffix_out.to(float32) ahead of an f32 head)
      action_head(st.final_normed[blk], st.pi[blk]);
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
    row_inv_rms_expert(u16(x_c), f32(inv), B * S, DE, false);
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
    DTensor h1 = time_linear(st.time_embedding[blk], "model.time_mlp_in", DE);
    DTensor a1 = alloc(h1.dtype, h1.shape);
    silu(h1, a1);
    DTensor h2 = time_linear(a1, "model.time_mlp_out", DE);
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
      if (layer_norm_tree_) {
        layer_norm_rows(u16(tower_out), static_cast<uint16_t*>(param(post_ln_w)), static_cast<uint16_t*>(param(post_ln_b)), u16(post), f32(mean), f32(inv),
                        kEps, BV * T, VD);
      } else {
        kernels::row_mean_inv_std(u16(tower_out), f32(mean), f32(inv), kEps, BV * T, VD);
        kernels::layer_norm_bf16(u16(tower_out), static_cast<uint16_t*>(param(post_ln_w)), static_cast<uint16_t*>(param(post_ln_b)), u16(post), kEps,
                                 BV * T, VD);
      }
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
        // lean where the GELU backward writes the GELU output (gelu_backward_one_pass_setting) and the attention keeps no
        // probabilities either way (the fused kernels): the recompute leaves the GELU pass to the backward
        const bool lean = gelu_backward_one_pass_setting() && fused_vision_attention_ && fused_temporal_attention_;
        siglip_layer(st.siglip_inputs[layer], h_out, BVl, layer, recomputed, false, lean);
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

}  // namespace pi05
}  // namespace flashrt_train
