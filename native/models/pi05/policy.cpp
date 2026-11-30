// The policy schedule: the training forward on the inference schedule (docs/POLICY.md). The prefix once per
// observation with its keys and values kept, the action expert per evaluation, the records a replay buffer holds,
// and the kept forward an on-policy update backpropagates through.
#include "models/pi05/step.h"

#include "models/pi05/step_internal.h"

namespace flashrt_train {
namespace pi05 {

using namespace arch;
using namespace internal;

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
  rms_norm_rows(u16(prefix_in), param_tensor(layer_name(kVlm, layer, "input_layernorm.weight")), u16(hn_p), f32(inv_p), kEps, B * R, DV);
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
  if (attention_stated_) {  // the compact layout's prefix rows: a sample's valid rows in their order
    kernels::gather_rows_index(ps.kc[layer].data, K_A, ps.k[layer].data, K_A, ps.key_index.as<int32_t>(), P, ps.key_count.as<int32_t>(), P, HD * 2, B);
    kernels::gather_rows_index(ps.vc[layer].data, K_A, ps.v[layer].data, K_A, ps.key_index.as<int32_t>(), P, ps.key_count.as<int32_t>(), P, HD * 2, B);
  }
  if (layer == kLayers - 1) return;  // the last layer's prefix output has no reader: only its keys and values are needed

  DTensor att_p = alloc(DType::BF16, {B, R, DV});
  {
    const size_t mark = arena_.mark();
    DTensor q_p = linear(hn_p, layer_name(kVlm, layer, "self_attn.q_proj"), false, H * HD);
    DTensor q_rot = alloc(DType::BF16, {B, R, H, HD});
    kernels::rope_bf16(u16(q_p), u16(cos_p), u16(sin_p), u16(q_rot), B, R, H, HD);
    if (attention_stated_) {  // every row over its sample's valid prefix keys
      attention_stated(q_rot.data, ps.kc[layer].data, ps.vc[layer].data, att_p.data, ps.key_count, B, R * H, R * H * HD, K_A * HD);
    } else {
      const DType logits_dtype = fp32_attention_logits_ ? DType::F32 : DType::BF16;
      const float att_scale = 1.0f / std::sqrt(static_cast<float>(HD));
      DTensor logits = alloc(logits_dtype, {B, R * H, K_P}), probs = alloc(DType::BF16, {B, R * H, K_P});
      blas_.matmul(DType::BF16, logits_dtype, false, q_rot.data, R * H, HD, HD, R * H * HD, true, ps.k[layer].data, K_A, HD, HD, K_A * HD, logits.data,
                   K_P, R * H * K_P, B);
      joint_softmax(logits, mask_p.as<uint8_t>(), probs, DTensor{}, att_scale, B, R, H, K_A, K_P, K_P32);
      blas_.matmul(DType::BF16, false, probs.data, R * H, K_A, K_P, R * H * K_P, false, ps.v[layer].data, K_A, HD, HD, K_A * HD, att_p.data, HD,
                   R * H * HD, B);
    }
    arena_.release(mark);
  }
  DTensor r1 = alloc(DType::BF16, {B, R, DV}), inv2 = alloc(DType::F32, {B * R}), hn2 = alloc(DType::BF16, {B, R, DV});
  {
    const size_t mark = arena_.mark();
    DTensor o = linear(att_p, layer_name(kVlm, layer, "self_attn.o_proj"), false, DV);
    kernels::add_bf16(u16(prefix_in), u16(o), u16(r1), r1.numel());
    arena_.release(mark);
  }
  rms_norm_rows(u16(r1), param_tensor(layer_name(kVlm, layer, "post_attention_layernorm.weight")), u16(hn2), f32(inv2), kEps, B * R, DV);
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
      geglu_rows(u16(gu), u16(gu) + kVlmMlp, 2 * kVlmMlp, u16(prod), kVlmMlp, n * R, kVlmMlp);
    } else {
      DTensor g_pre = alloc(DType::BF16, {n, R, kVlmMlp}), up = alloc(DType::BF16, {n, R, kVlmMlp});
      blas_.linear_bf16(x.data, operand_ptr(gate_w.name), nullptr, g_pre.data, n * R, DV, kVlmMlp);
      blas_.linear_bf16(x.data, operand_ptr(up_w.name), nullptr, up.data, n * R, DV, kVlmMlp);
      prod = g_pre;
      geglu(u16(g_pre), u16(up), u16(prod), prod.numel());
    }
    DTensor down = linear(prod, layer_name(kVlm, layer, "mlp.down_proj"), false, DV);
    kernels::add_bf16(u16(view(r1, s0 * R * DV, {n, R, DV})), u16(down), u16(view(prefix_out, s0 * R * DV, {n, R, DV})), n * R * DV);
    arena_.release(mark);
  }
}

void Step::policy_expert_layer(const DTensor& suffix_in, DTensor& suffix_out, int64_t layer, const DTensor& mod_in, const DTensor& mod2, PolicyState& ps,
                               JointCache* keep) {
  const int64_t B = suffix_in.shape[0], P = prefix_len(), S = config_.suffix_len, H = kHeads, HD = kHeadDim, DV = kVlmDim, DE = kExpertDim, K_A = P + S;
  const int64_t K_P = key_pitch(), K_P32 = probs_pitch(K_P);
  DTensor inv_in = alloc(DType::F32, {B * S}), hn = alloc(DType::BF16, {B, S, DE}), gate_in = alloc(DType::BF16, {B, DE});
  ada_norm_rows(u16(suffix_in), f32(inv_in), mod_in, u16(hn), u16(gate_in), B, S, DE, layer == 0);
  DTensor att_s = alloc(DType::BF16, {B, S, DV});
  // kept for the backward: the rotated queries in the joint layout the backward reads ([B, prefix + suffix, heads, 256],
  // the action rows written; the prefix rows are never read with a frozen prefix)
  DTensor q_kept = keep ? alloc(DType::BF16, {B, K_A, H, HD}) : DTensor{};
  // the stated attention's probabilities for the backward, written by this call (the output is the same bits with and
  // without them) when they fit next to the backward's peak, as a recompute's calls write them
  // (stated_probs_from_recompute_setting); else the backward runs the kernel again for them
  if (keep && attention_stated_ && stated_probs_from_recompute_setting()) {
    const size_t bytes = static_cast<size_t>(B * S * H) * static_cast<size_t>(K_P32 * 4 + K_P * 2);
    const size_t headroom = static_cast<size_t>(B * K_A * DV) * 2 * 8 + static_cast<size_t>(B * S * kExpertMlp) * 2 * 3 + (size_t{256} << 20);
    if (arena_.capacity() - arena_.used() >= bytes + headroom) {
      keep->w32_a = alloc(DType::F32, {B, S * H, K_P32});
      keep->w_a = alloc(DType::BF16, {B, S * H, K_P});
    }
  }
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
    if (attention_stated_) {  // the action rows right behind a sample's valid prefix keys, then every row over its sample's keys
      kernels::copy_rows_at(ps.kc[layer].data, K_A, k_rot.data, S, ps.key_count.as<int32_t>(), S, HD * 2, B);
      kernels::copy_rows_at(ps.vc[layer].data, K_A, v.data, S, ps.key_count.as<int32_t>(), S, HD * 2, B);
      if (keep && keep->w_a.data) {  // the backward's probabilities in the joint layout's columns, as its own call places them
        attention_stated(q_rot.data, ps.kc[layer].data, ps.vc[layer].data, att_s.data, ps.key_count_s, B, S * H, S * H * HD, K_A * HD, &keep->w32_a,
                         &keep->w_a, S, 0, 0, &ps.key_rank);
      } else {
        attention_stated(q_rot.data, ps.kc[layer].data, ps.vc[layer].data, att_s.data, ps.key_count_s, B, S * H, S * H * HD, K_A * HD);
      }
    } else {
      const DType logits_dtype = fp32_attention_logits_ ? DType::F32 : DType::BF16;
      const float att_scale = 1.0f / std::sqrt(static_cast<float>(HD));
      DTensor logits = alloc(logits_dtype, {B, S * H, K_P}), probs = alloc(DType::BF16, {B, S * H, K_P});
      blas_.matmul(DType::BF16, logits_dtype, false, q_rot.data, S * H, HD, HD, S * H * HD, true, ps.k[layer].data, K_A, HD, HD, K_A * HD, logits.data,
                   K_P, S * H * K_P, B);
      joint_softmax(logits, ps.mask_s.as<uint8_t>(), probs, DTensor{}, att_scale, B, S, H, K_A, K_P, K_P32);
      blas_.matmul(DType::BF16, false, probs.data, S * H, K_A, K_P, S * H * K_P, false, ps.v[layer].data, K_A, HD, HD, K_A * HD, att_s.data, HD,
                   S * H * HD, B);
    }
    arena_.release(mark);
  }
  DTensor o = linear(att_s, layer_name(kExpert, layer, "self_attn.o_proj"), false, DE);
  DTensor r1 = alloc(DType::BF16, {B, S, DE});
  gated_residual(u16(suffix_in), u16(o), u16(gate_in), u16(r1), B, S, DE);
  DTensor inv2 = alloc(DType::F32, {B * S}), hn2 = alloc(DType::BF16, {B, S, DE}), gate_post = alloc(DType::BF16, {B, DE});
  ada_norm_rows(u16(r1), f32(inv2), mod2, u16(hn2), u16(gate_post), B, S, DE, false);
  DTensor g_pre = linear(hn2, layer_name(kExpert, layer, "mlp.gate_proj"), false, kExpertMlp);
  DTensor up = linear(hn2, layer_name(kExpert, layer, "mlp.up_proj"), false, kExpertMlp);
  DTensor prod = alloc(DType::BF16, g_pre.shape);
  geglu(u16(g_pre), u16(up), u16(prod), prod.numel());
  DTensor down = linear(prod, layer_name(kExpert, layer, "mlp.down_proj"), false, DE);
  gated_residual(u16(r1), u16(down), u16(gate_post), u16(suffix_out), B, S, DE);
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
  if (attention_stated_) {
    ps.kc.resize(kLayers);
    ps.vc.resize(kLayers);
    for (int64_t layer = 0; layer < kLayers; ++layer) {
      ps.kc[layer] = alloc(DType::BF16, {B, K_A, HD});
      ps.vc[layer] = alloc(DType::BF16, {B, K_A, HD});
    }
    ps.key_count = alloc(DType::I32, {B});
    ps.key_count_s = alloc(DType::I32, {B});
    ps.key_index = alloc(DType::I32, {B, P});
    ps.key_rank = alloc(DType::I32, {B, P});
  }
}

// The stated attention's compact keys of a kept prefix: a sample's valid prefix columns, from the action tokens' mask.
void Step::policy_compact_keys(PolicyState& ps) {
  const int64_t B = ps.batch, P = prefix_len(), S = config_.suffix_len, K_P = key_pitch();
  kernels::compact_keys_u8(ps.mask_s.as<uint8_t>(), S * K_P, P, ps.key_index.as<int32_t>(), ps.key_rank.as<int32_t>(), P, ps.key_count.as<int32_t>(), B);
  kernels::add_to_counts(ps.key_count.as<int32_t>(), ps.key_count_s.as<int32_t>(), static_cast<int32_t>(S), B);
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
  if (attention_stated_) {  // the compact keys from the action tokens' mask, and the compact layout's prefix rows gathered by them
    policy_compact_keys(ps);
    for (int64_t layer = 0; layer < kLayers; ++layer) {
      kernels::gather_rows_index(ps.kc[layer].data, K_A, ps.k[layer].data, K_A, ps.key_index.as<int32_t>(), P, ps.key_count.as<int32_t>(), P, HD * 2, B);
      kernels::gather_rows_index(ps.vc[layer].data, K_A, ps.v[layer].data, K_A, ps.key_index.as<int32_t>(), P, ps.key_count.as<int32_t>(), P, HD * 2, B);
    }
  }
}

// A batch's tables from its masks (the attention allowed, the positions), built on the host: the prefix rows' masks
// over the keys and whether a row is a real token (its first R rows), the action rows' masks, every row's rotary
// tables.
void Step::policy_host_tables(const std::vector<uint8_t>& lang_masks, const std::vector<uint8_t>& image_masks, int64_t B, int64_t R,
                              std::vector<uint8_t>& host_p, std::vector<uint8_t>& host_s, std::vector<uint8_t>& host_valid,
                              std::vector<uint16_t>& cos_host, std::vector<uint16_t>& sin_host) {
  const int64_t P = prefix_len(), S = config_.suffix_len, HD = kHeadDim, K_A = P + S, K_P = key_pitch();
  const auto allowed = build_attention_allowed(lang_masks, B, config_, text_len_, 1, 0, image_masks);  // [B, K_A, K_A]
  const auto positions = build_position_ids(lang_masks, B, config_, text_len_, 1, 0, image_masks);     // [B, K_A]
  host_p.assign(static_cast<size_t>(B * R * K_P), 0);
  host_s.assign(static_cast<size_t>(B * S * K_P), 0);
  host_valid.assign(static_cast<size_t>(B * R), 0);
  for (int64_t b = 0; b < B; ++b) {
    const uint8_t* rows = allowed.data() + b * K_A * K_A;
    for (int64_t q = 0; q < R; ++q) host_valid[static_cast<size_t>(b * R + q)] = rows[q * K_A + q];  // a real token attends itself
    if (attention_stated_ && std::none_of(host_valid.begin() + b * R, host_valid.begin() + (b + 1) * R, [](uint8_t v) { return v != 0; })) {
      throw std::runtime_error("policy schedule: a sample without a real prefix token");
    }
    for (int64_t q = 0; q < R; ++q) std::copy_n(rows + q * K_A, K_A, host_p.data() + (b * R + q) * K_P);
    for (int64_t q = 0; q < S; ++q) std::copy_n(rows + (P + q) * K_A, K_A, host_s.data() + (b * S + q) * K_P);
  }
  // a token's table row depends on its position alone: one row per position, computed once, gathered per sample.
  // The positions run from -1 (the padding before a sample's first real token, an absent first camera: the training
  // forward's tables hold that position's row there too).
  if (static_cast<int64_t>(policy_rope_cos_.size()) < (K_A + 1) * HD) {
    std::vector<int64_t> every(K_A + 1);
    std::iota(every.begin(), every.end(), int64_t{-1});
    policy_rope_cos_.assign(static_cast<size_t>((K_A + 1) * HD), 0);
    policy_rope_sin_.assign(static_cast<size_t>((K_A + 1) * HD), 0);
    fill_rope_tables(every, 1, K_A + 1, 0, K_A + 1, policy_rope_cos_.data(), policy_rope_sin_.data(), rope_phase_f64_);
  }
  cos_host.assign(static_cast<size_t>(B * K_A * HD), 0);  // [B, prefix + suffix, HD]
  sin_host.assign(cos_host.size(), 0);
  for (int64_t b = 0; b < B; ++b) {
    for (int64_t t = 0; t < K_A; ++t) {
      const int64_t pos = positions[b * K_A + t];
      if (pos < -1 || pos >= K_A) throw std::runtime_error("policy schedule: position id outside the table");
      std::copy_n(policy_rope_cos_.data() + (pos + 1) * HD, HD, cos_host.data() + (b * K_A + t) * HD);
      std::copy_n(policy_rope_sin_.data() + (pos + 1) * HD, HD, sin_host.data() + (b * K_A + t) * HD);
    }
  }
}

void Step::policy_prefix(const StepInputs& in, PolicyState& ps, PolicyTables* tables) {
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
  if (!tables || !tables->ready) {
    std::vector<uint8_t> host_p, host_s, host_valid;
    std::vector<uint16_t> cos_host, sin_host;
    policy_host_tables(in.lang_masks, in.image_masks, B, R, host_p, host_s, host_valid, cos_host, sin_host);
    if (tables) {  // kept on the device for the calls that share these masks
      tables->mask_p = DeviceBuffer(host_p.size());
      tables->valid_p = DeviceBuffer(host_valid.size());
      tables->mask_s = DeviceBuffer(host_s.size());
      tables->rope_cos = DeviceBuffer(cos_host.size() * 2);
      tables->rope_sin = DeviceBuffer(sin_host.size() * 2);
      copy_host_to_device(tables->mask_p.data(), host_p.data(), host_p.size());
      copy_host_to_device(tables->valid_p.data(), host_valid.data(), host_valid.size());
      copy_host_to_device(tables->mask_s.data(), host_s.data(), host_s.size());
      copy_host_to_device(tables->rope_cos.data(), cos_host.data(), cos_host.size() * 2);
      copy_host_to_device(tables->rope_sin.data(), sin_host.data(), sin_host.size() * 2);
      tables->ready = true;
    } else {
      copy_host_to_device(mask_p.data, host_p.data(), host_p.size());
      copy_host_to_device(valid_p.data, host_valid.data(), host_valid.size());
      copy_host_to_device(ps.mask_s.data, host_s.data(), host_s.size());
      copy_host_to_device(ps.rope_cos.data, cos_host.data(), cos_host.size() * 2);
      copy_host_to_device(ps.rope_sin.data, sin_host.data(), sin_host.size() * 2);
    }
  }
  {
    if (tables) {  // the same bytes, from the device
      const auto take = [](const DTensor& dst, const DeviceBuffer& src) {
        if (static_cast<size_t>(dst.nbytes()) != src.nbytes()) throw std::runtime_error("policy schedule: the tables are another layout's");
        kernels::copy_rows(dst.data, static_cast<int64_t>(src.nbytes()), src.data(), static_cast<int64_t>(src.nbytes()), static_cast<int64_t>(src.nbytes()), 1);
      };
      take(mask_p, tables->mask_p);
      take(valid_p, tables->valid_p);
      take(ps.mask_s, tables->mask_s);
      take(ps.rope_cos, tables->rope_cos);
      take(ps.rope_sin, tables->rope_sin);
    }
    // the prefix rows and the action rows of the tables, each contiguous for its half's kernels
    copy_tokens(cos_p, R, 0, ps.rope_cos, K_A, 0, R, HD, B);
    copy_tokens(sin_p, R, 0, ps.rope_sin, K_A, 0, R, HD, B);
    copy_tokens(ps.rope_cos_s, S, 0, ps.rope_cos, K_A, P, S, HD, B);
    copy_tokens(ps.rope_sin_s, S, 0, ps.rope_sin, K_A, P, S, HD, B);
    if (attention_stated_) policy_compact_keys(ps);  // a sample's valid prefix columns, gathered compact by every layer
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

// The kept prefix from keys, values and the last layer's input computed elsewhere (an inference engine computing this
// schedule's arithmetic on the same layout): what policy_prefix leaves, its tables built from the masks as there.
void Step::policy_prefix_given(int64_t B, const void* keys, const void* values, int64_t layer_stride, const void* hidden, int64_t hidden_rows,
                               const std::vector<uint8_t>& lang_masks, const std::vector<uint8_t>& image_masks, PolicyState& ps) {
  if (frames() != 1 || soft_len() != 0) throw std::runtime_error("policy schedule: the plain tower without a soft prompt");
  if (B <= 0) throw std::runtime_error("policy schedule: batch must be positive");
  if (!keys || !values || !hidden) throw std::runtime_error("policy schedule: keys, values and the hidden state are required");
  if (static_cast<int64_t>(lang_masks.size()) != B * config_.text_tokens) throw std::runtime_error("policy schedule: lang_masks must be [batch, text_tokens]");
  if (!image_masks.empty() && static_cast<int64_t>(image_masks.size()) != B * config_.cameras) {
    throw std::runtime_error("policy schedule: image_masks must be [batch, cameras]");
  }
  NvtxRange range("policy.prefix_given");
  policy_allocate(B, ps);
  const size_t mark = arena_.mark();
  text_len_ = config_.text_tokens;
  const int64_t P = prefix_len(), S = config_.suffix_len, HD = kHeadDim, DV = kVlmDim, K_A = P + S;
  const int64_t kv = B * K_A * HD * 2;
  if (layer_stride < kv) throw std::runtime_error("policy schedule: a layer's keys take [batch, prefix + suffix, 256] bf16");
  // the hidden state's rows a sample: the prefix's first rows, every real token among them (the rows behind are padding)
  const int64_t R = hidden_rows;
  if (R < 1 || R > P) throw std::runtime_error("policy schedule: hidden_rows must be 1 .. prefix rows");
  std::vector<uint8_t> host_p, host_s, host_valid;
  std::vector<uint16_t> cos_host, sin_host;
  policy_host_tables(lang_masks, image_masks, B, P, host_p, host_s, host_valid, cos_host, sin_host);
  for (int64_t b = 0; b < B; ++b) {
    for (int64_t t = R; t < P; ++t) {
      if (host_valid[static_cast<size_t>(b * P + t)]) throw std::runtime_error("policy schedule: a real token behind hidden_rows");
    }
    std::copy_n(host_valid.begin() + b * P, R, host_valid.begin() + b * R);  // [B, R]
  }
  host_valid.resize(static_cast<size_t>(B * R));
  DTensor valid_p = alloc(DType::U8, {B, R});
  copy_host_to_device(valid_p.data, host_valid.data(), host_valid.size());
  copy_host_to_device(ps.mask_s.data, host_s.data(), host_s.size());
  copy_host_to_device(ps.rope_cos.data, cos_host.data(), cos_host.size() * 2);
  copy_host_to_device(ps.rope_sin.data, sin_host.data(), sin_host.size() * 2);
  copy_tokens(ps.rope_cos_s, S, 0, ps.rope_cos, K_A, P, S, HD, B);
  copy_tokens(ps.rope_sin_s, S, 0, ps.rope_sin, K_A, P, S, HD, B);
  for (int64_t layer = 0; layer < kLayers; ++layer) {
    kernels::copy_rows(ps.k[layer].data, kv, static_cast<const char*>(keys) + layer * layer_stride, kv, kv, 1);
    kernels::copy_rows(ps.v[layer].data, kv, static_cast<const char*>(values) + layer * layer_stride, kv, kv, 1);
  }
  kernels::masked_mean_tokens_bf16(static_cast<const uint16_t*>(hidden), valid_p.as<uint8_t>(), f32(ps.feature), B, R, DV);
  ps.has_feature = true;
  if (attention_stated_) policy_compact_keys(ps);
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
  // the distinct times in their first sample's order, and each sample's
  std::vector<float> distinct;
  std::vector<int64_t> index(static_cast<size_t>(B));
  for (int64_t b = 0; b < B; ++b) {
    const float t = times[static_cast<size_t>(b)];
    size_t u = 0;
    while (u < distinct.size() && std::memcmp(&distinct[u], &t, sizeof(float)) != 0) ++u;
    if (u == distinct.size()) distinct.push_back(t);
    index[static_cast<size_t>(b)] = static_cast<int64_t>(u);
  }
  if (time_rows_shared() && static_cast<int64_t>(distinct.size()) < B) {
    DTensor rows = alloc(policy_time_dtype(), {static_cast<int64_t>(distinct.size()), kExpertDim});
    policy_time_embedding(distinct, rows.data);
    int64_t* index_dev = static_cast<int64_t*>(arena_.alloc(static_cast<size_t>(B) * sizeof(int64_t)));
    copy_host_to_device(index_dev, index.data(), index.size() * sizeof(int64_t));
    policy_velocity_rows(ps, x, time_embedding, rows, index_dev, v, tape, nullptr, 0);
  } else {
    policy_velocity_rows(ps, x, time_embedding, time_embedding, nullptr, v, tape, nullptr, 0);
  }
  if (!tape) arena_.release(mark);  // a taped evaluation is freed by the caller's mark
}

bool Step::time_rows_shared() const {
  if (!time_path_ordered_) return false;  // a library product's algorithm follows its row count
  // an adapter's product is a library product: the adapters are keyed by the stored weight name
  const auto adapted = [&](const std::string& prefix) { return lora(weights_.get(prefix + ".weight").name) != nullptr; };
  if (adapted("model.time_mlp_in") || adapted("model.time_mlp_out")) return false;
  for (const auto& p : modulation_prefixes()) {
    if (adapted(p)) return false;
  }
  return true;
}

DTensor Step::spread_rows(const DTensor& distinct, const int64_t* index, int64_t repeat, int64_t rows) {
  if (!index && repeat == 1) return distinct;
  const int64_t width = distinct.shape.back() * static_cast<int64_t>(dtype_size(distinct.dtype));
  DTensor y = alloc(distinct.dtype, {rows, distinct.shape.back()});
  if (index) {
    kernels::gather_rows(y.data, distinct.data, index, rows, width);
  } else {
    kernels::repeat_rows(y.data, distinct.data, rows / repeat, repeat, width);
  }
  return y;
}

void Step::policy_velocity(PolicyState& ps, const DTensor& x, const DTensor& time_embedding, const DTensor& v, StepState* tape, const PolicyConditions* shared,
                           int step) {
  policy_velocity_rows(ps, x, time_embedding, time_embedding, nullptr, v, tape, shared, step);
}

// time_embedding: every sample's row; distinct: the rows the time path runs over (time_embedding itself, or the distinct
// times' rows with index placing them)
void Step::policy_velocity_rows(PolicyState& ps, const DTensor& x, const DTensor& time_embedding, const DTensor& distinct, const int64_t* index,
                                const DTensor& v, StepState* tape, const PolicyConditions* shared, int step) {
  const int64_t B = ps.batch, S = config_.suffix_len, DE = kExpertDim, DV = kVlmDim;
  if (B <= 0 || ps.k.size() != static_cast<size_t>(kLayers)) throw std::runtime_error("policy schedule: no prefix (policy_prefix first)");
  if (shared && (tape || shared->batch != B || step < 0 || step >= shared->steps || shared->modulation.size() != static_cast<size_t>(2 * kLayers + 1))) {
    throw std::runtime_error("policy schedule: the shared conditions are not this rollout's (or a taped evaluation)");
  }
  if (!shared && (time_embedding.dtype != policy_time_dtype() || time_embedding.numel() != B * DE)) {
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
  const DTensor x_in = action_operand(x);
  DTensor suffix = action_in(x_in);
  // the adaptive norms' modulations: this evaluation's rows of the schedule's, or every dense layer here in one call
  std::vector<DTensor> modulation;
  DTensor condition, dense_condition;
  if (shared) {
    for (const DTensor& all : shared->modulation) {
      modulation.push_back(DTensor{static_cast<char*>(all.data) + static_cast<size_t>(step) * static_cast<size_t>(B * 3 * DE) * dtype_size(all.dtype),
                                   {B, 3 * DE}, all.dtype});
    }
  } else {
    DTensor h1 = time_linear(distinct, "model.time_mlp_in", DE);
    silu(h1, h1);
    DTensor distinct_condition = time_linear(h1, "model.time_mlp_out", DE);
    silu(distinct_condition, distinct_condition);
    const DTensor distinct_dense = as_dtype(distinct_condition, compute_dtype(kExpertNorm));
    modulation = time_linears(distinct_dense, modulation_prefixes(), 3 * DE);
    for (DTensor& m : modulation) m = spread_rows(m, index, 1, B);  // each sample's rows
    if (tape) {  // every sample's rows where the tape keeps them (the backward reads them per sample)
      condition = spread_rows(distinct_condition, index, 1, B);
      dense_condition = distinct_dense.data == distinct_condition.data ? condition : spread_rows(distinct_dense, index, 1, B);
    }
  }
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
    tape->key_count = ps.key_count;
    tape->key_count_s = ps.key_count_s;
    tape->key_index = ps.key_index;
    tape->key_rank = ps.key_rank;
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
      policy_expert_layer(suffix, out, layer, modulation[2 * layer], modulation[2 * layer + 1], ps, &saved->joint[layer]);
      suffix = out;
      continue;
    }
    const size_t layer_mark = arena_.mark();
    policy_expert_layer(suffix, other, layer, modulation[2 * layer], modulation[2 * layer + 1], ps);
    arena_.release(layer_mark);
    std::swap(suffix, other);
  }
  // final adaptive norm and the action head (in its weights' dtype), the velocity out in fp32
  const DTensor final_modulation = modulation.back();
  DTensor normed = alloc(DType::BF16, {B, S, DE}), gate = alloc(DType::BF16, {B, DE});
  if (ada_norm_tree_) {
    DTensor inv = alloc(DType::F32, {B * S});
    ada_norm_rows(u16(suffix), f32(inv), final_modulation, u16(normed), u16(gate), B, S, DE, false);
  } else {
    kernels::ada_rms_norm_bf16(u16(suffix), final_modulation, u16(normed), u16(gate), kEps, B, S, DE);
  }
  const DType head_dtype = compute_dtype("model.action_out_proj");
  DTensor pi = alloc(head_dtype, {B, S, A});
  action_head(normed, pi);
  if (head_dtype == DType::F32) {
    kernels::copy_rows(v.data, static_cast<int64_t>(pi.nbytes()), pi.data, static_cast<int64_t>(pi.nbytes()), static_cast<int64_t>(pi.nbytes()), 1);
  } else {
    kernels::cast_bf16_to_f32(u16(pi), f32(v), pi.numel());
  }
  if (tape) {
    tape->suffix_final = suffix;
    tape->final_modulation = {final_modulation};
    tape->final_normed = {normed};
    tape->pi = {pi};
    return;  // the caller's mark frees the tape
  }
  arena_.release(mark);
}

bool Step::policy_fused() const {
  // the fused boundary computes the norm in the chunk order, or in the tree form's (policy_ada_norm_tree_bf16)
  return policy_fused_ && kernels::policy_fused_fits(1, kExpertDim, kHeadDim) &&
         compute_dtype(layer_name(kExpert, 0, "input_layernorm.dense")) == compute_dtype(kExpertNorm);
}

bool Step::policy_hoists() const { return blas_.invariant(); }

bool Step::policy_shares_conditions() const { return policy_hoists() || time_path_ordered_; }

PolicyConditions Step::policy_conditions(const DTensor& time_embedding, int steps, int64_t batch, bool shared) {
  const int64_t DE = kExpertDim, rows = static_cast<int64_t>(steps) * batch;
  if (steps <= 0 || batch <= 0 || time_embedding.dtype != policy_time_dtype() || time_embedding.numel() != rows * DE) {
    throw std::runtime_error("policy schedule: the time embeddings must be [steps * batch, expert dim] in the time MLP's dtype");
  }
  NvtxRange range("policy.conditions");
  // one row per sample whatever the number of evaluations: every linear here runs the algorithm of its per-evaluation call
  Blas::SampleScope scope(blas_, rows);
  DTensor te{time_embedding.data, {rows, DE}, time_embedding.dtype};
  int64_t repeat = 1;
  if (shared && batch > 1 && time_rows_shared()) {  // an evaluation's first row, its samples' rows copies of it
    const int64_t width = DE * static_cast<int64_t>(dtype_size(te.dtype));
    DTensor first = alloc(te.dtype, {static_cast<int64_t>(steps), DE});
    kernels::copy_rows(first.data, width, te.data, batch * width, width, steps);
    te = first;
    repeat = batch;
  }
  DTensor h1 = time_linear(te, "model.time_mlp_in", DE);
  silu(h1, h1);
  DTensor condition = time_linear(h1, "model.time_mlp_out", DE);
  silu(condition, condition);
  const DTensor dense_condition = as_dtype(condition, compute_dtype(kExpertNorm));
  PolicyConditions c;
  c.batch = batch;
  c.steps = steps;
  c.modulation = time_linears(dense_condition, modulation_prefixes(), 3 * DE);
  for (DTensor& m : c.modulation) m = spread_rows(m, nullptr, repeat, rows);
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
  const DTensor x_in = action_operand(x);
  const DTensor embedded = action_in(x_in);
  // the residual stream between two sublayers is never materialized by a launch of its own: a sublayer's output `y`
  // waits with the stream it adds to (`base`) and its gate for the next norm's launch, which writes the sum
  DTensor stream = alloc(DType::BF16, {B, S, DE}), r1 = alloc(DType::BF16, {B, S, DE}), down = alloc(DType::BF16, {B, S, DE});
  DTensor hn = alloc(DType::BF16, {B, S, DE}), att_s = alloc(DType::BF16, {B, S, DV});
  // a boundary: the gated residual (y not null) and the adaptive norm in one launch, in the form of the unfused calls
  // (the tree form: runs of 4 for the norm right behind the action projection, as ada_norm_rows reads it; else pairs)
  const auto boundary = [&](const uint16_t* bx, const uint16_t* by, const DTensor* gate, uint16_t* res, const DTensor& mod, uint16_t* out,
                            bool after_projection) {
    if (ada_norm_tree_) {
      kernels::policy_ada_norm_tree_bf16(bx, by, gate, res, mod, out, kEps, B, S, DE, gated_residual_one_rounding_, after_projection ? 4 : 2);
    } else {
      kernels::policy_ada_norm_bf16(bx, by, gate, res, mod, out, kEps, B, S, DE, gated_residual_one_rounding_);
    }
  };
  const DType logits_dtype = fp32_attention_logits_ ? DType::F32 : DType::BF16;
  const float att_scale = 1.0f / std::sqrt(static_cast<float>(HD));
  for (int64_t layer = 0; layer < kLayers; ++layer) {
    const size_t layer_mark = arena_.mark();
    const DTensor mod_in = modulation(static_cast<size_t>(2 * layer)), mod_post = modulation(static_cast<size_t>(2 * layer + 1));
    const uint16_t* in = u16(embedded);
    if (layer > 0) {  // the layer's input = the previous layer's r1 + its MLP output, gated by its post-attention modulation
      const DTensor gate_mod = modulation(static_cast<size_t>(2 * layer - 1));
      boundary(u16(r1), u16(down), &gate_mod, u16(stream), mod_in, u16(hn), false);
      in = u16(stream);
    } else {
      boundary(in, nullptr, nullptr, nullptr, mod_in, u16(hn), true);
    }
    {
      DTensor q = linear(hn, layer_name(kExpert, layer, "self_attn.q_proj"), false, H * HD);
      DTensor k = linear(hn, layer_name(kExpert, layer, "self_attn.k_proj"), false, HD);
      DTensor val = linear(hn, layer_name(kExpert, layer, "self_attn.v_proj"), false, HD);
      DTensor q_rot = alloc(DType::BF16, {B, S, H, HD});
      kernels::policy_rope_keys_bf16(u16(q), u16(k), u16(val), u16(ps.rope_cos_s), u16(ps.rope_sin_s), u16(q_rot), u16(ps.k[layer]), u16(ps.v[layer]), B,
                                     S, H, HD, K_A, P);
      if (attention_stated_) {
        kernels::copy_rows_at(ps.kc[layer].data, K_A, at(ps.k[layer], P * HD), K_A, ps.key_count.as<int32_t>(), S, HD * 2, B);
        kernels::copy_rows_at(ps.vc[layer].data, K_A, at(ps.v[layer], P * HD), K_A, ps.key_count.as<int32_t>(), S, HD * 2, B);
        attention_stated(q_rot.data, ps.kc[layer].data, ps.vc[layer].data, att_s.data, ps.key_count_s, B, S * H, S * H * HD, K_A * HD);
      } else {
        DTensor logits = alloc(logits_dtype, {B, S * H, K_P}), probs = alloc(DType::BF16, {B, S * H, K_P});
        blas_.matmul(DType::BF16, logits_dtype, false, q_rot.data, S * H, HD, HD, S * H * HD, true, ps.k[layer].data, K_A, HD, HD, K_A * HD, logits.data,
                     K_P, S * H * K_P, B);
        joint_softmax(logits, ps.mask_s.as<uint8_t>(), probs, DTensor{}, att_scale, B, S, H, K_A, K_P, K_P32);
        blas_.matmul(DType::BF16, false, probs.data, S * H, K_A, K_P, S * H * K_P, false, ps.v[layer].data, K_A, HD, HD, K_A * HD, att_s.data, HD,
                     S * H * HD, B);
      }
    }
    DTensor o = linear(att_s, layer_name(kExpert, layer, "self_attn.o_proj"), false, DE);
    DTensor hn2 = alloc(DType::BF16, {B, S, DE});
    boundary(in, u16(o), &mod_in, u16(r1), mod_post, u16(hn2), false);
    DTensor g_pre = linear(hn2, layer_name(kExpert, layer, "mlp.gate_proj"), false, kExpertMlp);
    DTensor up = linear(hn2, layer_name(kExpert, layer, "mlp.up_proj"), false, kExpertMlp);
    DTensor prod = alloc(DType::BF16, g_pre.shape);
    geglu(u16(g_pre), u16(up), u16(prod), prod.numel());
    linear_into(prod, layer_name(kExpert, layer, "mlp.down_proj"), false, down);
    arena_.release(layer_mark);
  }
  // the last layer's output and the final adaptive norm in one launch; the action head (in its weights' dtype), v in fp32
  const DTensor gate_mod = modulation(static_cast<size_t>(2 * kLayers - 1));
  boundary(u16(r1), u16(down), &gate_mod, u16(stream), modulation(static_cast<size_t>(2 * kLayers)), u16(hn), false);
  const DType head_dtype = compute_dtype("model.action_out_proj");
  DTensor pi = alloc(head_dtype, {B, S, A});
  action_head(hn, pi);
  if (head_dtype == DType::F32) {
    kernels::copy_rows(v.data, static_cast<int64_t>(pi.nbytes()), pi.data, static_cast<int64_t>(pi.nbytes()), static_cast<int64_t>(pi.nbytes()), 1);
  } else {
    kernels::cast_bf16_to_f32(u16(pi), f32(v), pi.numel());
  }
  arena_.release(mark);
}

}  // namespace pi05
}  // namespace flashrt_train
