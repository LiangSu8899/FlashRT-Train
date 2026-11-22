#include "models/qwen3_5/update.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

#include "kernels/kernels.h"

namespace flashrt_train::qwen3_5 {
namespace {

std::string layer_name(int64_t layer, const char* rest) { return "layers." + std::to_string(layer) + "." + rest; }

uint16_t to_bf16(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  u += 0x7fffu + ((u >> 16) & 1u);
  return static_cast<uint16_t>(u >> 16);
}

// c [m, n] fp32 (+)= a^T b, a [rows, m] and b [rows, n] bf16: a weight's gradient from the adjoint of a product's
// output and the product's input.
void weight_grad(Blas& blas, const uint16_t* a, int64_t m, const uint16_t* b, int64_t n, int64_t rows, float* c, bool accumulate = true) {
  blas.matmul(DType::BF16, DType::F32, true, a, rows, m, m, rows * m, false, b, rows, n, n, rows * n, c, n, m * n, 1, 1.0f, accumulate ? 1.0f : 0.0f);
}

// dx [rows, in] fp32 (+)= dy [rows, out] w [out, in]: a product's input adjoint, the fp32 sums kept.
void input_grad(Blas& blas, const uint16_t* dy, const uint16_t* w, float* dx, int64_t rows, int64_t in, int64_t out, bool accumulate) {
  blas.matmul(DType::BF16, DType::F32, false, dy, rows, out, out, rows * out, false, w, out, in, in, out * in, dx, in, rows * in, 1, 1.0f, accumulate ? 1.0f : 0.0f);
}

}  // namespace

Update::Update(Rollout& rollout) : rollout_(rollout) {
  if (rollout_.profile() != Profile::fp32_stream) throw std::runtime_error("update: the fp32_stream profile only");
  grads_.resize(rollout_.parts_.size());
  for (auto& owned : rollout_.parts_) {
    DeviceScope scope(owned->device);
    arenas_.push_back(std::make_unique<Arena>(size_t{256} << 20));
  }
}

Update::~Update() {
  for (auto& owned : rollout_.parts_) {
    DeviceScope scope(owned->device);
    grads_[static_cast<size_t>(owned->index)].clear();
    arenas_[static_cast<size_t>(owned->index)].reset();
  }
}

void Update::zero() {
  for (auto& owned : rollout_.parts_) {
    DeviceScope scope(owned->device);
    for (auto& [name, buffer] : grads_[static_cast<size_t>(owned->index)]) zero_device(buffer.data(), buffer.nbytes());
  }
}

float* Update::grad_buffer(Part& part, const std::string& name) {
  auto& grads = grads_[static_cast<size_t>(part.index)];
  auto it = grads.find(name);
  if (it == grads.end()) {
    const Param& p = part.param(name);
    it = grads.emplace(name, DeviceBuffer(static_cast<size_t>(numel(p.shape)) * 4)).first;
    zero_device(it->second.data(), it->second.nbytes());
  }
  return static_cast<float*>(it->second.data());
}

const float* Update::grad(int64_t share, const std::string& name) const {
  const auto& grads = grads_.at(static_cast<size_t>(share));
  const auto it = grads.find(name);
  return it == grads.end() ? nullptr : static_cast<const float*>(it->second.data());
}

std::vector<float> Update::grad_host(int64_t share, const std::string& name) const {
  const auto& grads = grads_.at(static_cast<size_t>(share));
  const auto it = grads.find(name);
  if (it == grads.end()) return {};
  DeviceScope scope(rollout_.parts_[static_cast<size_t>(share)]->device);
  cuda_synchronize();
  std::vector<float> host(it->second.nbytes() / 4);
  copy_device_to_host(host.data(), it->second.data(), it->second.nbytes());
  return host;
}

float* Update::floats(Part& part, int64_t n) { return static_cast<float*>(arena(part).alloc(static_cast<size_t>(n) * 4)); }
uint16_t* Update::halves(Part& part, int64_t n) { return static_cast<uint16_t*>(arena(part).alloc(static_cast<size_t>(n) * 2)); }

void Update::carry(Part& from, const void* src, Part& to, void* dst, size_t nbytes) {
  if (from.device == to.device) {
    DeviceScope scope(to.device);
    copy_device_to_device(dst, src, nbytes);
    return;
  }
  {
    DeviceScope scope(from.device);
    cuda_synchronize();
  }
  DeviceScope scope(to.device);
  copy_peer_async(dst, to.device, src, from.device, nbytes);
  cuda_synchronize();
}

const float* Update::head(const std::vector<float>& dense, const std::vector<int32_t>& rows, const std::vector<int64_t>& tokens, const std::vector<float>& values) {
  const Config& c = rollout_.config();
  const int64_t R = rollout_.rows(), H = c.hidden;
  const size_t P = rollout_.parts_.size();
  if (static_cast<int64_t>(dense.size()) != R || rows.size() != tokens.size() || rows.size() != values.size()) throw std::runtime_error("update: the head's arguments do not fit the last call");
  for (auto& a : arenas_) {
    DeviceScope scope(rollout_.parts_[static_cast<size_t>(&a - arenas_.data())]->device);
    a->release(0);
  }
  // every row's log sum exp over the shares' logits, in share order on the host
  std::vector<std::vector<float>> stats(P, std::vector<float>(static_cast<size_t>(2 * R)));
  for (auto& owned : rollout_.parts_) {
    Part& part = *owned;
    DeviceScope scope(part.device);
    float* o = floats(part, 2 * R);
    kernels::max_sum_exp_rows_f32(static_cast<const float*>(part.logits), o, o + R, R, part.vocab);
    cuda_synchronize();
    copy_device_to_host(stats[static_cast<size_t>(part.index)].data(), o, static_cast<size_t>(2 * R) * 4);
  }
  std::vector<float> lse(static_cast<size_t>(R));
  for (int64_t r = 0; r < R; ++r) {
    double top = -INFINITY, sum = 0.0;
    for (const auto& s : stats) top = std::max(top, static_cast<double>(s[static_cast<size_t>(r)]));
    for (const auto& s : stats) sum += static_cast<double>(s[static_cast<size_t>(R + r)]) * std::exp(static_cast<double>(s[static_cast<size_t>(r)]) - top);
    lse[static_cast<size_t>(r)] = static_cast<float>(top + std::log(sum));
  }
  Part& lead = rollout_.lead_part();
  float* g_final = nullptr;
  for (auto& owned : rollout_.parts_) {
    Part& part = *owned;
    DeviceScope scope(part.device);
    const float* z = static_cast<const float*>(part.logits);
    float* lse_d = floats(part, R);
    float* coef = floats(part, R);
    copy_host_to_device(lse_d, lse.data(), static_cast<size_t>(R) * 4);
    copy_host_to_device(coef, dense.data(), static_cast<size_t>(R) * 4);
    uint16_t* dz = halves(part, R * part.vocab);
    kernels::scaled_softmax_rows_f32_to_bf16(z, lse_d, coef, dz, R, part.vocab);
    // the listed places this share holds
    std::vector<int64_t> at;
    std::vector<uint16_t> put;
    for (size_t i = 0; i < rows.size(); ++i) {
      const int64_t t = tokens[i] - part.vocab_first;
      if (t < 0 || t >= part.vocab) continue;
      at.push_back(static_cast<int64_t>(rows[i]) * part.vocab + t);
      put.push_back(to_bf16(values[i]));
    }
    if (!at.empty()) {
      int64_t* at_d = static_cast<int64_t*>(arena(part).alloc(at.size() * 8));
      uint16_t* put_d = halves(part, static_cast<int64_t>(put.size()));
      copy_host_to_device(at_d, at.data(), at.size() * 8);
      copy_host_to_device(put_d, put.data(), put.size() * 2);
      kernels::put_values_bf16(dz, at_d, put_d, static_cast<int64_t>(put.size()));
    }
    // lm_head's gradient (the share's rows of it) and the share's part of the final states' adjoint
    weight_grad(*part.blas, dz, part.vocab, part.final, H, R, grad_buffer(part, "lm_head.weight"));
    float* g = floats(part, R * H);
    input_grad(*part.blas, dz, part.w("lm_head.weight"), g, R, H, part.vocab, false);
    if (part.index == 0) {
      g_final = g;
    } else {
      float* here = floats(lead, R * H);
      carry(part, g, lead, here, static_cast<size_t>(R * H) * 4);
      DeviceScope lead_scope(lead.device);
      kernels::add_f32(g_final, here, g_final, R * H);
    }
  }
  return g_final;
}

// The norm out = bf16(x inv (1 + w)) over the fp32 stream: g_x = g_through + the norm's input adjoint for g_out, the
// adjoint of its output.
void Update::norm_backward(const std::string& weight, const float* x, const float* g_out, const float* g_through, float* g_x) {
  const Config& c = rollout_.config();
  const int64_t R = rollout_.rows(), H = c.hidden;
  Part& lead = rollout_.lead_part();
  DeviceScope scope(lead.device);
  float* inv = floats(lead, R);
  float* dx = floats(lead, R * H);
  kernels::row_inv_rms_f32(x, inv, c.norm_eps, R, H);
  kernels::rms_norm_backward_f32(x, inv, static_cast<const float*>(lead.param(weight + ".f32").data.data()), g_out, dx, grad_buffer(lead, weight), R, H, true);
  if (g_through != nullptr) {
    kernels::add_f32(g_through, dx, g_x, R * H);
  } else {
    copy_device_to_device(g_x, dx, static_cast<size_t>(R * H) * 4);
  }
}

void Update::final_norm(const float* x, const float* g_final, float* g_x) {
  const size_t mark = arena(rollout_.lead_part()).mark();
  norm_backward("norm.weight", x, g_final, nullptr, g_x);
  DeviceScope scope(rollout_.lead_part().device);
  cuda_synchronize();
  arena(rollout_.lead_part()).release(mark);
}

void Update::mlp_half(int64_t layer, const float* x_mid, const float* g_out, float* g_mid) {
  const Config& c = rollout_.config();
  const int64_t R = rollout_.rows(), H = c.hidden;
  Part& lead = rollout_.lead_part();
  std::vector<size_t> marks;
  for (auto& owned : rollout_.parts_) marks.push_back(arena(*owned).mark());
  const std::string norm = layer_name(layer, "post_attention_layernorm.weight");
  float* g_h = nullptr;  // the adjoint of the half's input (the norm's output), fp32 sums of the shares'
  for (auto& owned : rollout_.parts_) {
    Part& part = *owned;
    const int64_t I = part.intermediate;
    // the stream and the adjoint on this share's device; the half's input and output adjoint in bf16
    const float* x = x_mid;
    const float* g = g_out;
    if (part.index != 0) {
      float* xs = floats(part, R * H);
      float* gs = floats(part, R * H);
      carry(lead, x_mid, part, xs, static_cast<size_t>(R * H) * 4);
      carry(lead, g_out, part, gs, static_cast<size_t>(R * H) * 4);
      x = xs, g = gs;
    }
    DeviceScope scope(part.device);
    float* inv = floats(part, R);
    uint16_t* h = halves(part, R * H);
    kernels::row_inv_rms_f32(x, inv, c.norm_eps, R, H);
    kernels::rms_norm_from_inv_f32_to_bf16(x, inv, static_cast<const float*>(part.param(norm + ".f32").data.data()), h, R, H);
    uint16_t* gy = halves(part, R * H);
    kernels::cast_f32_to_bf16(g, gy, R * H);
    // the half again: gate, up, act = bf16(bf16(silu(gate)) up)
    const uint16_t* wg = part.w(layer_name(layer, "mlp.gate_proj.weight"));
    const uint16_t* wu = part.w(layer_name(layer, "mlp.up_proj.weight"));
    const uint16_t* wd = part.w(layer_name(layer, "mlp.down_proj.weight"));
    uint16_t* gate = halves(part, R * I);
    uint16_t* up = halves(part, R * I);
    uint16_t* act = halves(part, R * I);
    rollout_.product(part, h, wg, gate, R, H, I, false);
    rollout_.product(part, h, wu, up, R, H, I, false);
    kernels::silu_mul_bf16(gate, up, act, R * I);
    // down [H, I]: its gradient, and the adjoint of act
    weight_grad(*part.blas, gy, H, act, I, R, grad_buffer(part, layer_name(layer, "mlp.down_proj.weight")));
    uint16_t* d_act = act;  // act is read no more after the gradient above is queued
    part.blas->linear_input_grad(DType::BF16, gy, wd, d_act, R, I, H);
    // act = s up with s = bf16(silu(gate)): d_up = d_act s, d_gate = silu'(gate) (d_act up)
    uint16_t* s = halves(part, R * I);
    kernels::silu_bf16(gate, s, R * I);
    uint16_t* d_up = s;
    kernels::mul_bf16(d_act, s, d_up, R * I);
    uint16_t* d_gate = up;
    kernels::mul_bf16(d_act, up, d_gate, R * I);
    kernels::silu_backward_bf16(gate, d_gate, d_gate, R * I);
    weight_grad(*part.blas, d_gate, I, h, H, R, grad_buffer(part, layer_name(layer, "mlp.gate_proj.weight")));
    weight_grad(*part.blas, d_up, I, h, H, R, grad_buffer(part, layer_name(layer, "mlp.up_proj.weight")));
    float* dh = floats(part, R * H);
    input_grad(*part.blas, d_gate, wg, dh, R, H, I, false);
    input_grad(*part.blas, d_up, wu, dh, R, H, I, true);
    if (part.index == 0) {
      g_h = dh;
    } else {
      float* here = floats(lead, R * H);
      carry(part, dh, lead, here, static_cast<size_t>(R * H) * 4);
      DeviceScope lead_scope(lead.device);
      kernels::add_f32(g_h, here, g_h, R * H);
    }
  }
  norm_backward(norm, x_mid, g_h, g_out, g_mid);
  for (auto& owned : rollout_.parts_) {
    DeviceScope scope(owned->device);
    cuda_synchronize();
    arena(*owned).release(marks[static_cast<size_t>(owned->index)]);
  }
}

void Update::attention_half(int64_t layer, const float* x_in, const float* g_mid, float* g_in) {
  const Config& c = rollout_.config();
  const int64_t R = rollout_.rows(), H = c.hidden, hd = c.head_dim, rot = c.rotary_dim();
  if (rollout_.sessions_ != 1 || std::count(rollout_.lengths_.begin(), rollout_.lengths_.end(), R) == 0) throw std::runtime_error("update: the dense attention backward takes a call that gave one empty session its rows");
  Part& lead = rollout_.lead_part();
  std::vector<size_t> marks;
  for (auto& owned : rollout_.parts_) marks.push_back(arena(*owned).mark());
  const std::string norm = layer_name(layer, "input_layernorm.weight");
  const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
  float* g_h = nullptr;
  for (auto& owned : rollout_.parts_) {
    Part& part = *owned;
    const int64_t Hq = part.heads, Hk = part.kv_heads, group = Hq / Hk, q_row = Hq * hd, kv_row = Hk * hd, pitch = 2 * q_row + 2 * kv_row;
    const float* x = x_in;
    const float* g = g_mid;
    if (part.index != 0) {
      float* xs = floats(part, R * H);
      float* gs = floats(part, R * H);
      carry(lead, x_in, part, xs, static_cast<size_t>(R * H) * 4);
      carry(lead, g_mid, part, gs, static_cast<size_t>(R * H) * 4);
      x = xs, g = gs;
    }
    DeviceScope scope(part.device);
    Blas& blas = *part.blas;
    // the half again, with the forward's kernels: the norm, the stacked projections, the rows' queries, keys and
    // values, the attention over the session's cache, the gate
    float* inv = floats(part, R);
    uint16_t* h = halves(part, R * H);
    kernels::row_inv_rms_f32(x, inv, c.norm_eps, R, H);
    kernels::rms_norm_from_inv_f32_to_bf16(x, inv, static_cast<const float*>(part.param(norm + ".f32").data.data()), h, R, H);
    uint16_t* gy = halves(part, R * H);
    kernels::cast_f32_to_bf16(g, gy, R * H);
    const uint16_t* w_in = part.w(layer_name(layer, "self_attn.in_proj"));
    uint16_t* stacked = halves(part, R * pitch);
    rollout_.product(part, h, w_in, stacked, R, H, pitch, false);
    uint16_t* q = halves(part, R * q_row);
    uint16_t* keys = halves(part, R * kv_row);
    uint16_t* values = halves(part, R * kv_row);
    std::vector<int32_t> identity(static_cast<size_t>(R));
    for (int64_t r = 0; r < R; ++r) identity[static_cast<size_t>(r)] = static_cast<int32_t>(r);
    int32_t* identity_d = static_cast<int32_t*>(arena(part).alloc(static_cast<size_t>(R) * 4));
    copy_host_to_device(identity_d, identity.data(), static_cast<size_t>(R) * 4);
    const float* cos = static_cast<const float*>(part.cos.data());
    const float* sin = static_cast<const float*>(part.sin.data());
    kernels::AttentionRows rows;
    rows.stacked = stacked;
    rows.pitch = pitch;
    rows.q_offset = 0;
    rows.k_offset = 2 * q_row;
    rows.v_offset = 2 * q_row + kv_row;
    rows.rows = R;
    rows.heads = Hq;
    rows.kv_heads = Hk;
    rows.head_dim = hd;
    rows.rot = rot;
    rows.q_weight = part.w(layer_name(layer, "self_attn.q_norm.weight"));
    rows.k_weight = part.w(layer_name(layer, "self_attn.k_norm.weight"));
    rows.cos = cos;
    rows.sin = sin;
    rows.eps = c.norm_eps;
    rows.q_out = q;
    rows.keys = keys;  // the rows' own, in row order (the session's cache holds the same)
    rows.values = values;
    rows.cache_at = identity_d;
    kernels::attention_rows_bf16(rows);
    uint16_t* att = halves(part, R * q_row);
    rollout_.attend(part, Hq, Hk, q, static_cast<const uint16_t*>(part.keys[static_cast<size_t>(layer)].data()),
                    static_cast<const uint16_t*>(part.values[static_cast<size_t>(layer)].data()), static_cast<const int32_t*>(part.block_table.data()),
                    static_cast<const int32_t*>(part.q_begin.data()), static_cast<const int32_t*>(part.seq_len.data()), rollout_.pieces_, rollout_.piece_tokens_max_,
                    rollout_.attention_bound(), att, nullptr, nullptr, 0);
    const uint16_t* gate = stacked + q_row;
    uint16_t* gated = halves(part, R * q_row);
    kernels::mul_sigmoid_rows_bf16(att, gate, pitch, gated, R, q_row);
    // the output projection [H, q_row] and the gate
    const uint16_t* wo = part.w(layer_name(layer, "self_attn.o_proj.weight"));
    weight_grad(blas, gy, H, gated, q_row, R, grad_buffer(part, layer_name(layer, "self_attn.o_proj.weight")));
    uint16_t* d_gated = gated;
    blas.linear_input_grad(DType::BF16, gy, wo, d_gated, R, q_row, H);
    float* d_att = floats(part, R * q_row);
    float* d_gate = floats(part, R * q_row);
    kernels::mul_sigmoid_backward_bf16(att, gate, pitch, d_gated, d_att, d_gate, R, q_row);
    // the attention, dense and head-major in fp32: P = softmax(scale q k^T) below the diagonal, out = P v
    auto heads_of = [&](const uint16_t* rows_bf16, int64_t heads) {
      float* r32 = floats(part, R * heads * hd);
      float* h32 = floats(part, R * heads * hd);
      kernels::cast_rows_bf16_to_f32(rows_bf16, heads * hd, r32, heads * hd, R, heads * hd);
      kernels::rows_to_heads_f32(r32, h32, 1, R, heads, hd);
      return h32;
    };
    const float* q32 = heads_of(q, Hq);
    const float* k32 = heads_of(keys, Hk);
    const float* v32 = heads_of(values, Hk);
    float* da32 = floats(part, R * q_row);
    kernels::rows_to_heads_f32(d_att, da32, 1, R, Hq, hd);
    const size_t head_bytes = static_cast<size_t>(R * hd) * 4;
    float* kx = floats(part, R * q_row);  // every query head's key / value head
    float* vx = floats(part, R * q_row);
    for (int64_t i = 0; i < Hq; ++i) {
      copy_device_to_device(kx + i * R * hd, k32 + (i / group) * R * hd, head_bytes);
      copy_device_to_device(vx + i * R * hd, v32 + (i / group) * R * hd, head_bytes);
    }
    float* P = floats(part, Hq * R * R);
    float* G = floats(part, Hq * R * R);
    blas.matmul(DType::F32, false, q32, R, hd, true, kx, R, hd, P, Hq);
    kernels::softmax_rows_causal_f32(P, scale, Hq, R);
    blas.matmul(DType::F32, false, da32, R, hd, true, vx, R, hd, G, Hq);  // the adjoint of P
    kernels::softmax_backward_rows_f32(P, G, Hq * R, R);                   // of the logits, before the scale
    float* dq32 = floats(part, R * q_row);
    float* dkx = floats(part, R * q_row);
    float* dvx = floats(part, R * q_row);
    blas.matmul(DType::F32, false, G, R, R, false, kx, R, hd, dq32, Hq, scale);
    blas.matmul(DType::F32, true, G, R, R, false, q32, R, hd, dkx, Hq, scale);
    blas.matmul(DType::F32, true, P, R, R, false, da32, R, hd, dvx, Hq);
    float* dk32 = floats(part, R * kv_row);
    float* dv32 = floats(part, R * kv_row);
    for (int64_t i = 0; i < Hq; ++i) {  // a key / value head's adjoint: its query heads', in head order
      float* dk = dk32 + (i / group) * R * hd;
      float* dv = dv32 + (i / group) * R * hd;
      if (i % group == 0) {
        copy_device_to_device(dk, dkx + i * R * hd, head_bytes);
        copy_device_to_device(dv, dvx + i * R * hd, head_bytes);
      } else {
        kernels::add_f32(dk, dkx + i * R * hd, dk, R * hd);
        kernels::add_f32(dv, dvx + i * R * hd, dv, R * hd);
      }
    }
    // back to rows; the rotation's transpose; the norms of the raw queries and keys
    float* dq = floats(part, R * q_row);
    float* dk = floats(part, R * kv_row);
    float* dv = floats(part, R * kv_row);
    kernels::heads_to_rows_f32(dq32, dq, 1, R, Hq, hd);
    kernels::heads_to_rows_f32(dk32, dk, 1, R, Hk, hd);
    kernels::heads_to_rows_f32(dv32, dv, 1, R, Hk, hd);
    kernels::partial_rotary_backward_f32(dq, cos, sin, R, Hq, hd, rot);
    kernels::partial_rotary_backward_f32(dk, cos, sin, R, Hk, hd, rot);
    auto head_norm_backward = [&](const std::string& weight, int64_t offset, int64_t heads, float* grad_out) {
      float* raw = floats(part, R * heads * hd);
      float* inv_h = floats(part, R * heads);
      float* w32 = floats(part, hd);
      float* out = floats(part, R * heads * hd);
      kernels::cast_rows_bf16_to_f32(stacked + offset, pitch, raw, heads * hd, R, heads * hd);
      kernels::row_inv_rms_f32(raw, inv_h, c.norm_eps, R * heads, hd);
      kernels::cast_bf16_to_f32(part.w(weight), w32, hd);
      kernels::rms_norm_backward_f32(raw, inv_h, w32, grad_out, out, grad_buffer(part, weight), R * heads, hd, true);
      return out;
    };
    const float* dq_raw = head_norm_backward(layer_name(layer, "self_attn.q_norm.weight"), 0, Hq, dq);
    const float* dk_raw = head_norm_backward(layer_name(layer, "self_attn.k_norm.weight"), 2 * q_row, Hk, dk);
    // the stacked projections' adjoint [query | gate | key | value], rounded to bf16 as their output is
    uint16_t* d_stacked = halves(part, R * pitch);
    kernels::cast_f32_to_bf16_rows(dq_raw, q_row, d_stacked, pitch, R, q_row);
    kernels::cast_f32_to_bf16_rows(d_gate, q_row, d_stacked + q_row, pitch, R, q_row);
    kernels::cast_f32_to_bf16_rows(dk_raw, kv_row, d_stacked + 2 * q_row, pitch, R, kv_row);
    kernels::cast_f32_to_bf16_rows(dv, kv_row, d_stacked + 2 * q_row + kv_row, pitch, R, kv_row);
    weight_grad(blas, d_stacked, pitch, h, H, R, grad_buffer(part, layer_name(layer, "self_attn.in_proj")));
    float* dh = floats(part, R * H);
    input_grad(blas, d_stacked, w_in, dh, R, H, pitch, false);
    if (part.index == 0) {
      g_h = dh;
    } else {
      float* here = floats(lead, R * H);
      carry(part, dh, lead, here, static_cast<size_t>(R * H) * 4);
      DeviceScope lead_scope(lead.device);
      kernels::add_f32(g_h, here, g_h, R * H);
    }
  }
  norm_backward(norm, x_in, g_h, g_mid, g_in);
  for (auto& owned : rollout_.parts_) {
    DeviceScope scope(owned->device);
    cuda_synchronize();
    arena(*owned).release(marks[static_cast<size_t>(owned->index)]);
  }
}

void Update::delta_half(int64_t layer, const float* x_in, const float* g_mid, float* g_in) {
  const Config& c = rollout_.config();
  const int64_t R = rollout_.rows(), H = c.hidden, W = c.conv_width;
  if (rollout_.sessions_ != 1 || std::count(rollout_.lengths_.begin(), rollout_.lengths_.end(), R) == 0) throw std::runtime_error("update: the plain delta backward takes a call that gave one empty session its rows");
  Part& lead = rollout_.lead_part();
  std::vector<size_t> marks;
  for (auto& owned : rollout_.parts_) marks.push_back(arena(*owned).mark());
  const std::string norm = layer_name(layer, "input_layernorm.weight");
  float* g_h = nullptr;
  for (auto& owned : rollout_.parts_) {
    Part& part = *owned;
    const int64_t KH = part.key_heads, VH = part.value_heads, vd = part.value_dim(), C = part.conv_channels(), pitch = C + vd + 2 * VH;
    const float* x = x_in;
    const float* g = g_mid;
    if (part.index != 0) {
      float* xs = floats(part, R * H);
      float* gs = floats(part, R * H);
      carry(lead, x_in, part, xs, static_cast<size_t>(R * H) * 4);
      carry(lead, g_mid, part, gs, static_cast<size_t>(R * H) * 4);
      x = xs, g = gs;
    }
    DeviceScope scope(part.device);
    Blas& blas = *part.blas;
    float* inv = floats(part, R);
    uint16_t* h = halves(part, R * H);
    kernels::row_inv_rms_f32(x, inv, c.norm_eps, R, H);
    kernels::rms_norm_from_inv_f32_to_bf16(x, inv, static_cast<const float*>(part.param(norm + ".f32").data.data()), h, R, H);
    uint16_t* gy = halves(part, R * H);
    kernels::cast_f32_to_bf16(g, gy, R * H);
    // the half again with the forward's kernels, one session from an empty history and state
    const uint16_t* w_in = part.w(layer_name(layer, "linear_attn.in_proj"));
    uint16_t* stacked = halves(part, R * pitch);
    rollout_.product(part, h, w_in, stacked, R, H, pitch, false);
    const uint16_t* z = stacked + C;
    const uint16_t* b = z + vd;
    const uint16_t* a = b + VH;
    std::vector<int32_t> small(static_cast<size_t>(R) + 4, 0);  // row_session [R] zeros | slot 0 | row_begin 0, R | commit R
    small[static_cast<size_t>(R) + 2] = static_cast<int32_t>(R);
    small[static_cast<size_t>(R) + 3] = static_cast<int32_t>(R);
    int32_t* small_d = static_cast<int32_t*>(arena(part).alloc(small.size() * 4));
    copy_host_to_device(small_d, small.data(), small.size() * 4);
    const int32_t* row_session = small_d;
    const int32_t* slot = small_d + R;
    const int32_t* row_begin = small_d + R + 1;
    const int32_t* commit = small_d + R + 3;
    const uint16_t* conv_w = part.w(layer_name(layer, "linear_attn.conv1d.weight"));
    uint16_t* carried = halves(part, C * (W - 1));
    zero_device(carried, static_cast<size_t>(C * (W - 1)) * 2);
    uint16_t* mixed = halves(part, R * C);
    kernels::CausalConv conv;
    conv.x = stacked;
    conv.x_pitch = pitch;
    conv.weight = conv_w;
    conv.carried = carried;
    conv.slot = slot;
    conv.row_session = row_session;
    conv.row_begin = row_begin;
    conv.commit = commit;
    conv.out = mixed;
    conv.sessions = 1;
    conv.rows = R;
    conv.channels = C;
    conv.width = W;
    kernels::causal_conv_silu_bf16(conv);
    const float* a_log = static_cast<const float*>(part.param(layer_name(layer, "linear_attn.A_log")).data.data());
    const float* dt_bias = static_cast<const float*>(part.param(layer_name(layer, "linear_attn.dt_bias")).data.data());
    const uint16_t* norm_w = part.w(layer_name(layer, "linear_attn.norm.weight"));
    float* state = floats(part, VH * 128 * 128);
    zero_device(state, static_cast<size_t>(VH * 128 * 128) * 4);
    uint16_t* core = halves(part, R * vd);
    kernels::GatedDeltaScan scan;
    scan.qkv = mixed;
    scan.a = a;
    scan.b = b;
    scan.z = z;
    scan.z_pitch = pitch;
    scan.gate_pitch = pitch;
    scan.a_log = a_log;
    scan.dt_bias = dt_bias;
    scan.norm_weight = norm_w;
    scan.state = state;
    scan.slot = slot;
    scan.row_begin = row_begin;
    scan.commit = commit;
    scan.out = core;
    scan.sessions = 1;
    scan.key_heads = KH;
    scan.value_heads = VH;
    scan.norm_eps = c.norm_eps;
    kernels::gated_delta_scan_bf16(scan);
    // the output projection [H, vd]
    const uint16_t* w_out = part.w(layer_name(layer, "linear_attn.out_proj.weight"));
    weight_grad(blas, gy, H, core, vd, R, grad_buffer(part, layer_name(layer, "linear_attn.out_proj.weight")));
    uint16_t* d_core = core;
    blas.linear_input_grad(DType::BF16, gy, w_out, d_core, R, vd, H);
    // the rule back through time
    float* history = floats(part, kernels::gated_delta_history_floats(R, VH));
    kernels::gated_delta_history_bf16(mixed, a, b, pitch, a_log, dt_bias, history, R, KH, VH);
    kernels::GatedDeltaBackward back;
    back.qkv = mixed;
    back.a = a;
    back.b = b;
    back.z = z;
    back.z_pitch = pitch;
    back.gate_pitch = pitch;
    back.a_log = a_log;
    back.dt_bias = dt_bias;
    back.norm_weight = norm_w;
    back.history = history;
    back.d_out = d_core;
    back.d_q = floats(part, R * VH * 128);
    back.d_k = floats(part, R * VH * 128);
    back.d_v = floats(part, R * vd);
    back.d_mixed = floats(part, R * C);
    back.d_z = floats(part, R * vd);
    back.d_b = floats(part, R * VH);
    back.d_a = floats(part, R * VH);
    back.d_norm = floats(part, VH * 128);
    back.d_a_log = floats(part, VH);
    back.d_dt_bias = floats(part, VH);
    back.rows = R;
    back.key_heads = KH;
    back.value_heads = VH;
    back.norm_eps = c.norm_eps;
    kernels::gated_delta_backward_bf16(back);
    float* g_norm = grad_buffer(part, layer_name(layer, "linear_attn.norm.weight"));
    for (int64_t i = 0; i < VH; ++i) kernels::add_f32(g_norm, back.d_norm + i * 128, g_norm, 128);
    float* g_a_log = grad_buffer(part, layer_name(layer, "linear_attn.A_log"));
    float* g_dt_bias = grad_buffer(part, layer_name(layer, "linear_attn.dt_bias"));
    kernels::add_f32(g_a_log, back.d_a_log, g_a_log, VH);
    kernels::add_f32(g_dt_bias, back.d_dt_bias, g_dt_bias, VH);
    // the convolution, then the stacked projections' adjoint [qkv | z | b | a], rounded to bf16 as their output is
    float* d_conv_in = floats(part, R * C);
    kernels::causal_conv_silu_backward_bf16(stacked, pitch, conv_w, back.d_mixed, d_conv_in, grad_buffer(part, layer_name(layer, "linear_attn.conv1d.weight")), R, C, W);
    uint16_t* d_stacked = halves(part, R * pitch);
    kernels::cast_f32_to_bf16_rows(d_conv_in, C, d_stacked, pitch, R, C);
    kernels::cast_f32_to_bf16_rows(back.d_z, vd, d_stacked + C, pitch, R, vd);
    kernels::cast_f32_to_bf16_rows(back.d_b, VH, d_stacked + C + vd, pitch, R, VH);
    kernels::cast_f32_to_bf16_rows(back.d_a, VH, d_stacked + C + vd + VH, pitch, R, VH);
    weight_grad(blas, d_stacked, pitch, h, H, R, grad_buffer(part, layer_name(layer, "linear_attn.in_proj")));
    float* dh = floats(part, R * H);
    input_grad(blas, d_stacked, w_in, dh, R, H, pitch, false);
    if (part.index == 0) {
      g_h = dh;
    } else {
      float* here = floats(lead, R * H);
      carry(part, dh, lead, here, static_cast<size_t>(R * H) * 4);
      DeviceScope lead_scope(lead.device);
      kernels::add_f32(g_h, here, g_h, R * H);
    }
  }
  norm_backward(norm, x_in, g_h, g_mid, g_in);
  for (auto& owned : rollout_.parts_) {
    DeviceScope scope(owned->device);
    cuda_synchronize();
    arena(*owned).release(marks[static_cast<size_t>(owned->index)]);
  }
}

void Update::embeddings(const std::vector<int64_t>& ids, const float* g) {
  const Config& c = rollout_.config();
  const int64_t R = rollout_.rows();
  if (static_cast<int64_t>(ids.size()) != R) throw std::runtime_error("update: one token per row of the last call");
  // the rows by token, a token's rows in row order
  std::vector<int64_t> order;
  for (int64_t r = 0; r < R; ++r)
    if (ids[static_cast<size_t>(r)] >= 0) order.push_back(r);
  std::stable_sort(order.begin(), order.end(), [&](int64_t a, int64_t b) { return ids[static_cast<size_t>(a)] < ids[static_cast<size_t>(b)]; });
  std::vector<int64_t> unique, offsets;
  for (size_t i = 0; i < order.size(); ++i) {
    const int64_t token = ids[static_cast<size_t>(order[i])];
    if (unique.empty() || unique.back() != token) {
      unique.push_back(token);
      offsets.push_back(static_cast<int64_t>(i));
    }
  }
  if (unique.empty()) return;
  offsets.push_back(static_cast<int64_t>(order.size()));
  const int64_t count = static_cast<int64_t>(unique.size());
  Part& lead = rollout_.lead_part();
  DeviceScope scope(lead.device);
  const size_t mark = arena(lead).mark();
  auto put = [&](const std::vector<int64_t>& v) {
    int64_t* d = static_cast<int64_t*>(arena(lead).alloc(v.size() * 8));
    copy_host_to_device(d, v.data(), v.size() * 8);
    return d;
  };
  const int64_t* unique_d = put(unique);
  const int64_t* offsets_d = put(offsets);
  const int64_t* order_d = put(order);
  const int64_t* count_d = put({count});
  kernels::embedding_backward_accumulate_f32(g, unique_d, offsets_d, order_d, grad_buffer(lead, "embed_tokens.weight"), count_d, count, c.hidden);
  cuda_synchronize();
  arena(lead).release(mark);
}

}  // namespace flashrt_train::qwen3_5
