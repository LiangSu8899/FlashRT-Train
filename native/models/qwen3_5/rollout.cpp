#include "models/qwen3_5/rollout.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <stdexcept>

#include "core/safetensors.h"
#include "kernels/kernels.h"

namespace flashrt_train::qwen3_5 {
namespace {

const char* const kPrefix = "model.language_model.";
constexpr int64_t kChunk = 1024;  // keys per partial result of the attention: part of its arithmetic

std::string layer_name(int64_t layer, const char* rest) { return "layers." + std::to_string(layer) + "." + rest; }

DeviceBuffer upload(const void* host, size_t nbytes) {
  DeviceBuffer b(nbytes);
  copy_host_to_device(b.data(), host, nbytes);
  return b;
}

template <typename T>
DeviceBuffer upload(const std::vector<T>& host) {
  return upload(host.data(), host.size() * sizeof(T));
}

// The fp32 parameters the Gated DeltaNet reads as they are.
bool kept_f32(const std::string& name) { return name.ends_with(".A_log") || name.ends_with(".dt_bias"); }

}  // namespace

Rollout::Rollout(const std::string& dir, int64_t max_sessions, int64_t max_len, int64_t layers, Profile profile)
    : config_(Config::load(dir)), profile_(profile), max_sessions_(max_sessions), max_len_(max_len), arena_(1 << 20), draft_arena_(1 << 20) {
  if (layers > 0) {
    if (layers > config_.layers) throw std::runtime_error("rollout: the checkpoint has fewer layers than asked for");
    config_.layers = layers;
    config_.full_attention.resize(static_cast<size_t>(layers));
  }
  if (max_len_ % block_size_ != 0) throw std::runtime_error("rollout: max_len must be a multiple of the cache block (256)");
  table_width_ = max_len_ / block_size_;
  // a row's result must not depend on the rows it is computed with: every linear runs the algorithm of one reference
  // row count. A rollout's calls are a few rows (decode, verify, a few sessions) and a few hundred (a turn's
  // observation), not a training batch's thousands; the algorithms cuBLASLt ranks first at kReferenceRows run those at
  // about the speed of each call's own first choice (tests/native/probe_pinned_gemm lists the candidates by shape).
  // Whatever replays a rollout bit for bit must use the same reference. FRT_TRAIN_LM_REFERENCE_ROWS overrides it.
  int64_t reference_rows = kReferenceRows;
  if (const char* rows = std::getenv("FRT_TRAIN_LM_REFERENCE_ROWS")) reference_rows = std::atoll(rows);
  blas_.set_invariant(true, reference_rows, Blas::kReferenceBatch);
  blas_.set_reference_width(0);
  load(dir);
  lengths_.assign(static_cast<size_t>(max_sessions_), 0);
  const Config& c = config_;
  keys_.resize(static_cast<size_t>(c.layers));
  values_.resize(keys_.size());
  carried_.resize(keys_.size());
  state_.resize(keys_.size());
  for (int64_t i = 0; i < c.layers; ++i) {
    if (c.full_attention[static_cast<size_t>(i)]) {
      const size_t nbytes = static_cast<size_t>(max_sessions_ * max_len_ * c.kv_heads * c.head_dim) * 2;
      keys_[static_cast<size_t>(i)] = DeviceBuffer(nbytes);
      values_[static_cast<size_t>(i)] = DeviceBuffer(nbytes);
    } else {
      carried_[static_cast<size_t>(i)] = DeviceBuffer(static_cast<size_t>(max_sessions_ * c.conv_channels() * (c.conv_width - 1)) * 2);
      state_[static_cast<size_t>(i)] = DeviceBuffer(static_cast<size_t>(max_sessions_ * c.value_heads * 128 * 128) * 4);
    }
  }
  has_draft_ = params_.count("mtp.fc.weight") != 0;
  if (has_draft_) {
    const size_t nbytes = static_cast<size_t>(max_sessions_ * max_len_ * c.kv_heads * c.head_dim) * 2;
    draft_keys_ = DeviceBuffer(nbytes);
    draft_values_ = DeviceBuffer(nbytes);
    last_final_ = DeviceBuffer(static_cast<size_t>(max_sessions_ * c.hidden) * 2);
    zero_device(last_final_.data(), last_final_.nbytes());
  }
  last_pos_.assign(static_cast<size_t>(max_sessions_), Pos{0, 0, 0});
  for (int32_t s = 0; s < max_sessions_; ++s) reset(s);
}

void Rollout::load(const std::string& dir) {
  std::vector<std::string> files;
  for (const auto& entry : std::filesystem::directory_iterator(dir)) {
    const std::string name = entry.path().filename().string();
    if ((name.starts_with("model") || name.starts_with("mtp")) && name.ends_with(".safetensors")) files.push_back(entry.path().string());
  }
  std::sort(files.begin(), files.end());
  if (files.empty()) throw std::runtime_error("rollout: no model*.safetensors in " + dir);
  for (const std::string& path : files) {
    SafetensorsFile file(path);
    for (const SafetensorsEntry& e : file.entries()) {
      std::string name;
      if (e.name == "lm_head.weight") {
        name = e.name;
      } else if (e.name.starts_with(kPrefix)) {
        name = e.name.substr(std::strlen(kPrefix));
      } else if (e.name.starts_with("mtp.")) {
        name = e.name;  // the draft head keeps its prefix
      } else {
        continue;  // the vision tower and anything else are not this step's
      }
      if (name.starts_with("layers.")) {
        const int64_t layer = std::strtoll(name.c_str() + 7, nullptr, 10);
        if (layer >= config_.layers) continue;
      }
      if (e.dtype != DType::BF16 && e.dtype != DType::F32) throw std::runtime_error("rollout: " + e.name + " is neither bf16 nor f32");
      const int64_t n = numel(e.shape);
      const DType want = kept_f32(name) ? DType::F32 : DType::BF16;
      std::vector<uint8_t> host(static_cast<size_t>(n) * dtype_size(want));
      if (e.dtype == want && want == DType::F32 && profile_ == Profile::fp32_stream) {
        // the host holds the parameter in bf16: its value there, widened
        const float* src = reinterpret_cast<const float*>(file.data(e));
        float* dst = reinterpret_cast<float*>(host.data());
        for (int64_t i = 0; i < n; ++i) dst[i] = bf16_to_f32(f32_to_bf16(src[i]));
      } else if (e.dtype == want) {
        std::memcpy(host.data(), file.data(e), host.size());
      } else if (want == DType::BF16) {
        const float* src = reinterpret_cast<const float*>(file.data(e));
        uint16_t* dst = reinterpret_cast<uint16_t*>(host.data());
        for (int64_t i = 0; i < n; ++i) dst[i] = f32_to_bf16(src[i]);
      } else {
        const uint16_t* src = reinterpret_cast<const uint16_t*>(file.data(e));
        float* dst = reinterpret_cast<float*>(host.data());
        for (int64_t i = 0; i < n; ++i) dst[i] = bf16_to_f32(src[i]);
      }
      if (name.ends_with("self_attn.q_proj.weight")) {
        // the projection gives every head its query and its gate, [head][query 256 | gate 256]: two matrices, so the
        // queries of a row are contiguous and the gates are
        const int64_t in = e.shape[1], hd = config_.head_dim;
        std::vector<uint8_t> query(static_cast<size_t>(config_.heads * hd * in) * 2), gate(query.size());
        for (int64_t h = 0; h < config_.heads; ++h) {
          std::memcpy(query.data() + static_cast<size_t>(h * hd * in) * 2, host.data() + static_cast<size_t>(h * 2 * hd * in) * 2, static_cast<size_t>(hd * in) * 2);
          std::memcpy(gate.data() + static_cast<size_t>(h * hd * in) * 2, host.data() + static_cast<size_t>((h * 2 + 1) * hd * in) * 2, static_cast<size_t>(hd * in) * 2);
        }
        const std::string base = name.substr(0, name.size() - std::strlen("weight"));
        params_[base + "query"] = Param{upload(query), {config_.heads * hd, in}, DType::BF16};
        params_[base + "gate"] = Param{upload(gate), {config_.heads * hd, in}, DType::BF16};
        continue;
      }
      if (profile_ == Profile::fp32_stream && (name.ends_with("layernorm.weight") || name == "norm.weight")) {
        // the norms over the fp32 stream take their weights widened
        std::vector<float> wide(static_cast<size_t>(n));
        const uint16_t* src = reinterpret_cast<const uint16_t*>(host.data());
        for (int64_t i = 0; i < n; ++i) wide[static_cast<size_t>(i)] = bf16_to_f32(src[i]);
        params_[name + ".f32"] = Param{upload(wide), e.shape, DType::F32};
      }
      params_[name] = Param{upload(host), e.shape, want};
    }
  }
  param("embed_tokens.weight");
  param("lm_head.weight");
  param("norm.weight");
}

const Param& Rollout::param(const std::string& name) const {
  const auto it = params_.find(name);
  if (it == params_.end()) throw std::runtime_error("rollout: the checkpoint has no " + name);
  return it->second;
}

void Rollout::reset(int32_t session) {
  const Config& c = config_;
  lengths_.at(static_cast<size_t>(session)) = 0;
  for (int64_t i = 0; i < c.layers; ++i) {
    if (c.full_attention[static_cast<size_t>(i)]) continue;
    const size_t carry = static_cast<size_t>(c.conv_channels() * (c.conv_width - 1)) * 2, state = static_cast<size_t>(c.value_heads * 128 * 128) * 4;
    zero_device(static_cast<char*>(carried_[static_cast<size_t>(i)].data()) + static_cast<size_t>(session) * carry, carry);
    zero_device(static_cast<char*>(state_[static_cast<size_t>(i)].data()) + static_cast<size_t>(session) * state, state);
  }
}

void Rollout::lap(const char* name) {
  if (!time_phases) return;
  cuda_synchronize();
  const auto now = std::chrono::steady_clock::now();
  if (name != nullptr) profile_seconds[name] += std::chrono::duration<double>(now - lap_start_).count();
  lap_start_ = now;
}

void Rollout::fork(int32_t from, int32_t to) {
  const Config& c = config_;
  if (from == to) return;
  const int64_t length = lengths_.at(static_cast<size_t>(from)), kv_row = c.kv_heads * c.head_dim;
  auto copy = [&](const DeviceBuffer& buffer, int64_t per_session, int64_t count) {  // bf16 elements
    if (count <= 0) return;
    uint16_t* base = static_cast<uint16_t*>(buffer.data());
    kernels::copy_rows(base + static_cast<int64_t>(to) * per_session, count * 2, base + static_cast<int64_t>(from) * per_session, count * 2, count * 2, 1);
  };
  for (int64_t i = 0; i < c.layers; ++i) {
    if (c.full_attention[static_cast<size_t>(i)]) {
      copy(keys_[static_cast<size_t>(i)], max_len_ * kv_row, length * kv_row);
      copy(values_[static_cast<size_t>(i)], max_len_ * kv_row, length * kv_row);
    } else {
      copy(carried_[static_cast<size_t>(i)], c.conv_channels() * (c.conv_width - 1), c.conv_channels() * (c.conv_width - 1));
      copy(state_[static_cast<size_t>(i)], c.value_heads * 128 * 128 * 2, c.value_heads * 128 * 128 * 2);  // fp32 words as pairs of bf16 elements
    }
  }
  if (has_draft_) {
    copy(draft_keys_, max_len_ * kv_row, length * kv_row);
    copy(draft_values_, max_len_ * kv_row, length * kv_row);
    copy(last_final_, c.hidden, c.hidden);
  }
  cuda_synchronize();
  lengths_.at(static_cast<size_t>(to)) = length;
  last_pos_.at(static_cast<size_t>(to)) = last_pos_.at(static_cast<size_t>(from));
}

uint16_t* Rollout::linear(const uint16_t* x, const std::string& weight, int64_t rows) {
  const Param& p = param(weight);
  uint16_t* y = alloc(rows, p.shape[0]);
  blas_.linear_bf16(x, p.data.data(), nullptr, y, rows, p.shape[1], p.shape[0]);
  return y;
}

void Rollout::attention_layer(int64_t layer, const uint16_t* h, uint16_t* out) {
  const Config& c = config_;
  const int64_t R = rows_, hd = c.head_dim, kv_row = c.kv_heads * hd;
  uint16_t* q = linear(h, layer_name(layer, "self_attn.q_proj.query"), R);
  const uint16_t* gate = linear(h, layer_name(layer, "self_attn.q_proj.gate"), R);
  uint16_t* k = linear(h, layer_name(layer, "self_attn.k_proj.weight"), R);
  const uint16_t* v = linear(h, layer_name(layer, "self_attn.v_proj.weight"), R);
  lap("attention: projections");
  kernels::rms_norm_bf16(q, w(layer_name(layer, "self_attn.q_norm.weight")), q, c.norm_eps, R * c.heads, hd);
  kernels::rms_norm_bf16(k, w(layer_name(layer, "self_attn.k_norm.weight")), k, c.norm_eps, R * c.kv_heads, hd);
  if (profile_ == Profile::fp32_stream) {
    const float* cos = static_cast<const float*>(cos_.data());
    const float* sin = static_cast<const float*>(sin_.data());
    kernels::partial_rotary_f32_bf16(q, cos, sin, R, c.heads, hd, c.rotary_dim());
    kernels::partial_rotary_f32_bf16(k, cos, sin, R, c.kv_heads, hd, c.rotary_dim());
  } else {
    const uint16_t* cos = static_cast<const uint16_t*>(cos_.data());
    const uint16_t* sin = static_cast<const uint16_t*>(sin_.data());
    kernels::partial_rotary_bf16(q, cos, sin, R, c.heads, hd, c.rotary_dim());
    kernels::partial_rotary_bf16(k, cos, sin, R, c.kv_heads, hd, c.rotary_dim());
  }

  // the rows' keys and values into their sessions' caches, then every row attends below its own limit
  uint16_t* keys = static_cast<uint16_t*>(keys_[static_cast<size_t>(layer)].data());
  uint16_t* values = static_cast<uint16_t*>(values_[static_cast<size_t>(layer)].data());
  for (int64_t s = 0; s < sessions_; ++s) {
    const int64_t first = row_begin_host_[static_cast<size_t>(s)], count = row_begin_host_[static_cast<size_t>(s) + 1] - first;
    const int64_t at = (static_cast<int64_t>(slot_host_[static_cast<size_t>(s)]) * max_len_ + lengths_[static_cast<size_t>(slot_host_[static_cast<size_t>(s)])]) * kv_row;
    kernels::copy_rows(keys + at, kv_row * 2, k + first * kv_row, kv_row * 2, kv_row * 2, count);
    kernels::copy_rows(values + at, kv_row * 2, v + first * kv_row, kv_row * 2, kv_row * 2, count);
  }
  lap("attention: norms, rotary, cache write");
  uint16_t* attended = alloc(R, c.heads * hd);
  attend(q, keys, values, static_cast<const int32_t*>(block_table_.data()), static_cast<const int32_t*>(q_begin_.data()),
         static_cast<const int32_t*>(seq_len_.data()), pieces_, piece_tokens_, total_keys_, attended);
  lap("attention: kernel");
  kernels::mul_sigmoid_bf16(attended, gate, attended, R * c.heads * hd);
  const Param& o = param(layer_name(layer, "self_attn.o_proj.weight"));
  blas_.linear_bf16(attended, o.data.data(), nullptr, out, R, o.shape[1], o.shape[0]);
  lap("attention: gate and output projection");
}

void Rollout::attend(const uint16_t* q, const uint16_t* keys, const uint16_t* values, const int32_t* block_table, const int32_t* q_begin,
                     const int32_t* seq_len, int64_t sequences, int64_t max_q, int64_t total_keys, uint16_t* out) {
  const Config& c = config_;
  const int64_t hd = c.head_dim, kv_row = c.kv_heads * hd, group = c.heads / c.kv_heads;
  const int64_t need = kernels::paged_attention_scratch_bytes(sequences, c.kv_heads, group, max_q, total_keys, kChunk);
  if (static_cast<int64_t>(scratch_.nbytes()) < need) {
    cuda_synchronize();  // nothing queued may still use the old scratch
    scratch_ = DeviceBuffer(static_cast<size_t>(need));
  }
  kernels::PagedAttention p;
  p.q = q;
  p.out = out;
  p.k = keys;
  p.v = values;
  p.block_stride = block_size_ * kv_row;
  p.head_stride = hd;
  p.slot_stride = kv_row;
  p.block_table = block_table;
  p.q_begin = q_begin;
  p.seq_len = seq_len;
  p.sequences = sequences;
  p.table_width = table_width_;
  p.block_size = block_size_;
  p.q_heads = c.heads;
  p.kv_heads = c.kv_heads;
  p.head_dim = hd;
  p.max_q = max_q;
  p.max_total_keys = total_keys;
  p.chunk = kChunk;
  p.scale = 1.0f / std::sqrt(static_cast<float>(hd));
  p.scratch = scratch_.data();
  p.scratch_bytes = static_cast<int64_t>(scratch_.nbytes());
  p.stream = compute_stream();
  kernels::paged_attention_bf16(p);
}

void Rollout::rotary_tables(const std::vector<Pos>& pos, std::vector<uint16_t>* cos16, std::vector<uint16_t>* sin16, std::vector<float>* cos32,
                            std::vector<float>* sin32) const {
  const Config& c = config_;
  const int64_t rot = c.rotary_dim(), half = rot / 2;
  std::vector<float> inv_freq(static_cast<size_t>(half));
  for (int64_t i = 0; i < half; ++i) inv_freq[static_cast<size_t>(i)] = 1.0f / std::pow(static_cast<float>(c.rope_theta), static_cast<float>(2 * i) / static_cast<float>(rot));
  for (const Pos& p : pos) {
    // frequency i belongs to the axis mrope_section interleaves it to: h at 1, 4, .. below 3 * section[1], w at
    // 2, 5, .. below 3 * section[2], t elsewhere
    for (int rep = 0; rep < 2; ++rep) {
      for (int64_t i = 0; i < half; ++i) {
        int axis = 0;
        if (i % 3 == 1 && i < 3 * c.mrope_section[1]) axis = 1;
        if (i % 3 == 2 && i < 3 * c.mrope_section[2]) axis = 2;
        const float angle = inv_freq[static_cast<size_t>(i)] * static_cast<float>(p[static_cast<size_t>(axis)]);
        if (cos32 != nullptr) {
          cos32->push_back(std::cos(angle));
          sin32->push_back(std::sin(angle));
        } else {
          cos16->push_back(f32_to_bf16(std::cos(angle)));
          sin16->push_back(f32_to_bf16(std::sin(angle)));
        }
      }
    }
  }
}

void Rollout::delta_layer(int64_t layer, const uint16_t* h, uint16_t* out) {
  const Config& c = config_;
  const int64_t R = rows_;
  const uint16_t* qkv = linear(h, layer_name(layer, "linear_attn.in_proj_qkv.weight"), R);
  const uint16_t* z = linear(h, layer_name(layer, "linear_attn.in_proj_z.weight"), R);
  const uint16_t* b = linear(h, layer_name(layer, "linear_attn.in_proj_b.weight"), R);
  const uint16_t* a = linear(h, layer_name(layer, "linear_attn.in_proj_a.weight"), R);
  const int32_t* slot = static_cast<const int32_t*>(slot_.data());
  const int32_t* row_begin = static_cast<const int32_t*>(row_begin_.data());
  const int32_t* commit = static_cast<const int32_t*>(commit_.data());
  lap("delta: projections");
  uint16_t* mixed = alloc(R, c.conv_channels());
  kernels::causal_conv_silu_bf16(qkv, w(layer_name(layer, "linear_attn.conv1d.weight")), static_cast<uint16_t*>(carried_[static_cast<size_t>(layer)].data()),
                                 slot, static_cast<const int32_t*>(row_session_.data()), row_begin, commit, mixed, sessions_, R,
                                 c.conv_channels(), c.conv_width);
  lap("delta: convolution");
  uint16_t* core = alloc(R, c.value_dim());
  kernels::GatedDeltaScan g;
  g.qkv = mixed;
  g.a = a;
  g.b = b;
  g.z = z;
  g.a_log = static_cast<const float*>(param(layer_name(layer, "linear_attn.A_log")).data.data());
  g.dt_bias = static_cast<const float*>(param(layer_name(layer, "linear_attn.dt_bias")).data.data());
  g.norm_weight = w(layer_name(layer, "linear_attn.norm.weight"));
  g.state = static_cast<float*>(state_[static_cast<size_t>(layer)].data());
  g.slot = slot;
  g.row_begin = row_begin;
  g.commit = commit;
  g.out = core;
  g.sessions = sessions_;
  g.key_heads = c.key_heads;
  g.value_heads = c.value_heads;
  g.norm_eps = c.norm_eps;
  kernels::gated_delta_scan_bf16(g);
  lap("delta: rule");
  const Param& o = param(layer_name(layer, "linear_attn.out_proj.weight"));
  blas_.linear_bf16(core, o.data.data(), nullptr, out, R, o.shape[1], o.shape[0]);
  lap("delta: output projection");
}

void Rollout::append(const std::vector<SessionRows>& rows) {
  const Config& c = config_;
  lap(nullptr);
  sessions_ = static_cast<int64_t>(rows.size());
  rows_ = 0;
  row_begin_host_.assign(1, 0);
  slot_host_.clear();
  std::vector<int32_t> row_session, commit, q_begin(1, 0), seq_len, block_table;
  std::vector<int64_t> ids;
  std::vector<int32_t> given_rows;
  std::vector<uint8_t> given;
  const size_t given_row_bytes = static_cast<size_t>(c.hidden) * (profile_ == Profile::fp32_stream ? 4 : 2);
  const int64_t group = c.heads / c.kv_heads;
  piece_tokens_ = std::max<int64_t>(1, 64 / group);  // rows of an attention block: tokens x the group's heads <= 64
  pieces_ = 0;
  total_keys_ = 0;
  const bool stream = profile_ == Profile::fp32_stream;
  std::vector<uint16_t> cos_host, sin_host;
  std::vector<float> cos_wide, sin_wide;
  std::vector<int64_t> before;
  row_seq_host_.clear();
  row_pos_host_.clear();
  row_slot_host_.clear();
  for (size_t s = 0; s < rows.size(); ++s) {
    const SessionRows& r = rows[s];
    if (r.session < 0 || r.session >= max_sessions_) throw std::runtime_error("rollout: session out of range");
    if (std::find(slot_host_.begin(), slot_host_.end(), r.session) != slot_host_.end()) throw std::runtime_error("rollout: a session appears twice in a call");
    const int64_t length = lengths_[static_cast<size_t>(r.session)];
    if (r.count <= 0 || length + r.count > max_len_) throw std::runtime_error("rollout: a session's rows do not fit its context");
    slot_host_.push_back(r.session);
    before.push_back(length);
    if (r.commit > r.count) throw std::runtime_error("rollout: more committed rows than rows");
    commit.push_back(static_cast<int32_t>(r.commit < 0 ? r.count : r.commit));
    for (int64_t t = 0; t < r.count; ++t) {
      row_session.push_back(static_cast<int32_t>(s));
      ids.push_back(r.ids[t]);
      if (r.embed_at != nullptr && r.embed_at[t] >= 0) {
        given_rows.push_back(static_cast<int32_t>(rows_ + t));
        const uint8_t* src = static_cast<const uint8_t*>(r.embeds) + static_cast<size_t>(r.embed_at[t]) * given_row_bytes;
        given.insert(given.end(), src, src + given_row_bytes);
      }
      row_seq_host_.push_back(length + t);
      row_pos_host_.push_back(Pos{r.pos[t], r.pos[r.count + t], r.pos[2 * r.count + t]});
      row_slot_host_.push_back(r.session);
    }
    // the attention takes a few query tokens per sequence: a session's rows go in as consecutive pieces over the
    // same cache, each seeing the keys up to its last token
    for (int64_t from = 0; from < r.count; from += piece_tokens_) {
      const int64_t to = std::min(r.count, from + piece_tokens_);
      q_begin.push_back(q_begin.back() + static_cast<int32_t>(to - from));
      seq_len.push_back(static_cast<int32_t>(length + to));
      total_keys_ += length + to;
      for (int64_t j = 0; j < table_width_; ++j) block_table.push_back(static_cast<int32_t>(r.session * table_width_ + j));
      ++pieces_;
    }
    rows_ += r.count;
    row_begin_host_.push_back(static_cast<int32_t>(rows_));
  }
  const int64_t R = rows_;
  if (stream) {
    rotary_tables(row_pos_host_, nullptr, nullptr, &cos_wide, &sin_wide);
  } else {
    rotary_tables(row_pos_host_, &cos_host, &sin_host, nullptr, nullptr);
  }
  slot_ = upload(slot_host_);
  row_session_ = upload(row_session);
  row_begin_ = upload(row_begin_host_);
  commit_ = upload(commit);
  q_begin_ = upload(q_begin);
  seq_len_ = upload(seq_len);
  block_table_ = upload(block_table);
  cos_ = stream ? upload(cos_wide) : upload(cos_host);
  sin_ = stream ? upload(sin_wide) : upload(sin_host);
  ids_ = upload(ids);

  // activations of the call: a bump arena sized for it (a layer's buffers are released when the layer is done)
  const int64_t widest = std::max({c.hidden, c.intermediate, c.conv_channels(), c.heads * c.head_dim, c.vocab});
  const size_t need = static_cast<size_t>(R) * static_cast<size_t>(8 * c.hidden + 12 * widest + 2 * c.vocab + 8) * 2 + (1u << 20);
  arena_.release(0);
  if (arena_.capacity() < need) arena_.resize(need);

  lap("call: host arrays and uploads");
  // the residual stream x: bf16, or fp32 with the embedding widened
  uint16_t* x = alloc(R, c.hidden);
  kernels::embedding_gather_bf16(w("embed_tokens.weight"), static_cast<const int64_t*>(ids_.data()), x, R, c.hidden);
  float* xf = nullptr;
  float* inv = nullptr;
  if (stream) {
    xf = static_cast<float*>(arena_.alloc(static_cast<size_t>(R * c.hidden) * 4));
    inv = static_cast<float*>(arena_.alloc(static_cast<size_t>(R) * 4));
    kernels::cast_bf16_to_f32(x, xf, R * c.hidden);
  }
  if (!given_rows.empty()) {
    const DeviceBuffer index = upload(given_rows), rows_given = upload(given);
    if (stream) {
      kernels::scatter_rows_f32(xf, static_cast<const int32_t*>(index.data()), static_cast<const float*>(rows_given.data()),
                                static_cast<int64_t>(given_rows.size()), c.hidden);
      if (has_draft_) {  // the draft head reads the rows' embeddings in bf16
        std::vector<uint16_t> rounded(given.size() / 4);
        const float* wide = reinterpret_cast<const float*>(given.data());
        for (size_t i = 0; i < rounded.size(); ++i) rounded[i] = f32_to_bf16(wide[i]);
        const DeviceBuffer rows_rounded = upload(rounded);
        kernels::scatter_rows_bf16(x, static_cast<const int32_t*>(index.data()), static_cast<const uint16_t*>(rows_rounded.data()),
                                   static_cast<int64_t>(given_rows.size()), c.hidden);
        cuda_synchronize();
      }
    } else {
      kernels::scatter_rows_bf16(x, static_cast<const int32_t*>(index.data()), static_cast<const uint16_t*>(rows_given.data()),
                                 static_cast<int64_t>(given_rows.size()), c.hidden);
    }
    cuda_synchronize();  // the uploads are freed on leaving the scope
  }
  const DType stream_dtype = stream ? DType::F32 : DType::BF16;
  const void* stream_ptr = stream ? static_cast<const void*>(xf) : static_cast<const void*>(x);
  // a norm of the stream into bf16; a bf16 layer output added to the stream
  auto norm = [&](const std::string& weight, uint16_t* out) {
    if (stream) {
      kernels::row_inv_rms_f32(xf, inv, c.norm_eps, R, c.hidden);
      kernels::rms_norm_from_inv_f32_to_bf16(xf, inv, static_cast<const float*>(param(weight + ".f32").data.data()), out, R, c.hidden);
    } else {
      kernels::rms_norm_bf16(x, w(weight), out, c.norm_eps, R, c.hidden);
    }
  };
  auto add = [&](const uint16_t* y) {
    if (stream) {
      kernels::add_f32_bf16(xf, y, xf, R * c.hidden);
    } else {
      kernels::add_bf16(x, y, x, R * c.hidden);
    }
  };
  if (has_draft_) {
    embed_ = stream ? x : alloc(R, c.hidden);  // the bf16 stream is overwritten by the layers: a copy of its start
    if (!stream) kernels::copy_rows(embed_, c.hidden * 2, x, c.hidden * 2, c.hidden * 2, R);
  }
  if (tap) tap("embed", stream_ptr, stream_dtype, R, c.hidden);
  uint16_t* h = alloc(R, c.hidden);
  uint16_t* mix = alloc(R, c.hidden);
  lap("call: embedding");
  for (int64_t i = 0; i < c.layers; ++i) {
    const size_t mark = arena_.mark();
    norm(layer_name(i, "input_layernorm.weight"), h);
    lap("layer: norms and residual adds");
    if (c.full_attention[static_cast<size_t>(i)]) {
      attention_layer(i, h, mix);
    } else {
      delta_layer(i, h, mix);
    }
    if (tap) tap("mix_" + std::to_string(i), mix, DType::BF16, R, c.hidden);
    add(mix);
    norm(layer_name(i, "post_attention_layernorm.weight"), h);
    lap("layer: norms and residual adds");
    uint16_t* gate = linear(h, layer_name(i, "mlp.gate_proj.weight"), R);
    const uint16_t* up = linear(h, layer_name(i, "mlp.up_proj.weight"), R);
    lap("mlp: gate and up projections");
    kernels::silu_bf16(gate, gate, R * c.intermediate);
    kernels::mul_bf16(gate, up, gate, R * c.intermediate);
    lap("mlp: activation");
    const Param& down = param(layer_name(i, "mlp.down_proj.weight"));
    blas_.linear_bf16(gate, down.data.data(), nullptr, mix, R, down.shape[1], down.shape[0]);
    lap("mlp: down projection");
    add(mix);
    if (tap) tap("layer_" + std::to_string(i), stream_ptr, stream_dtype, R, c.hidden);
    arena_.release(mark);  // the next layer's launches queue behind this layer's on the one stream: no wait
    lap("layer: norms and residual adds");
  }
  final_ = alloc(R, c.hidden);
  norm("norm.weight", final_);
  if (tap) tap("final", final_, DType::BF16, R, c.hidden);
  if (stream) {
    // bf16 operands, the fp32 accumulator kept
    logits_ = arena_.alloc(static_cast<size_t>(R * c.vocab) * 4);
    blas_.matmul(DType::BF16, DType::F32, false, final_, R, c.hidden, c.hidden, R * c.hidden, true, w("lm_head.weight"), c.vocab, c.hidden, c.hidden,
                 c.vocab * c.hidden, logits_, c.vocab, R * c.vocab, 1);
  } else {
    logits_ = linear(final_, "lm_head.weight", R);
  }
  if (tap) tap("logits", logits_, logits_dtype(), R, c.vocab);
  lap("call: final norm and head");
  if (has_draft_) {
    draft_fill_call(rows, before);
    for (size_t s = 0; s < rows.size(); ++s) {
      const int64_t kept = rows[s].commit < 0 ? rows[s].count : rows[s].commit;
      if (kept <= 0) continue;
      const int64_t last = row_begin_host_[s] + kept - 1;
      kernels::copy_rows(static_cast<uint16_t*>(last_final_.data()) + static_cast<int64_t>(rows[s].session) * c.hidden, c.hidden * 2, final_ + last * c.hidden,
                         c.hidden * 2, c.hidden * 2, 1);
      last_pos_[static_cast<size_t>(rows[s].session)] = row_pos_host_[static_cast<size_t>(last)];
    }
  }
  cuda_synchronize();
  lap("call: the draft head's keys and values of the committed rows");
  for (size_t s = 0; s < rows.size(); ++s) lengths_[static_cast<size_t>(rows[s].session)] += rows[s].commit < 0 ? rows[s].count : rows[s].commit;
}

std::vector<int64_t> Rollout::sample(const std::vector<uint64_t>& seeds, const std::vector<int64_t>& positions, float temperature) {
  if (static_cast<int64_t>(seeds.size()) != rows_ || static_cast<int64_t>(positions.size()) != rows_) throw std::runtime_error("rollout: one seed and one position per row of the last call");
  const DeviceBuffer seed = upload(seeds), position = upload(positions), temp = upload(std::vector<float>(static_cast<size_t>(rows_), temperature));
  DeviceBuffer out(static_cast<size_t>(rows_) * 8);
  if (logits_dtype() == DType::F32) {
    kernels::sample_gumbel_rows_f32(static_cast<const float*>(logits_), static_cast<const uint64_t*>(seed.data()), static_cast<const int64_t*>(position.data()),
                                    static_cast<const float*>(temp.data()), static_cast<int64_t*>(out.data()), rows_, config_.vocab);
  } else {
    kernels::sample_gumbel_rows_bf16(static_cast<const uint16_t*>(logits_), static_cast<const uint64_t*>(seed.data()), static_cast<const int64_t*>(position.data()),
                                     static_cast<const float*>(temp.data()), static_cast<int64_t*>(out.data()), rows_, config_.vocab);
  }
  std::vector<int64_t> host(static_cast<size_t>(rows_));
  copy_device_to_host(host.data(), out.data(), host.size() * 8);
  lap("sampling: draws");
  return host;
}

std::vector<float> Rollout::log_probs(const std::vector<int64_t>& targets) {
  if (static_cast<int64_t>(targets.size()) != rows_) throw std::runtime_error("rollout: one target per row of the last call");
  const DeviceBuffer ids = upload(targets);
  DeviceBuffer out(static_cast<size_t>(rows_) * 8);
  float* lp = static_cast<float*>(out.data());
  if (logits_dtype() == DType::F32) {
    kernels::log_prob_rows_f32(static_cast<const float*>(logits_), static_cast<const int64_t*>(ids.data()), lp, lp + rows_, rows_, config_.vocab);
  } else {
    kernels::log_prob_rows_bf16(static_cast<const uint16_t*>(logits_), static_cast<const int64_t*>(ids.data()), lp, lp + rows_, rows_, config_.vocab);
  }
  std::vector<float> host(static_cast<size_t>(rows_));
  copy_device_to_host(host.data(), lp, host.size() * 4);
  lap("sampling: log-probabilities");
  return host;
}

}  // namespace flashrt_train::qwen3_5
