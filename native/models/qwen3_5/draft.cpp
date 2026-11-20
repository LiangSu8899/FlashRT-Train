// The draft head of Rollout: the family's multi-token predictor (rollout.h).
//
// What it computes, after the serving engines' implementation of the head. The head's input at a row i is
// fc[norm_e(E(t_{i+1})), norm_h(g_i)]: the embedding of the token after the row first, then the target's state of
// the row after its final norm. One full-attention decoder layer of the target's kind runs over those inputs with
// keys and values of its own (the keys and values of a row depend on the row's input alone, so a context's are
// computed without any attention), each row at the rotary position of the target row it reads, then the head's
// norm and the target's lm_head: the first draft after t_{i+1}. A further draft takes the head's own output (after
// its norm) as the state and its last draft as the token, one position further on every axis.
// Everything here is bf16 with the stock rounding points, under either profile: a draft is a guess.
#include "models/qwen3_5/rollout.h"

#include <algorithm>
#include <stdexcept>

#include "kernels/kernels.h"

namespace flashrt_train::qwen3_5 {
namespace {

template <typename T>
DeviceBuffer upload(const std::vector<T>& host) {
  DeviceBuffer b(std::max<size_t>(host.size(), 1) * sizeof(T));
  if (!host.empty()) copy_host_to_device(b.data(), host.data(), host.size() * sizeof(T));
  return b;
}

const char* const kLayer = "mtp.layers.0.";

}  // namespace

// The fused inputs of `m` items from their rows of embeddings and states [m, hidden], and the layer's norm of them;
// writes the items' keys and values at `at` (session * max_len + slot), rotated by the rows' tables. Everything is
// queued: the tables and the index are device memory the caller keeps until the queue has passed.
void Rollout::draft_fuse_at(const uint16_t* embedding, const uint16_t* state, int64_t m, const uint16_t* cos, const uint16_t* sin, const int32_t* at,
                            uint16_t** fused, uint16_t** normed) {
  const Config& c = config_;
  const int64_t H = c.hidden, hd = c.head_dim, kv_row = c.kv_heads * hd;
  auto lin = [&](const uint16_t* x, const std::string& name) {
    const Param& p = param(name);
    uint16_t* y = draft_alloc(m, p.shape[0]);
    lead_part().blas->linear_bf16(x, p.data.data(), nullptr, y, m, p.shape[1], p.shape[0]);
    return y;
  };
  uint16_t* cat = draft_alloc(m, 2 * H);
  uint16_t* part = draft_alloc(m, H);
  rms_norm(*draft_arena_, embedding, w("mtp.pre_fc_norm_embedding.weight"), part, c.norm_eps, m, H);
  kernels::copy_rows(cat, 2 * H * 2, part, H * 2, H * 2, m);
  uint16_t* part2 = draft_alloc(m, H);
  rms_norm(*draft_arena_, state, w("mtp.pre_fc_norm_hidden.weight"), part2, c.norm_eps, m, H);
  kernels::copy_rows(cat + H, 2 * H * 2, part2, H * 2, H * 2, m);
  uint16_t* f = lin(cat, "mtp.fc.weight");
  uint16_t* hl = draft_alloc(m, H);
  rms_norm(*draft_arena_, f, w(std::string(kLayer) + "input_layernorm.weight"), hl, c.norm_eps, m, H);
  uint16_t* k = lin(hl, std::string(kLayer) + "self_attn.k_proj.weight");
  const uint16_t* v = lin(hl, std::string(kLayer) + "self_attn.v_proj.weight");
  rms_norm(*draft_arena_, k, w(std::string(kLayer) + "self_attn.k_norm.weight"), k, c.norm_eps, m * c.kv_heads, hd);
  kernels::partial_rotary_bf16(k, cos, sin, m, c.kv_heads, hd, c.rotary_dim());
  kernels::scatter_rows_bf16(static_cast<uint16_t*>(draft_keys_.data()), at, k, m, kv_row);
  kernels::scatter_rows_bf16(static_cast<uint16_t*>(draft_values_.data()), at, v, m, kv_row);
  *fused = f;
  *normed = hl;
}

// The same from the items on the host; complete on return.
void Rollout::draft_fuse(const uint16_t* embedding, const uint16_t* state, const std::vector<DraftItem>& items, uint16_t** fused, uint16_t** normed) {
  std::vector<Pos> pos;
  std::vector<int32_t> index;
  for (const DraftItem& item : items) {
    if (item.slot < 0 || item.slot >= max_len_) throw std::runtime_error("rollout: a draft row outside the session's context");
    reserve_rows(item.session, item.slot + 1);
    pos.push_back(item.pos);
    index.push_back(static_cast<int32_t>(cache_row(item.session, item.slot)));
  }
  std::vector<uint16_t> cos16, sin16;
  rotary_tables(pos, &cos16, &sin16, nullptr, nullptr);
  const DeviceBuffer cos = upload(cos16), sin = upload(sin16), at = upload(index);
  draft_fuse_at(embedding, state, static_cast<int64_t>(items.size()), static_cast<const uint16_t*>(cos.data()), static_cast<const uint16_t*>(sin.data()),
                static_cast<const int32_t*>(at.data()), fused, normed);
  cuda_synchronize();  // the uploads are freed on return
}

// The head's keys and values of the rows the last call committed: row i's from the embedding of row i + 1 and the
// final state of row i, the last committed row of an earlier call standing in for the row before a call's first.
void Rollout::draft_fill_call(const std::vector<SessionRows>& rows, const std::vector<int64_t>& before) {
  const Config& c = config_;
  const int64_t R = rows_, S = static_cast<int64_t>(rows.size()), H = c.hidden;
  std::vector<DraftItem> items;
  std::vector<int64_t> embedding_rows, state_rows;
  for (int64_t s = 0; s < S; ++s) {
    const int64_t first = row_begin_host_[static_cast<size_t>(s)];
    const int64_t kept = rows[static_cast<size_t>(s)].commit < 0 ? rows[static_cast<size_t>(s)].count : rows[static_cast<size_t>(s)].commit;
    const int32_t session = rows[static_cast<size_t>(s)].session;
    for (int64_t t = 0; t < kept; ++t) {
      const int64_t seq = before[static_cast<size_t>(s)] + t;
      if (seq == 0) continue;  // a session's first row follows nothing
      items.push_back({session, seq - 1, t > 0 ? row_pos_host_[static_cast<size_t>(first + t - 1)] : last_pos_[static_cast<size_t>(session)]});
      embedding_rows.push_back(first + t);
      state_rows.push_back(t > 0 ? first + t - 1 : R + s);
    }
  }
  if (items.empty()) return;
  const int64_t m = static_cast<int64_t>(items.size());
  const size_t need = static_cast<size_t>(m * (12 * H + 4 * c.kv_heads * c.head_dim) + (R + S) * H) * 2 + (1u << 20);
  draft_arena_->release(0);
  if (draft_arena_->capacity() < need) draft_arena_->resize(need);
  // the states the items read: this call's final states, then the calling sessions' last committed rows before it
  uint16_t* states = draft_alloc(R + S, H);
  kernels::copy_rows(states, H * 2, lead_part().final, H * 2, H * 2, R);
  for (int64_t s = 0; s < S; ++s)
    kernels::copy_rows(states + (R + s) * H, H * 2, static_cast<const uint16_t*>(last_final_.data()) + static_cast<int64_t>(rows[static_cast<size_t>(s)].session) * H, H * 2,
                       H * 2, 1);
  const DeviceBuffer e_at = upload(embedding_rows), s_at = upload(state_rows);
  uint16_t* embedding = draft_alloc(m, H);
  uint16_t* state = draft_alloc(m, H);
  kernels::embedding_gather_bf16(embed_, static_cast<const int64_t*>(e_at.data()), embedding, m, H);
  kernels::embedding_gather_bf16(states, static_cast<const int64_t*>(s_at.data()), state, m, H);
  uint16_t* fused = nullptr;
  uint16_t* normed = nullptr;
  draft_fuse(embedding, state, items, &fused, &normed);
}

void Rollout::set_draft_window(int64_t rows) {
  if (rows < 0) throw std::runtime_error("rollout: a draft window is a number of rows, 0 for the whole context");
  draft_window_ = rows;
}

void Rollout::set_draft_list(const std::vector<int64_t>& ids) {
  const Config& c = config_;
  for (size_t i = 0; i < ids.size(); ++i)
    if (ids[i] < 0 || ids[i] >= c.vocab || (i > 0 && ids[i] <= ids[i - 1])) throw std::runtime_error("rollout: a draft list is ascending token ids");
  sync();
  DeviceScope scope(lead_part().device);
  draft_list_count_ = static_cast<int64_t>(ids.size());
  if (ids.empty()) {
    draft_list_ids_ = DeviceBuffer();
    draft_list_head_ = DeviceBuffer();
    return;
  }
  draft_list_ids_ = upload(ids);
  draft_list_head_ = DeviceBuffer(ids.size() * static_cast<size_t>(c.hidden) * 2);
  // the list's rows of lm_head, from the share that holds each (the list ascends: a run per share)
  int64_t at = 0;
  for (auto& owned : parts_) {
    Part& part = *owned;
    std::vector<int64_t> local;
    while (at + static_cast<int64_t>(local.size()) < draft_list_count_ && ids[static_cast<size_t>(at) + local.size()] < part.vocab_first + part.vocab)
      local.push_back(ids[static_cast<size_t>(at) + local.size()] - part.vocab_first);
    if (local.empty()) continue;
    const int64_t n = static_cast<int64_t>(local.size());
    uint16_t* dst = static_cast<uint16_t*>(draft_list_head_.data()) + at * c.hidden;
    DeviceScope there(part.device);
    const DeviceBuffer index = upload(local);
    if (part.device == lead_part().device) {
      kernels::embedding_gather_bf16(part.w("lm_head.weight"), static_cast<const int64_t*>(index.data()), dst, n, c.hidden);
      cuda_synchronize();
    } else {
      DeviceBuffer rows(static_cast<size_t>(n * c.hidden) * 2);
      kernels::embedding_gather_bf16(part.w("lm_head.weight"), static_cast<const int64_t*>(index.data()), static_cast<uint16_t*>(rows.data()), n, c.hidden);
      cuda_synchronize();
      copy_peer(dst, lead_part().device, rows.data(), part.device, rows.nbytes());
    }
    at += n;
  }
}

std::vector<std::vector<int64_t>> Rollout::draft(const std::vector<DraftRow>& context, const std::vector<DraftRow>& queries, int64_t count, bool sampled,
                                                 float temperature) {
  if (!has_draft_) throw std::runtime_error("rollout: the checkpoint has no draft head (mtp*.safetensors)");
  if (shares() > 1 && draft_list_count_ == 0) throw std::runtime_error("rollout: a model cut in shares drafts from a list (set_draft_list)");
  DeviceScope scope(lead_part().device);
  const Config& c = config_;
  const int64_t m = static_cast<int64_t>(queries.size()), mc = static_cast<int64_t>(context.size()), H = c.hidden, hd = c.head_dim;
  draft_states.clear();
  if (m == 0 || count <= 0) return std::vector<std::vector<int64_t>>(queries.size());
  lap(nullptr);
  for (const std::vector<DraftRow>* list : {&context, &queries})
    for (const DraftRow& r : *list)
      if (r.row < 0 || r.row >= rows_) throw std::runtime_error("rollout: a draft row is not a row of the last call");
  const int64_t widest = std::max(mc, m);
  const size_t need = static_cast<size_t>(widest) * static_cast<size_t>(16 * H + 4 * c.intermediate + 6 * c.heads * hd + 4 * c.kv_heads * hd + 2 * c.vocab) * 2 + (1u << 20);
  draft_arena_->release(0);
  if (draft_arena_->capacity() < need) draft_arena_->resize(need);
  const uint16_t* table = w("embed_tokens.weight");
  auto gather = [&](const uint16_t* from, const std::vector<int64_t>& at, int64_t n) {
    const DeviceBuffer index = upload(at);
    uint16_t* out = draft_alloc(n, H);
    kernels::embedding_gather_bf16(from, static_cast<const int64_t*>(index.data()), out, n, H);
    cuda_synchronize();
    return out;
  };
  uint16_t* fused = nullptr;
  uint16_t* normed = nullptr;
  if (mc > 0) {
    const size_t mark = draft_arena_->mark();
    std::vector<DraftItem> items;
    std::vector<int64_t> tokens, at;
    for (const DraftRow& r : context) {
      items.push_back({r.session, row_seq_host_[static_cast<size_t>(r.row)], row_pos_host_[static_cast<size_t>(r.row)]});
      tokens.push_back(r.token);
      at.push_back(r.row);
    }
    draft_fuse(gather(table, tokens, mc), gather(lead_part().final, at, mc), items, &fused, &normed);
    draft_arena_->release(mark);
  }
  auto lin = [&](const uint16_t* x, const std::string& name) {
    const Param& p = param(name);
    uint16_t* y = draft_alloc(m, p.shape[0]);
    lead_part().blas->linear_bf16(x, p.data.data(), nullptr, y, m, p.shape[1], p.shape[0]);
    return y;
  };
  uint16_t* prev = draft_alloc(m, H);  // the head's output of the last step
  std::vector<DeviceBuffer> drafted;
  for (int64_t j = 0; j < count; ++j) drafted.emplace_back(static_cast<size_t>(m) * 8);
  std::vector<uint64_t> seeds;
  std::vector<int64_t> first_tokens, at;
  for (const DraftRow& r : queries) {
    seeds.push_back(r.seed);
    first_tokens.push_back(r.token);
    at.push_back(r.row);
  }
  const DeviceBuffer seed = upload(seeds), temp = upload(std::vector<float>(static_cast<size_t>(m), temperature));
  const DeviceBuffer first = upload(first_tokens);
  const std::string layer = kLayer;
  // every draft's tables and indices at once: the drafts are then queued one behind the other with nothing the host
  // waits for until their tokens are read
  const int64_t rot = c.rotary_dim();
  std::vector<uint16_t> cos_all, sin_all;
  std::vector<int32_t> q_begin(1, 0), seq_all, first_all, block_table, slot_all;
  std::vector<int64_t> address_all, totals(static_cast<size_t>(count), 0);
  for (int64_t j = 0; j < count; ++j) {
    std::vector<Pos> pos;
    for (const DraftRow& r : queries) {
      const Pos at_row = row_pos_host_[static_cast<size_t>(r.row)];
      const int64_t slot = row_seq_host_[static_cast<size_t>(r.row)] + j;
      if (slot < 0 || slot >= max_len_) throw std::runtime_error("rollout: a draft row outside the session's context");
      reserve_rows(r.session, slot + 1);
      pos.push_back(j == 0 ? at_row : Pos{at_row[0] + j, at_row[0] + j, at_row[0] + j});
      // the window: from the chunk that holds the key `draft_window_` rows back
      const int64_t from = draft_window_ > 0 && slot + 1 > draft_window_ ? (slot + 1 - draft_window_) / kAttentionChunk * kAttentionChunk : 0;
      seq_all.push_back(static_cast<int32_t>(slot + 1));
      first_all.push_back(static_cast<int32_t>(from));
      slot_all.push_back(static_cast<int32_t>(cache_row(r.session, slot)));
      totals[static_cast<size_t>(j)] += slot + 1 - from;
      address_all.push_back(r.position + j);
    }
    rotary_tables(pos, &cos_all, &sin_all, nullptr, nullptr);
  }
  for (const DraftRow& r : queries) {
    q_begin.push_back(q_begin.back() + 1);
    const std::vector<int32_t>& held = blocks_[static_cast<size_t>(r.session)];
    for (int64_t b = 0; b < table_width_; ++b) block_table.push_back(b < static_cast<int64_t>(held.size()) ? held[static_cast<size_t>(b)] : 0);
  }
  const DeviceBuffer cos = upload(cos_all), sin = upload(sin_all), qb = upload(q_begin), sl = upload(seq_all), bt = upload(block_table),
                     where = upload(address_all), slots = upload(slot_all), state_rows = upload(at), sf = upload(first_all);
  for (int64_t j = 0; j < count; ++j) {
    const size_t mark = draft_arena_->mark();
    const uint16_t* cos_j = static_cast<const uint16_t*>(cos.data()) + j * m * rot;
    const uint16_t* sin_j = static_cast<const uint16_t*>(sin.data()) + j * m * rot;
    const int64_t total = totals[static_cast<size_t>(j)];
    uint16_t* embedding = draft_alloc(m, H);
    kernels::embedding_gather_bf16(table, static_cast<const int64_t*>(j == 0 ? first.data() : drafted[static_cast<size_t>(j - 1)].data()), embedding, m, H);
    const uint16_t* state = prev;
    if (j == 0) {
      uint16_t* rows_state = draft_alloc(m, H);
      kernels::embedding_gather_bf16(lead_part().final, static_cast<const int64_t*>(state_rows.data()), rows_state, m, H);
      state = rows_state;
    }
    draft_fuse_at(embedding, state, m, cos_j, sin_j, static_cast<const int32_t*>(slots.data()) + j * m, &fused, &normed);
    uint16_t* q = lin(normed, layer + "self_attn.q_proj.query");
    const uint16_t* gate = lin(normed, layer + "self_attn.q_proj.gate");
    rms_norm(*draft_arena_, q, w(layer + "self_attn.q_norm.weight"), q, c.norm_eps, m * c.heads, hd);
    kernels::partial_rotary_bf16(q, cos_j, sin_j, m, c.heads, hd, rot);
    uint16_t* attended = draft_alloc(m, c.heads * hd);
    attend(lead_part(), c.heads, c.kv_heads, q, static_cast<const uint16_t*>(draft_keys_.data()), static_cast<const uint16_t*>(draft_values_.data()), static_cast<const int32_t*>(bt.data()),
           static_cast<const int32_t*>(qb.data()), static_cast<const int32_t*>(sl.data()) + j * m, m, 1, total, attended,
           draft_window_ > 0 ? static_cast<const int32_t*>(sf.data()) + j * m : nullptr);
    kernels::mul_sigmoid_bf16(attended, gate, attended, m * c.heads * hd);
    const uint16_t* mixed = lin(attended, layer + "self_attn.o_proj.weight");
    uint16_t* y = draft_alloc(m, H);
    kernels::add_bf16(fused, mixed, y, m * H);
    uint16_t* h = draft_alloc(m, H);
    rms_norm(*draft_arena_, y, w(layer + "post_attention_layernorm.weight"), h, c.norm_eps, m, H);
    uint16_t* g = lin(h, layer + "mlp.gate_proj.weight");
    const uint16_t* up = lin(h, layer + "mlp.up_proj.weight");
    kernels::silu_mul_bf16(g, up, g, m * c.intermediate);
    const uint16_t* down = lin(g, layer + "mlp.down_proj.weight");
    kernels::add_bf16(y, down, y, m * H);
    rms_norm(*draft_arena_, y, w("mtp.norm.weight"), prev, c.norm_eps, m, H);
    int64_t* out = static_cast<int64_t*>(drafted[static_cast<size_t>(j)].data());
    if (draft_list_count_ > 0) {
      const int64_t* list = static_cast<const int64_t*>(draft_list_ids_.data());
      uint16_t* logits = draft_alloc(m, draft_list_count_);
      lead_part().blas->linear_bf16(prev, draft_list_head_.data(), nullptr, logits, m, H, draft_list_count_);
      if (sampled) {
        kernels::sample_gumbel_listed_bf16(logits, list, static_cast<const uint64_t*>(seed.data()), static_cast<const int64_t*>(where.data()) + j * m,
                                           static_cast<const float*>(temp.data()), out, m, draft_list_count_);
      } else {
        kernels::argmax_listed_bf16(logits, list, out, m, draft_list_count_);
      }
    } else {
      const uint16_t* logits = lin(prev, "lm_head.weight");
      if (sampled) {
        kernels::sample_gumbel_rows_bf16(logits, static_cast<const uint64_t*>(seed.data()), static_cast<const int64_t*>(where.data()) + j * m,
                                         static_cast<const float*>(temp.data()), out, m, c.vocab);
      } else {
        kernels::argmax_rows_bf16(logits, out, m, c.vocab);
      }
    }
    if (keep_draft_states) {  // a host read: waits for the draft
      std::vector<uint16_t> codes(static_cast<size_t>(m * H));
      copy_device_to_host(codes.data(), prev, codes.size() * 2);
      std::vector<float> values(codes.size());
      for (size_t i = 0; i < codes.size(); ++i) values[i] = bf16_to_f32(codes[i]);
      draft_states.push_back(std::move(values));
    }
    draft_arena_->release(mark);
  }
  std::vector<std::vector<int64_t>> result(static_cast<size_t>(m), std::vector<int64_t>(static_cast<size_t>(count)));
  std::vector<int64_t> column(static_cast<size_t>(m));
  for (int64_t j = 0; j < count; ++j) {
    copy_device_to_host(column.data(), drafted[static_cast<size_t>(j)].data(), column.size() * 8);
    for (int64_t i = 0; i < m; ++i) result[static_cast<size_t>(i)][static_cast<size_t>(j)] = column[static_cast<size_t>(i)];
  }
  lap("drafts: the draft head");
  return result;
}

}  // namespace flashrt_train::qwen3_5
