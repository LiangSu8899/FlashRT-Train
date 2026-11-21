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
DeviceBuffer upload(const std::vector<T>& host) {  // an array that outlives the calls
  DeviceBuffer b(std::max<size_t>(host.size(), 1) * sizeof(T));
  if (!host.empty()) copy_host_to_device(b.data(), host.data(), host.size() * sizeof(T));
  return b;
}

const char* const kLayer = "mtp.layers.0.";

}  // namespace

// The fused inputs of `m` items from their rows of embeddings and states [m, hidden] (on the first share), and the
// layer's norm of them, on every share; writes the items' keys and values at `at` (session * max_len + slot) into
// every share's cache, rotated by the rows' tables. Everything is queued: the tables and the index are device memory
// (a copy per share) that stays until the queues have passed.
void Rollout::draft_fuse_at(const uint16_t* embedding, const uint16_t* state, int64_t m, const std::array<const uint16_t*, 2>& cos,
                            const std::array<const uint16_t*, 2>& sin, const std::array<const int32_t*, 2>& at, DraftRows* out) {
  const Config& c = config_;
  const int64_t H = c.hidden, hd = c.head_dim;
  Part& lead = lead_part();
  uint16_t* f = nullptr;
  {
    DeviceScope scope(lead.device);
    uint16_t* cat = draft_alloc(m, 2 * H);
    uint16_t* part = draft_alloc(m, H);
    rms_norm(*lead.draft_arena, embedding, w("mtp.pre_fc_norm_embedding.weight"), part, c.norm_eps, m, H);
    kernels::copy_rows(cat, 2 * H * 2, part, H * 2, H * 2, m);
    uint16_t* part2 = draft_alloc(m, H);
    rms_norm(*lead.draft_arena, state, w("mtp.pre_fc_norm_hidden.weight"), part2, c.norm_eps, m, H);
    kernels::copy_rows(cat + H, 2 * H * 2, part2, H * 2, H * 2, m);
    const Param& fc = param("mtp.fc.weight");
    f = draft_alloc(m, H);
    draft_product(lead, cat, fc.data.data(), f, m, fc.shape[1], fc.shape[0], false);
  }
  for (auto& owned : parts_) {
    Part& part = *owned;
    const size_t p = static_cast<size_t>(part.index);
    uint16_t* fused = f;
    if (part.index != 0) {  // the other share's copy of the fused inputs
      fused = draft_alloc(part, m, H);
      transfer(lead, f, part, fused, static_cast<size_t>(m * H) * 2);
    }
    DeviceScope scope(part.device);
    const int64_t kv_row = part.kv_heads * hd;
    auto lin = [&](const uint16_t* x, const std::string& name) {
      const Param& w = part.param(name);
      uint16_t* y = draft_alloc(part, m, w.shape[0]);
      draft_product(part, x, w.data.data(), y, m, w.shape[1], w.shape[0], false);
      return y;
    };
    uint16_t* hl = draft_alloc(part, m, H);
    rms_norm(*part.draft_arena, fused, part.w(std::string(kLayer) + "input_layernorm.weight"), hl, c.norm_eps, m, H);
    uint16_t* k = lin(hl, std::string(kLayer) + "self_attn.k_proj.weight");
    const uint16_t* v = lin(hl, std::string(kLayer) + "self_attn.v_proj.weight");
    rms_norm(*part.draft_arena, k, part.w(std::string(kLayer) + "self_attn.k_norm.weight"), k, c.norm_eps, m * part.kv_heads, hd);
    kernels::partial_rotary_bf16(k, cos[p], sin[p], m, part.kv_heads, hd, c.rotary_dim());
    kernels::scatter_rows_bf16(static_cast<uint16_t*>(part.draft_keys.data()), at[p], k, m, kv_row);
    kernels::scatter_rows_bf16(static_cast<uint16_t*>(part.draft_values.data()), at[p], v, m, kv_row);
    out->fused[p] = fused;
    out->normed[p] = hl;
  }
}

// The same from the items on the host (their tables and index: pieces of the shares' call buffers); queued.
void Rollout::draft_fuse(const uint16_t* embedding, const uint16_t* state, const std::vector<DraftItem>& items, DraftRows* out) {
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
  std::array<const uint16_t*, 2> cos_p{}, sin_p{};
  std::array<const int32_t*, 2> at_p{};
  for (auto& owned : parts_) {
    const size_t p = static_cast<size_t>(owned->index);
    DeviceScope scope(owned->device);
    cos_p[p] = static_cast<const uint16_t*>(owned->inputs.put(cos16));
    sin_p[p] = static_cast<const uint16_t*>(owned->inputs.put(sin16));
    at_p[p] = static_cast<const int32_t*>(owned->inputs.put(index));
  }
  draft_fuse_at(embedding, state, static_cast<int64_t>(items.size()), cos_p, sin_p, at_p, out);
}

// The shares' partial results of an output projection of the draft layer, summed where they are read.
void Rollout::draft_join(const std::array<float*, 2>& own, const std::array<uint16_t*, 2>& mixed, int64_t n, bool first_only) {
  Part& a = *parts_[0];
  Part& b = *parts_[1];
  float* const kept[2] = {a.own, b.own};
  a.own = own[0];
  b.own = own[1];
  const std::array<Operands, 2> ops = exchange();
  a.own = kept[0];
  b.own = kept[1];
  for (auto& owned : parts_) {
    Part& part = *owned;
    if (first_only && part.index != 0) continue;
    const Operands& o = ops[static_cast<size_t>(part.index)];
    DeviceScope scope(part.device);
    if (o.flag != nullptr) kernels::wait_sequence(o.flag, o.sequence, static_cast<int*>(part.marks.data()) + 1, o.base);
    kernels::sum_f32_to_bf16(o.first, o.second, mixed[static_cast<size_t>(part.index)], n);
  }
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
  for (auto& owned : parts_) {
    DeviceScope there(owned->device);
    owned->draft_arena->release(0);
    if (owned->draft_arena->capacity() < need) owned->draft_arena->resize(need);
  }
  // the states the items read: this call's final states, then the calling sessions' last committed rows before it
  uint16_t* states = draft_alloc(R + S, H);
  kernels::copy_rows(states, H * 2, lead_part().final, H * 2, H * 2, R);
  for (int64_t s = 0; s < S; ++s)
    kernels::copy_rows(states + (R + s) * H, H * 2, static_cast<const uint16_t*>(last_final_.data()) + static_cast<int64_t>(rows[static_cast<size_t>(s)].session) * H, H * 2,
                       H * 2, 1);
  CallBuffers& in = lead_part().inputs;
  const int64_t* e_at = static_cast<const int64_t*>(in.put(embedding_rows));
  const int64_t* s_at = static_cast<const int64_t*>(in.put(state_rows));
  uint16_t* embedding = draft_alloc(m, H);
  uint16_t* state = draft_alloc(m, H);
  kernels::embedding_gather_bf16(embed_, e_at, embedding, m, H);
  kernels::embedding_gather_bf16(states, s_at, state, m, H);
  DraftRows fused;
  draft_fuse(embedding, state, items, &fused);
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
  const int64_t widest = std::max(mc, m), P = shares();
  Part& lead = lead_part();
  // a share's partial results of the layer's two output projections, per draft: kept until the call is over (the other
  // share reads them where they lie)
  const int64_t partial_floats = std::max(m, rows_) * H;
  // (the context's buffers are kept through the call: a share may still be reading them when the drafts are queued)
  const size_t per_row = static_cast<size_t>(16 * H + 4 * c.intermediate + 6 * c.heads * hd + 4 * c.kv_heads * hd + 2 * c.vocab) * 2;
  // the drafts' buffers lie from the arena's start whatever the context rows are (a graph of the drafts names them);
  // the context's lie above them
  const size_t drafts_need =
      (static_cast<size_t>(m) * per_row + (P > 1 ? static_cast<size_t>(2 * count * partial_floats) * 4 : 0) + (1u << 20) + 4095) / 4096 * 4096;
  const size_t need = drafts_need + (mc > 0 ? static_cast<size_t>(2 * mc) * per_row + (1u << 20) : 0);
  (void)widest;
  bool grow = false;
  for (auto& owned : parts_) grow = grow || owned->draft_arena->capacity() < need;
  if (grow) sync();  // nothing queued may still use the old scratch
  for (auto& owned : parts_) {
    DeviceScope there(owned->device);
    owned->draft_arena->release(0);
    if (owned->draft_arena->capacity() < need) owned->draft_arena->resize(need);
    owned->draft_inputs.reset();  // the last drafts' arrays: read before this call
  }
  auto marks = [&]() {
    std::array<size_t, 2> at{};
    for (auto& owned : parts_) at[static_cast<size_t>(owned->index)] = owned->draft_arena->mark();
    return at;
  };
  auto release = [&](const std::array<size_t, 2>& at) {
    for (auto& owned : parts_) owned->draft_arena->release(at[static_cast<size_t>(owned->index)]);
  };
  const uint16_t* table = w("embed_tokens.weight");
  auto gather = [&](const uint16_t* from, const std::vector<int64_t>& at, int64_t n) {
    uint16_t* out = draft_alloc(n, H);
    kernels::embedding_gather_bf16(from, static_cast<const int64_t*>(lead.inputs.put(at)), out, n, H);
    return out;
  };
  DraftRows fused;
  if (mc > 0) {
    for (auto& owned : parts_) owned->draft_arena->seek(drafts_need);
    std::vector<DraftItem> items;
    std::vector<int64_t> tokens, at;
    for (const DraftRow& r : context) {
      items.push_back({r.session, row_seq_host_[static_cast<size_t>(r.row)], row_pos_host_[static_cast<size_t>(r.row)]});
      tokens.push_back(r.token);
      at.push_back(r.row);
    }
    draft_fuse(gather(table, tokens, mc), gather(lead.final, at, mc), items, &fused);
    for (auto& owned : parts_) owned->draft_arena->seek(0);
  }
  uint16_t* prev = draft_alloc(m, H);  // the head's output of the last step
  std::vector<std::array<std::array<float*, 2>, 2>> own(static_cast<size_t>(count));  // [draft][projection][share]
  if (P > 1) {
    for (auto& step : own)
      for (auto& projection : step)
        for (auto& owned : parts_)
          projection[static_cast<size_t>(owned->index)] = static_cast<float*>(owned->draft_arena->alloc(static_cast<size_t>(partial_floats) * 4));
  }
  int64_t* drafted = static_cast<int64_t*>(lead.draft_inputs.take(static_cast<size_t>(count * m) * 8));  // [draft][query]
  std::vector<uint64_t> seeds;
  std::vector<int64_t> first_tokens, at;
  for (const DraftRow& r : queries) {
    seeds.push_back(r.seed);
    first_tokens.push_back(r.token);
    at.push_back(r.row);
  }
  const Placed seed{lead.draft_inputs.put(seeds)}, temp{lead.draft_inputs.put(std::vector<float>(static_cast<size_t>(m), temperature))};
  const Placed first{lead.draft_inputs.put(first_tokens)};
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
  if (step_graphs_on_)
    for (int64_t& total : totals) total = key_bound(total);  // a graph's launches keep their bound
  const Placed where{lead.draft_inputs.put(address_all)}, state_rows{lead.draft_inputs.put(at)};
  std::array<Placed, 2> cos, sin, qb, sl, bt, slots, sf;  // a copy per share
  for (auto& owned : parts_) {
    const size_t p = static_cast<size_t>(owned->index);
    DeviceScope there(owned->device);
    CallBuffers& in = owned->draft_inputs;
    cos[p].ptr = in.put(cos_all);
    sin[p].ptr = in.put(sin_all);
    qb[p].ptr = in.put(q_begin);
    sl[p].ptr = in.put(seq_all);
    bt[p].ptr = in.put(block_table);
    slots[p].ptr = in.put(slot_all);
    sf[p].ptr = in.put(first_all);
  }
  // The drafts: queued launch by launch, or, for queries of a shape that has come before, replayed from the graphs
  // the devices captured of them (rollout.cpp, the call's device work).
  const auto drafts_work = [&]() {
  for (int64_t j = 0; j < count; ++j) {
    const std::array<size_t, 2> mark = marks();
    std::array<const uint16_t*, 2> cos_j{}, sin_j{};
    std::array<const int32_t*, 2> slots_j{};
    for (size_t p = 0; p < static_cast<size_t>(P); ++p) {
      cos_j[p] = static_cast<const uint16_t*>(cos[p].data()) + j * m * rot;
      sin_j[p] = static_cast<const uint16_t*>(sin[p].data()) + j * m * rot;
      slots_j[p] = static_cast<const int32_t*>(slots[p].data()) + j * m;
    }
    const int64_t total = totals[static_cast<size_t>(j)];
    uint16_t* embedding = draft_alloc(m, H);
    kernels::embedding_gather_bf16(table, j == 0 ? static_cast<const int64_t*>(first.data()) : drafted + (j - 1) * m, embedding, m, H);
    const uint16_t* state = prev;
    if (j == 0) {
      uint16_t* rows_state = draft_alloc(m, H);
      kernels::embedding_gather_bf16(lead.final, static_cast<const int64_t*>(state_rows.data()), rows_state, m, H);
      state = rows_state;
    }
    draft_fuse_at(embedding, state, m, cos_j, sin_j, slots_j, &fused);
    // the layer on every share: its heads' attention and the share's part of the output projection, joined; then its
    // channels of the MLP and the share's part of the down projection, joined on the first share
    std::array<uint16_t*, 2> mixed{}, y{}, down{};
    for (auto& owned : parts_) {
      Part& part = *owned;
      const size_t p = static_cast<size_t>(part.index);
      DeviceScope there(part.device);
      auto lin = [&](const uint16_t* x, const std::string& name) {
        const Param& w = part.param(name);
        uint16_t* out = draft_alloc(part, m, w.shape[0]);
        draft_product(part, x, w.data.data(), out, m, w.shape[1], w.shape[0], false);
        return out;
      };
      uint16_t* q = lin(fused.normed[p], layer + "self_attn.q_proj.query");
      const uint16_t* gate = lin(fused.normed[p], layer + "self_attn.q_proj.gate");
      rms_norm(*part.draft_arena, q, part.w(layer + "self_attn.q_norm.weight"), q, c.norm_eps, m * part.heads, hd);
      kernels::partial_rotary_bf16(q, cos_j[p], sin_j[p], m, part.heads, hd, rot);
      uint16_t* attended = draft_alloc(part, m, part.heads * hd);
      attend(part, part.heads, part.kv_heads, q, static_cast<const uint16_t*>(part.draft_keys.data()), static_cast<const uint16_t*>(part.draft_values.data()),
             static_cast<const int32_t*>(bt[p].data()), static_cast<const int32_t*>(qb[p].data()), static_cast<const int32_t*>(sl[p].data()) + j * m, m, 1, total, attended,
             draft_window_ > 0 ? static_cast<const int32_t*>(sf[p].data()) + j * m : nullptr, gate, part.heads * hd);
      if (P == 1) {
        mixed[p] = lin(attended, layer + "self_attn.o_proj.weight");
      } else {
        const Param& o = part.param(layer + "self_attn.o_proj.weight");
        draft_product(part, attended, o.data.data(), own[static_cast<size_t>(j)][0][p], m, o.shape[1], o.shape[0], true);
        mixed[p] = draft_alloc(part, m, H);
      }
    }
    if (P > 1) draft_join(own[static_cast<size_t>(j)][0], mixed, m * H, false);
    for (auto& owned : parts_) {
      Part& part = *owned;
      const size_t p = static_cast<size_t>(part.index);
      DeviceScope there(part.device);
      auto lin = [&](const uint16_t* x, const std::string& name) {
        const Param& w = part.param(name);
        uint16_t* out = draft_alloc(part, m, w.shape[0]);
        draft_product(part, x, w.data.data(), out, m, w.shape[1], w.shape[0], false);
        return out;
      };
      y[p] = draft_alloc(part, m, H);
      kernels::add_bf16(fused.fused[p], mixed[p], y[p], m * H);
      uint16_t* h = draft_alloc(part, m, H);
      rms_norm(*part.draft_arena, y[p], part.w(layer + "post_attention_layernorm.weight"), h, c.norm_eps, m, H);
      uint16_t* g = lin(h, layer + "mlp.gate_proj.weight");
      const uint16_t* up = lin(h, layer + "mlp.up_proj.weight");
      kernels::silu_mul_bf16(g, up, g, m * part.intermediate);
      if (P == 1) {
        down[p] = lin(g, layer + "mlp.down_proj.weight");
      } else {
        const Param& d = part.param(layer + "mlp.down_proj.weight");
        draft_product(part, g, d.data.data(), own[static_cast<size_t>(j)][1][p], m, d.shape[1], d.shape[0], true);
        down[p] = draft_alloc(part, m, H);
      }
    }
    if (P > 1) draft_join(own[static_cast<size_t>(j)][1], down, m * H, true);
    kernels::add_bf16(y[0], down[0], y[0], m * H);
    rms_norm(*lead.draft_arena, y[0], w("mtp.norm.weight"), prev, c.norm_eps, m, H);
    int64_t* out = drafted + j * m;
    void* scratch = lead.draft_arena->alloc(static_cast<size_t>(kernels::sample_scratch_bytes(m)));
    if (draft_list_count_ > 0) {
      const int64_t* list = static_cast<const int64_t*>(draft_list_ids_.data());
      uint16_t* logits = draft_alloc(m, draft_list_count_);
      draft_product(lead, prev, draft_list_head_.data(), logits, m, H, draft_list_count_, false);
      if (sampled) {
        kernels::sample_gumbel_listed_bf16(logits, list, static_cast<const uint64_t*>(seed.data()), static_cast<const int64_t*>(where.data()) + j * m,
                                           static_cast<const float*>(temp.data()), out, m, draft_list_count_, scratch);
      } else {
        kernels::argmax_listed_bf16(logits, list, out, m, draft_list_count_);
      }
    } else {
      const Param& head = param("lm_head.weight");
      uint16_t* logits = draft_alloc(m, head.shape[0]);
      draft_product(lead, prev, head.data.data(), logits, m, head.shape[1], head.shape[0], false);
      if (sampled) {
        kernels::sample_gumbel_rows_bf16(logits, static_cast<const uint64_t*>(seed.data()), static_cast<const int64_t*>(where.data()) + j * m,
                                         static_cast<const float*>(temp.data()), out, m, c.vocab, scratch);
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
    release(mark);
  }
  };
  if (!(step_graphs_on_ && !time_phases && !keep_draft_states && (P == 1 || direct_))) {
    drafts_work();
  } else {
    rebase();  // the drafts' sequences are counted from here
    int64_t widest_total = 0;
    for (const int64_t total : totals) widest_total = std::max(widest_total, total);
    for (auto& owned : parts_) {  // the attention's scratch, before a launch that uses it is captured
      Part& part = *owned;
      const int64_t scratch = kernels::paged_attention_scratch_bytes(m, part.kv_heads, part.heads / part.kv_heads, 1, widest_total, kAttentionChunk);
      if (static_cast<int64_t>(part.scratch.nbytes()) < scratch) {
        sync();
        DeviceScope there(part.device);
        part.scratch = DeviceBuffer(static_cast<size_t>(scratch));
      }
    }
    const auto places = [&]() {
      uint64_t h = 1469598103934665603ull;
      const auto add = [&](uint64_t v) { h = (h ^ v) * 1099511628211ull; };
      const auto at_place = [&](const void* ptr) { add(reinterpret_cast<uintptr_t>(ptr)); };
      for (const int64_t total : totals) add(static_cast<uint64_t>(total));
      for (const Placed* placed : {&seed, &temp, &first, &where, &state_rows}) at_place(placed->data());
      at_place(drafted);
      at_place(lead.final);
      at_place(prev);
      for (auto& owned : parts_) {
        const size_t p = static_cast<size_t>(owned->index);
        for (const Placed* placed : {&cos[p], &sin[p], &qb[p], &sl[p], &bt[p], &slots[p], &sf[p]}) at_place(placed->data());
        at_place(owned->draft_arena->base());
        at_place(owned->scratch.data());
      }
      add(static_cast<uint64_t>(draft_window_));
      return h;
    };
    StepKey key;
    key.rows = m;
    key.sessions = count;
    key.pieces = rows_;
    key.piece_tokens = (sampled ? 1 : 0) | (draft_list_count_ > 0 ? 2 : 0);
    key.key_bound = totals[0];
    key.places = places();
    const auto found = draft_graphs_.find(key);
    if (found != draft_graphs_.end()) {
      launch_graphs(found->second);
      sequence_ += found->second.sequences;
      ++step_replays;
    } else if (++draft_seen_[key] < 2) {
      if (draft_seen_.size() > 256) draft_seen_.clear();
      drafts_work();
    } else {
      draft_seen_.erase(key);
      StepGraphs graphs;
      const int before = sequence_;
      const std::array<size_t, 2> tops = marks();
      if (!capture_work(graphs, drafts_work) || places() != key.places) {  // not capturable: the usual way, from the same state
        for (int p = 0; p < 2; ++p) graph_destroy(graphs.graph[p], graphs.exec[p]);
        for (auto& owned : parts_) owned->draft_arena->seek(tops[static_cast<size_t>(owned->index)]);
        sequence_ = before;
        draft_seen_[key] = -(1 << 20);
        ++step_refused;
        drafts_work();
      } else {
        graphs.sequences = sequence_ - before;
        launch_graphs(graphs);
        store_graphs(draft_graphs_, key, graphs);
      }
    }
  }
  std::vector<std::vector<int64_t>> result(static_cast<size_t>(m), std::vector<int64_t>(static_cast<size_t>(count)));
  std::vector<int64_t> columns(static_cast<size_t>(count * m));
  copy_device_to_host(columns.data(), drafted, columns.size() * 8);
  for (int64_t j = 0; j < count; ++j)
    for (int64_t i = 0; i < m; ++i) result[static_cast<size_t>(i)][static_cast<size_t>(j)] = columns[static_cast<size_t>(j * m + i)];
  // (the other share's queue may still hold the last draft's keys and values: the next call waits for both)
  lap("drafts: the draft head");
  return result;
}

}  // namespace flashrt_train::qwen3_5
