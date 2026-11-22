#include "models/qwen3_5/decode.h"

#include <algorithm>
#include <stdexcept>

namespace flashrt_train::qwen3_5 {

std::vector<Emitted> Decoder::step(std::vector<Stream>& streams, const std::vector<std::vector<int64_t>>& drafts, float temperature,
                                   const std::vector<int64_t>& stops, const std::vector<SessionRows>& context) {
  if (drafts.size() != streams.size()) throw std::runtime_error("decode: one draft list per stream");
  const size_t n = streams.size();
  std::vector<std::vector<int64_t>> ids(n), pos(n);
  std::vector<SessionRows> rows(n);
  std::vector<uint64_t> seeds;
  std::vector<int64_t> draw_at;
  std::vector<size_t> first_row(n);
  size_t total = 0;
  for (size_t i = 0; i < n; ++i) {
    const Stream& s = streams[i];
    if (!this->replay && static_cast<int64_t>(drafts[i].size()) > Rollout::kStageRows) throw std::runtime_error("decode: more drafts than rows a call can keep");
    if (!this->replay && !s.accepted.empty()) throw std::runtime_error("decode: a stream with rows to give again, and replay off");
    const int64_t replay = static_cast<int64_t>(s.accepted.size()), count = replay + 1 + static_cast<int64_t>(drafts[i].size());
    ids[i] = s.accepted;
    ids[i].push_back(s.next);
    ids[i].insert(ids[i].end(), drafts[i].begin(), drafts[i].end());
    pos[i].resize(static_cast<size_t>(3 * count));
    for (int axis = 0; axis < 3; ++axis)
      for (int64_t t = 0; t < count; ++t) pos[i][static_cast<size_t>(axis * count + t)] = s.position - replay + t;
    rows[i].session = s.session;
    rows[i].count = count;
    rows[i].commit = replay + 1;
    rows[i].ids = ids[i].data();
    rows[i].pos = pos[i].data();
    first_row[i] = total;
    for (int64_t t = 0; t < count; ++t) {
      seeds.push_back(s.seed);
      draw_at.push_back(s.position - replay + t + 1);  // a row's draw is the token at the next position
    }
    total += static_cast<size_t>(count);
  }
  // the context's rows after the streams': their draws are made like any row's and not read
  for (const SessionRows& c : context) {
    rows.push_back(c);
    for (int64_t t = 0; t < c.count; ++t) {
      seeds.push_back(0);
      draw_at.push_back(0);
    }
  }
  const Rollout::Draws ask{&seeds, &draw_at, temperature};
  rollout_.append(rows, n == 0 ? nullptr : &ask);
  if (n == 0) {
    last_.clear();
    return {};
  }
  const std::vector<int64_t> draws = rollout_.sample(seeds, draw_at, temperature);
  const std::vector<float> log_probs = rollout_.log_probs(draws);
  const size_t heads = static_cast<size_t>(rollout_.heads());
  std::vector<Emitted> out(n);
  last_.assign(n, Last{});
  for (size_t i = 0; i < n; ++i) {
    Stream& s = streams[i];
    const size_t at = first_row[i] + s.accepted.size();  // the row of `next`
    last_[i].row = at;
    size_t right = 0;
    while (right < drafts[i].size() && drafts[i][right] == draws[at + right]) ++right;
    size_t emit = right + 1;  // what the drafts allow; then the turn's end and the budget
    for (size_t j = 0; j < emit; ++j) {
      if (std::find(stops.begin(), stops.end(), draws[at + j]) != stops.end()) emit = j + 1;
    }
    if (s.limit > 0) emit = std::min(emit, static_cast<size_t>(s.limit));
    right = emit - 1;  // the drafts before the last emitted token are kept
    for (size_t j = 0; j <= right; ++j) {
      out[i].tokens.push_back(draws[at + j]);
      out[i].log_probs.push_back(log_probs[at + j]);
      if (heads > 0) {
        const auto first = static_cast<std::ptrdiff_t>((at + j) * heads);
        out[i].head_ids.insert(out[i].head_ids.end(), rollout_.head_ids().begin() + first, rollout_.head_ids().begin() + first + static_cast<std::ptrdiff_t>(heads));
        out[i].head_log_probs.insert(out[i].head_log_probs.end(), rollout_.head_log_probs().begin() + first,
                                     rollout_.head_log_probs().begin() + first + static_cast<std::ptrdiff_t>(heads));
      }
    }
    if (this->replay) {
      s.accepted.assign(drafts[i].begin(), drafts[i].begin() + static_cast<std::ptrdiff_t>(right));
    } else {
      rollout_.accept(s.session, static_cast<int64_t>(right));
    }
    s.next = draws[at + right];
    s.position += static_cast<int64_t>(right) + 1;
    last_[i].tokens = out[i].tokens;
  }
  return out;
}

std::vector<std::vector<int64_t>> Decoder::propose(const std::vector<Stream>& streams, int64_t count, bool sampled, float temperature) {
  if (last_.size() != streams.size()) throw std::runtime_error("decode: propose() follows a step() of the same streams");
  std::vector<DraftRow> context, queries;
  for (size_t i = 0; i < streams.size(); ++i) {
    const Stream& s = streams[i];
    const Last& l = last_[i];
    // the step's rows from `next` on: each drew the token that follows it; the last of them is the stream's new `next`
    for (size_t j = 0; j + 1 < l.tokens.size(); ++j) context.push_back({s.session, static_cast<int64_t>(l.row + j), l.tokens[j], 0, 0});
    queries.push_back({s.session, static_cast<int64_t>(l.row + l.tokens.size() - 1), s.next, s.seed, s.position + 1});
  }
  return rollout_.draft(context, queries, count, sampled, temperature);
}

}  // namespace flashrt_train::qwen3_5
