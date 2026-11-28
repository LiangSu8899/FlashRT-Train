// The draft head (models/qwen3_5/draft.cpp) against a reference of it, and generation with its drafts.
//   test_lm_draft <dir> [layers=0] [profile=bf16|fp32_stream] [tokens=64]
// <dir>: a checkpoint with mtp*.safetensors and the dumps of dump_reference_qwen3_5.py that hold the head's reference
// (reference_float32.safetensors, reference_bfloat16.safetensors: mtp_first, mtp_logits, mtp_chain_*).
//   first    the head's output at every row of the reference sequence (each fused with the token after it) against
//            the reference in fp32, next to the reference's own bf16 against it; the first drafts against the
//            reference's (a draft is an argmax: counted, not gated)
//   chain    three chained drafts from a few rows: the states against the reference's, the tokens counted
//   drafts   two streams generated with the head's drafts, greedy and sampled with the draws' noise, three per
//            step: tokens and log-probabilities == those without drafts, bit for bit; tokens per step printed
// The head reads the engine's own final states, the reference its own: under the bf16 profile both are the stock
// bf16 forward's, to rounding.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "core/safetensors.h"
#include "models/qwen3_5/decode.h"

using namespace flashrt_train;

namespace {

int failures = 0;
void report(bool ok, const std::string& text) {
  std::printf("%s  %s\n", ok ? "ok  " : "FAIL", text.c_str());
  if (!ok) ++failures;
}

template <typename T>
std::vector<T> read(const SafetensorsFile& f, const std::string& name, DType dtype) {
  const SafetensorsEntry* e = f.find(name);
  if (!e || e->dtype != dtype) throw std::runtime_error("reference: no tensor " + name + " of the expected dtype");
  std::vector<T> v(static_cast<size_t>(numel(e->shape)));
  std::memcpy(v.data(), f.data(*e), v.size() * sizeof(T));
  return v;
}

double rel_l2(const float* got, const float* want, size_t n) {
  double num = 0.0, den = 0.0;
  for (size_t i = 0; i < n; ++i) {
    if (!std::isfinite(got[i])) return 1e30;
    num += (static_cast<double>(got[i]) - want[i]) * (static_cast<double>(got[i]) - want[i]);
    den += static_cast<double>(want[i]) * want[i];
  }
  return std::sqrt(num / std::max(den, 1e-300));
}

struct Generated {
  std::vector<int64_t> tokens;
  std::vector<float> log_probs;
  int steps = 0;
};

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: %s <checkpoint and reference dir> [layers=0] [profile=bf16|fp32_stream] [tokens=64]\n", argv[0]);
    return 2;
  }
  try {
    const std::string dir = argv[1];
    const int64_t layers = argc > 2 ? std::atoll(argv[2]) : 0;
    const std::string profile_name = argc > 3 ? argv[3] : "bf16";
    const int64_t want = argc > 4 ? std::atoll(argv[4]) : 64;
    const qwen3_5::Profile profile = profile_name == "fp32_stream" ? qwen3_5::Profile::fp32_stream : qwen3_5::Profile::bf16;
    SafetensorsFile ref32(dir + "/reference_float32.safetensors"), ref16(dir + "/reference_bfloat16.safetensors");
    const std::vector<int64_t> ids = read<int64_t>(ref32, "input_ids", DType::I64), pos4 = read<int64_t>(ref32, "position_ids", DType::I64);
    const int64_t n = static_cast<int64_t>(ids.size());
    const std::vector<int64_t> pos(pos4.begin() + n, pos4.end());
    qwen3_5::Rollout rollout(dir, 2, 4096, layers, profile);
    if (!rollout.has_draft_head()) throw std::runtime_error("the checkpoint directory has no mtp*.safetensors");
    const int64_t H = rollout.config().hidden, V = rollout.config().vocab;
    std::printf("profile %s, %lld rows\n", profile_name.c_str(), static_cast<long long>(n));
    rollout.keep_draft_states = true;
    // a model cut in shares drafts from a list: the list of every token, which drafts what no list does
    std::vector<int64_t> every;
    for (int64_t t = 0; t < V; ++t) every.push_back(t);
    const bool cut = rollout.shares() > 1;
    if (cut) rollout.set_draft_list(every);
    std::printf("shares: %lld\n", static_cast<long long>(rollout.shares()));

    // ---- first: every row but the last, fused with the token after it ----
    rollout.append({{0, n, ids.data(), pos.data()}});
    {
      std::vector<qwen3_5::DraftRow> queries;
      for (int64_t r = 0; r + 1 < n; ++r) queries.push_back({0, r, ids[static_cast<size_t>(r + 1)], 0, 0});
      const std::vector<std::vector<int64_t>> drafts = rollout.draft({}, queries, 1, false);
      const std::vector<float> want32 = read<float>(ref32, "mtp_first", DType::F32), want16 = read<float>(ref16, "mtp_first", DType::F32);
      const std::vector<float> logits32 = read<float>(ref32, "mtp_logits", DType::F32);
      const std::vector<float>& got = rollout.draft_states.at(0);
      const size_t count = static_cast<size_t>((n - 1) * H);
      const double e = rel_l2(got.data(), want32.data(), count), h = rel_l2(want16.data(), want32.data(), count), eh = rel_l2(got.data(), want16.data(), count);
      size_t same = 0;
      for (int64_t r = 0; r + 1 < n; ++r) {
        const float* row = logits32.data() + r * V;
        same += drafts[static_cast<size_t>(r)][0] == std::max_element(row, row + V) - row;
      }
      char text[240];
      std::snprintf(text, sizeof text, "first: the head's outputs against the reference in fp32 %.3e, the reference's bf16 against it %.3e, engine against that %.3e (sanity 0.05); first drafts equal to the reference's: %zu of %lld",
                    e, h, eh, same, static_cast<long long>(n - 1));
      report(e < 0.05, text);
    }

    // ---- chain: three drafts from a few rows ----
    {
      const std::vector<int64_t> rows = read<int64_t>(ref32, "mtp_chain_rows", DType::I64), tokens = read<int64_t>(ref32, "mtp_chain_tokens", DType::I64);
      const std::vector<float> states = read<float>(ref32, "mtp_chain_out", DType::F32), states16 = read<float>(ref16, "mtp_chain_out", DType::F32);
      const std::vector<int64_t> tokens16 = read<int64_t>(ref16, "mtp_chain_tokens", DType::I64);
      // one chain at a time, from the last row down: a chain writes the head's keys and values of the positions after
      // its row, which are another chain's context when that chain starts further on
      std::vector<std::vector<int64_t>> drafts(rows.size());
      std::vector<std::vector<std::vector<float>>> chain_states(rows.size());
      for (size_t i = rows.size(); i-- > 0;) {
        drafts[i] = rollout.draft({}, {{0, rows[i], ids[static_cast<size_t>(rows[i] + 1)], 0, 0}}, 3, false)[0];
        chain_states[i] = rollout.draft_states;
      }
      size_t same = 0;
      double worst[3] = {0.0, 0.0, 0.0}, host[3] = {0.0, 0.0, 0.0};
      for (size_t i = 0; i < rows.size(); ++i) {
        bool followed = true, host_followed = true;  // a state is comparable while the chain took the fp32 reference's tokens
        for (int j = 0; j < 3; ++j) {
          const size_t at = (i * 3 + static_cast<size_t>(j)) * static_cast<size_t>(H);
          if (followed) worst[j] = std::max(worst[j], rel_l2(chain_states[i].at(static_cast<size_t>(j)).data(), states.data() + at, static_cast<size_t>(H)));
          if (host_followed) host[j] = std::max(host[j], rel_l2(states16.data() + at, states.data() + at, static_cast<size_t>(H)));
          const bool equal = drafts[i][static_cast<size_t>(j)] == tokens[i * 3 + static_cast<size_t>(j)];
          same += equal;
          followed = followed && equal;
          host_followed = host_followed && tokens16[i * 3 + static_cast<size_t>(j)] == tokens[i * 3 + static_cast<size_t>(j)];
        }
      }
      char text[280];
      std::snprintf(text, sizeof text, "chain: the states of drafts 1 / 2 / 3 against the reference in fp32, worst row %.3e / %.3e / %.3e; the reference's bf16 against it %.3e / %.3e / %.3e (sanity 0.05); drafts equal to the reference's: %zu of %zu",
                    worst[0], worst[1], worst[2], host[0], host[1], host[2], same, rows.size() * 3);
      report(std::max({worst[0], worst[1], worst[2]}) < 0.05, text);
    }
    rollout.keep_draft_states = false;

    // ---- generation with the head's drafts ----
    qwen3_5::Decoder decoder(rollout);
    const std::vector<uint64_t> seeds = {1234, 987654321};
    auto generate = [&](int mode) {  // 0 no drafts; 1 greedy drafts; 2 drafts sampled with the draws' noise
      std::vector<qwen3_5::Stream> streams(2);
      std::vector<int64_t> prompt_pos;
      for (int axis = 0; axis < 3; ++axis) prompt_pos.insert(prompt_pos.end(), pos.begin() + axis * n, pos.begin() + axis * n + n - 1);
      for (int s = 0; s < 2; ++s) {
        rollout.reset(s);
        rollout.append({{s, n - 1, ids.data(), prompt_pos.data()}});
        streams[static_cast<size_t>(s)] = {s, seeds[static_cast<size_t>(s)], ids[static_cast<size_t>(n - 1)], pos[static_cast<size_t>(n - 1)], {}};
      }
      std::vector<Generated> out(2);
      std::vector<std::vector<int64_t>> drafts(2);
      while (static_cast<int64_t>(out[0].tokens.size()) < want || static_cast<int64_t>(out[1].tokens.size()) < want) {
        const std::vector<qwen3_5::Emitted> e = decoder.step(streams, drafts);
        for (size_t s = 0; s < 2; ++s) {
          out[s].tokens.insert(out[s].tokens.end(), e[s].tokens.begin(), e[s].tokens.end());
          out[s].log_probs.insert(out[s].log_probs.end(), e[s].log_probs.begin(), e[s].log_probs.end());
          ++out[s].steps;
        }
        if (mode != 0) drafts = decoder.propose(streams, 3, mode == 2);
      }
      return out;
    };
    const std::vector<Generated> plain = generate(0);
    {
      // a fork of a stream's session generates what the session does
      std::vector<int64_t> prompt_pos;
      for (int axis = 0; axis < 3; ++axis) prompt_pos.insert(prompt_pos.end(), pos.begin() + axis * n, pos.begin() + axis * n + n - 1);
      rollout.reset(0);
      rollout.reset(1);
      rollout.append({{0, n - 1, ids.data(), prompt_pos.data()}});
      rollout.fork(0, 1);
      std::vector<qwen3_5::Stream> streams = {{1, seeds[0], ids[static_cast<size_t>(n - 1)], pos[static_cast<size_t>(n - 1)], {}}};
      std::vector<std::vector<int64_t>> drafts(1);
      std::vector<int64_t> tokens;
      while (static_cast<int64_t>(tokens.size()) < want) {
        const std::vector<qwen3_5::Emitted> e = decoder.step(streams, drafts);
        tokens.insert(tokens.end(), e[0].tokens.begin(), e[0].tokens.end());
        drafts = decoder.propose(streams, 3, true);
      }
      size_t d = 0;
      for (int64_t i = 0; i < want; ++i) d += tokens[static_cast<size_t>(i)] != plain[0].tokens[static_cast<size_t>(i)];
      report(d == 0, "fork: a copy of a session, with sampled drafts, generates the session's tokens (" + std::to_string(d) + " differ)");
    }
    // the last two rounds draft from a list of the vocabulary: every token (the drafts, so the steps, of no list), then
    // two tokens of every three (fewer drafts right, the same output)
    const char* names[] = {"", "greedy", "sampled with the draws' noise", "sampled, from a list of every token", "sampled, from a list of two tokens in three"};
    std::vector<int64_t> steps_sampled;
    for (int round = 1; round <= 4; ++round) {
      const int mode = round == 1 ? 1 : 2;
      std::vector<int64_t> list;
      const int64_t vocab = rollout.config().vocab;
      for (int64_t t = 0; t < vocab && round >= 3; ++t)
        if (round == 3 || t % 3 != 0) list.push_back(t);
      rollout.set_draft_list(list.empty() && cut ? every : list);
      const std::vector<Generated> got = generate(mode);
      size_t d = 0;
      double per_step = 0.0;
      for (size_t s = 0; s < 2; ++s) {
        for (int64_t i = 0; i < want; ++i) {
          d += got[s].tokens[static_cast<size_t>(i)] != plain[s].tokens[static_cast<size_t>(i)];
          d += std::memcmp(&got[s].log_probs[static_cast<size_t>(i)], &plain[s].log_probs[static_cast<size_t>(i)], 4) != 0;
        }
        per_step += static_cast<double>(got[s].tokens.size()) / got[s].steps / 2.0;
      }
      char text[240];
      std::snprintf(text, sizeof text, "drafts %s: tokens and log-probabilities == without drafts (%zu of %lld differ); %.2f tokens per step", names[round], d,
                    static_cast<long long>(4 * want), per_step);
      report(d == 0, text);
      if (round == 2) steps_sampled = {got[0].steps, got[1].steps};
      if (round == 3)
        report(got[0].steps == steps_sampled[0] && got[1].steps == steps_sampled[1], "a list of every token drafts what no list does (the same steps)");
    }
    rollout.set_draft_list(cut ? every : std::vector<int64_t>{});
    {
      // the drafts that were right kept (the default) against given again as committed rows: the same streams
      const std::vector<Generated> kept = generate(2);
      decoder.replay = true;
      const std::vector<Generated> again = generate(2);
      decoder.replay = false;
      size_t d = 0;
      for (size_t s = 0; s < 2; ++s) {
        d += kept[s].steps != again[s].steps;
        for (int64_t i = 0; i < want; ++i) {
          d += kept[s].tokens[static_cast<size_t>(i)] != again[s].tokens[static_cast<size_t>(i)];
          d += std::memcmp(&kept[s].log_probs[static_cast<size_t>(i)], &again[s].log_probs[static_cast<size_t>(i)], 4) != 0;
        }
      }
      report(d == 0, "kept: right drafts kept == right drafts given again (tokens, log-probabilities, steps; " + std::to_string(d) + " differ)");
    }
    {
      // a draft window: the head's attention sees the end of a long context. What is generated does not move; a
      // window wider than the context drafts what no window does; a narrow one drafts something else (a reading).
      const int64_t length = 2 * qwen3_5::Rollout::kAttentionChunk + 300;  // text rows: the reference's tokens over and over
      std::vector<int64_t> long_ids(static_cast<size_t>(length)), long_pos(static_cast<size_t>(3 * length));
      for (int64_t i = 0; i < length; ++i) {
        long_ids[static_cast<size_t>(i)] = ids[static_cast<size_t>(i % n)];
        for (int axis = 0; axis < 3; ++axis) long_pos[static_cast<size_t>(axis * length + i)] = i;
      }
      struct Round {
        std::vector<int64_t> tokens, drafts;
        std::vector<float> log_probs;
        int64_t steps = 0;
      };
      auto round = [&](int64_t window, bool drafting) {
        rollout.set_draft_window(window);
        rollout.reset(0);
        rollout.reset(1);
        for (int64_t at = 0; at < length - 1;) {  // the prompt in pieces
          const int64_t to = std::min(length - 1, at + 512);
          std::vector<int64_t> p;
          for (int axis = 0; axis < 3; ++axis) p.insert(p.end(), long_pos.begin() + axis * length + at, long_pos.begin() + axis * length + to);
          rollout.append({{0, to - at, long_ids.data() + at, p.data()}});
          at = to;
        }
        std::vector<qwen3_5::Stream> streams = {{0, seeds[0], long_ids[static_cast<size_t>(length - 1)], length - 1, {}}};
        std::vector<std::vector<int64_t>> drafts(1);
        Round out;
        while (static_cast<int64_t>(out.tokens.size()) < want) {
          const std::vector<qwen3_5::Emitted> e = decoder.step(streams, drafts);
          out.tokens.insert(out.tokens.end(), e[0].tokens.begin(), e[0].tokens.end());
          out.log_probs.insert(out.log_probs.end(), e[0].log_probs.begin(), e[0].log_probs.end());
          ++out.steps;
          if (drafting) drafts = decoder.propose(streams, 3, true);
          out.drafts.insert(out.drafts.end(), drafts[0].begin(), drafts[0].end());
        }
        return out;
      };
      const Round none = round(0, false), whole = round(0, true), wide = round(4 * length, true), narrow = round(256, true);
      rollout.set_draft_window(0);
      size_t d = 0;
      for (const Round* r : {&whole, &wide, &narrow}) {
        for (int64_t i = 0; i < want; ++i) {
          d += r->tokens[static_cast<size_t>(i)] != none.tokens[static_cast<size_t>(i)];
          d += std::memcmp(&r->log_probs[static_cast<size_t>(i)], &none.log_probs[static_cast<size_t>(i)], 4) != 0;
        }
      }
      report(d == 0, "window: tokens and log-probabilities == without drafts, whatever the head sees (" + std::to_string(d) + " differ)");
      report(wide.drafts == whole.drafts && wide.steps == whole.steps, "window: wider than the context drafts what the whole context does");
      size_t moved = 0;
      for (size_t i = 0; i < std::min(narrow.drafts.size(), whole.drafts.size()); ++i) moved += narrow.drafts[i] != whole.drafts[i];
      std::printf("reading: a window of 256 rows on %lld: %zu of %zu drafts differ from the whole context's; %.2f tokens per step against %.2f\n",
                  static_cast<long long>(length), moved, whole.drafts.size(), static_cast<double>(narrow.tokens.size()) / static_cast<double>(narrow.steps),
                  static_cast<double>(whole.tokens.size()) / static_cast<double>(whole.steps));
    }
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 2;
  }
  std::printf(failures ? "%d FAILED\n" : "all ok\n", failures);
  return failures ? 1 : 0;
}
