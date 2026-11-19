// Tokens per step of generation with the draft head on a recorded trajectory's contexts.
//   generate_trajectory <checkpoint dir with mtp*.safetensors> <trajectory.safetensors> [profile=fp32_stream|bf16]
//                       [drafts=3] [mode=sampled|greedy|none] [tokens per turn=256] [turns=8] [check=0]
// The trajectory (the export replay_trajectory reads) is given to a session up to each turn's start; from there a
// fork of the session generates on its own (its seed and the positions address the draws) for `tokens per turn`
// tokens, with `drafts` drafts per step from the head, and is thrown away. Printed per turn and in total: tokens,
// steps, tokens per step, and how often the first, second, .. draft was right given the ones before it.
// check=1: the first turn is also generated without drafts and compared, token by token and log-probability by
// log-probability.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "core/safetensors.h"
#include "models/qwen3_5/decode.h"

using namespace flashrt_train;

namespace {

template <typename T>
std::vector<T> read(const SafetensorsFile& f, const std::string& name, DType dtype) {
  const SafetensorsEntry* e = f.find(name);
  if (!e || e->dtype != dtype) throw std::runtime_error("trajectory: no tensor " + name + " of the expected dtype");
  std::vector<T> v(static_cast<size_t>(numel(e->shape)));
  std::memcpy(v.data(), f.data(*e), v.size() * sizeof(T));
  return v;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 3) {
    std::fprintf(stderr, "usage: %s <checkpoint dir> <trajectory.safetensors> [profile] [drafts=3] [mode=sampled|greedy|none] [tokens per turn=256] [turns=8] [check=0]\n", argv[0]);
    return 2;
  }
  try {
    const std::string profile_name = argc > 3 ? argv[3] : "fp32_stream";
    const qwen3_5::Profile profile = profile_name == "bf16" ? qwen3_5::Profile::bf16 : qwen3_5::Profile::fp32_stream;
    const int64_t k = argc > 4 ? std::atoll(argv[4]) : 3;
    const std::string mode = argc > 5 ? argv[5] : "sampled";
    const int64_t per_turn = argc > 6 ? std::atoll(argv[6]) : 256, max_turns = argc > 7 ? std::atoll(argv[7]) : 8;
    const bool check = argc > 8 && std::atoi(argv[8]) != 0;
    SafetensorsFile file(argv[2]);
    const std::vector<int64_t> ids = read<int64_t>(file, "input_ids", DType::I64), pos4 = read<int64_t>(file, "position_ids", DType::I64);
    const std::vector<int32_t> image_rows = read<int32_t>(file, "image_rows", DType::I32);
    const std::vector<float> image = read<float>(file, "image_embeds", DType::F32);
    const std::vector<uint8_t> generated = read<uint8_t>(file, "generated", DType::U8);
    const int64_t n = static_cast<int64_t>(ids.size());
    qwen3_5::Rollout rollout(argv[1], 2, (n + per_turn + 8 + 255) / 256 * 256, 0, profile);
    if (mode != "none" && !rollout.has_draft_head()) throw std::runtime_error("the checkpoint directory has no mtp*.safetensors");
    qwen3_5::Decoder decoder(rollout);
    std::vector<int32_t> at(static_cast<size_t>(n), -1);
    for (size_t i = 0; i < image_rows.size(); ++i) at[static_cast<size_t>(image_rows[i])] = static_cast<int32_t>(i);
    std::vector<uint16_t> rounded;
    if (profile == qwen3_5::Profile::bf16) {
      rounded.resize(image.size());
      for (size_t i = 0; i < image.size(); ++i) rounded[i] = f32_to_bf16(image[i]);
    }
    const void* given = profile == qwen3_5::Profile::bf16 ? static_cast<const void*>(rounded.data()) : static_cast<const void*>(image.data());
    // a turn starts at row t (the row that draws the turn's first token) where generated[t] and not generated[t - 1]
    std::vector<int64_t> starts;
    for (int64_t t = 0; t + 1 < n; ++t)
      if (generated[static_cast<size_t>(t)] && (t == 0 || !generated[static_cast<size_t>(t - 1)])) starts.push_back(t);
    std::printf("trajectory: %lld tokens, %zu turns; profile %s, %lld drafts per step (%s), up to %lld tokens per turn, %lld turns\n", static_cast<long long>(n),
                starts.size(), profile_name.c_str(), static_cast<long long>(k), mode.c_str(), static_cast<long long>(per_turn), static_cast<long long>(max_turns));
    auto give = [&](int64_t from, int64_t to) {  // rows [from, to) of the recording to session 0
      for (int64_t a = from; a < to; a += 256) {
        const int64_t count = std::min<int64_t>(256, to - a);
        std::vector<int64_t> p;
        for (int axis = 1; axis < 4; ++axis) p.insert(p.end(), pos4.begin() + axis * n + a, pos4.begin() + axis * n + a + count);
        rollout.append({{0, count, ids.data() + a, p.data(), given, at.data() + a}});
      }
    };
    struct Run {
      std::vector<int64_t> tokens;
      std::vector<float> log_probs;
      int64_t steps = 0;
      double seconds = 0.0;
      std::vector<int64_t> tried, right;  // per draft index
    };
    auto run = [&](int64_t start, const std::string& how, int64_t limit) {
      rollout.fork(0, 1);
      std::vector<qwen3_5::Stream> streams = {{1, 0x5eed0000ull + static_cast<uint64_t>(start), ids[static_cast<size_t>(start)], pos4[static_cast<size_t>(n + start)], {}}};
      std::vector<std::vector<int64_t>> drafts(1);
      Run r;
      r.tried.assign(static_cast<size_t>(k), 0);
      r.right.assign(static_cast<size_t>(k), 0);
      const auto t0 = std::chrono::steady_clock::now();
      while (static_cast<int64_t>(r.tokens.size()) < limit) {
        const size_t offered = drafts[0].size();
        const std::vector<qwen3_5::Emitted> e = decoder.step(streams, drafts);
        const size_t ok = e[0].tokens.size() - 1;
        for (size_t j = 0; j < offered && j <= ok; ++j) {
          ++r.tried[j];
          r.right[j] += j < ok;
        }
        r.tokens.insert(r.tokens.end(), e[0].tokens.begin(), e[0].tokens.end());
        r.log_probs.insert(r.log_probs.end(), e[0].log_probs.begin(), e[0].log_probs.end());
        ++r.steps;
        if (how != "none") drafts = decoder.propose(streams, k, how == "sampled");
      }
      r.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      return r;
    };
    int64_t given_to = 0, tokens = 0, steps = 0;
    double seconds = 0.0;
    std::vector<int64_t> tried(static_cast<size_t>(k), 0), right(static_cast<size_t>(k), 0);
    for (size_t turn = 0; turn < starts.size() && static_cast<int64_t>(turn) < max_turns; ++turn) {
      const int64_t start = starts[turn];
      give(given_to, start);  // the row `start` itself is the stream's `next`
      given_to = start;
      const Run r = run(start, mode, per_turn);
      tokens += static_cast<int64_t>(r.tokens.size());
      steps += r.steps;
      seconds += r.seconds;
      for (int64_t j = 0; j < k; ++j) {
        tried[static_cast<size_t>(j)] += r.tried[static_cast<size_t>(j)];
        right[static_cast<size_t>(j)] += r.right[static_cast<size_t>(j)];
      }
      std::printf("turn %zu at %lld: %zu tokens in %lld steps, %.3f per step, %.1f ms per step\n", turn, static_cast<long long>(start), r.tokens.size(),
                  static_cast<long long>(r.steps), static_cast<double>(r.tokens.size()) / r.steps, 1e3 * r.seconds / r.steps);
      if (check && turn == 0 && mode != "none") {
        const Run plain = run(start, "none", per_turn);
        size_t d = 0;
        for (int64_t i = 0; i < per_turn; ++i) {
          d += plain.tokens[static_cast<size_t>(i)] != r.tokens[static_cast<size_t>(i)];
          d += std::memcmp(&plain.log_probs[static_cast<size_t>(i)], &r.log_probs[static_cast<size_t>(i)], 4) != 0;
        }
        std::printf("%s  turn 0 without drafts: %zu of %lld tokens and log-probabilities differ; %.1f ms per step without drafts\n", d == 0 ? "ok  " : "FAIL", d,
                    static_cast<long long>(2 * per_turn), 1e3 * plain.seconds / plain.steps);
      }
    }
    std::printf("total: %lld tokens in %lld steps, %.3f tokens per step, %.1f ms per step;", static_cast<long long>(tokens), static_cast<long long>(steps),
                static_cast<double>(tokens) / std::max<int64_t>(steps, 1), 1e3 * seconds / std::max<int64_t>(steps, 1));
    for (int64_t j = 0; j < k; ++j)
      std::printf(" draft %lld right %.3f (%lld)", static_cast<long long>(j + 1),
                  static_cast<double>(right[static_cast<size_t>(j)]) / std::max<int64_t>(tried[static_cast<size_t>(j)], 1), static_cast<long long>(tried[static_cast<size_t>(j)]));
    std::printf("\n");
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 2;
  }
  return 0;
}
