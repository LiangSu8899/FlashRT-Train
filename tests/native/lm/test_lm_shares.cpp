// A model cut in shares: a device for each share against one device running them all.
//   test_lm_shares <dir> [layers=0] [profile=bf16|fp32_stream] [devices=0,1] [tokens=48]
// <dir>: a checkpoint and the dumps of dump_reference_qwen3_5.py (the reference sequence's tokens and positions).
// devices: one index for each share, two to four of them (four cuts need a model whose heads divide by four).
// The cut is the arithmetic and the devices are not (models/qwen3_5/rollout.h): the decoder with its shares on their
// devices must give, bit for bit, what it gives with all of them on the first.
//   calls    a script of calls on both (a session in one call, another in pieces next to a third, speculative rows):
//            logits, final states, log-probabilities and draws
//   streams  two streams generated with sampled drafts, three per step (with a draft head): tokens, log-probabilities
//            and the number of steps
// and, as a reading, how far the cut model is from the uncut one (an output projection's accumulation cut in two):
// the logits' relative distance and the mean |d| of the log-probabilities, next to nothing else here; the references
// of test_lm_forward place both against the host.
// With one device in the machine the second configuration is the first again: the script runs, the check is empty.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <sstream>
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

template <typename T>
void bytes_of(std::vector<uint8_t>& all, const std::vector<T>& v) {
  const uint8_t* p = reinterpret_cast<const uint8_t*>(v.data());
  all.insert(all.end(), p, p + v.size() * sizeof(T));
}

// What a decoder gives over the script, as bytes: every call's logits, final states, log-probabilities and draws.
struct Trace {
  std::vector<uint8_t> logits, finals, log_probs, draws, draw_log_probs;
  std::vector<float> logit_values, log_prob_values;
  size_t draw_rows = 0, draw_differ = 0;  // the draws' log-probabilities computed with the draws, against on their own
};

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: %s <checkpoint and reference dir> [layers=0] [profile=bf16|fp32_stream] [devices=0,1] [tokens=48]\n", argv[0]);
    return 2;
  }
  try {
    const std::string dir = argv[1];
    const int64_t layers = argc > 2 ? std::atoll(argv[2]) : 0;
    const std::string profile_name = argc > 3 ? argv[3] : "bf16";
    const qwen3_5::Profile profile = profile_name == "fp32_stream" ? qwen3_5::Profile::fp32_stream : qwen3_5::Profile::bf16;
    std::vector<int> devices{0, device_count() > 1 ? 1 : 0};
    if (argc > 4) {
      devices.clear();
      std::stringstream list(argv[4]);
      for (std::string item; std::getline(list, item, ',');) devices.push_back(std::atoi(item.c_str()));
      if (devices.size() < 2) throw std::runtime_error("devices: two or more indices, a,b[,c,d]");
    }
    const int first = devices[0];
    const int64_t want = argc > 5 ? std::atoll(argv[5]) : 48;
    SafetensorsFile ref(dir + "/reference_float32.safetensors");
    const std::vector<int64_t> ids = read<int64_t>(ref, "input_ids", DType::I64), pos4 = read<int64_t>(ref, "position_ids", DType::I64);
    const int64_t n = static_cast<int64_t>(ids.size());
    const std::vector<int64_t> pos(pos4.begin() + n, pos4.end());
    std::string listed;
    for (int d : devices) listed += (listed.empty() ? "" : ",") + std::to_string(d);
    std::printf("profile %s, %lld rows; %zu shares on device %d, against shares on devices %s\n", profile_name.c_str(), static_cast<long long>(n), devices.size(),
                first, listed.c_str());

    auto rows_of = [&](int32_t session, int64_t from, int64_t to, std::vector<int64_t>& p, int64_t commit = -1) {
      p.clear();
      for (int axis = 0; axis < 3; ++axis) p.insert(p.end(), pos.begin() + axis * n + from, pos.begin() + axis * n + to);
      qwen3_5::SessionRows r{session, to - from, ids.data() + from, p.data()};
      r.commit = commit;
      return r;
    };
    // the script: session 0 takes the sequence in one call; session 1 in growing pieces, each next to a piece of
    // session 2 that is cut elsewhere; then session 0 again with rows that are not kept
    // ask: the draws are asked for with the call (queued behind it) instead of after it
    auto run = [&](qwen3_5::Rollout& r, bool ask = false) {
      Trace t;
      auto take = [&](const std::vector<qwen3_5::SessionRows>& rows) {
        std::vector<int64_t> targets, at;
        std::vector<uint64_t> seeds;
        for (const qwen3_5::SessionRows& s : rows) {
          for (int64_t i = 0; i < s.count; ++i) {
            targets.push_back((s.ids[i] * 7 + 3) % r.config().vocab);
            seeds.push_back(0xabcd0000ull + static_cast<uint64_t>(s.session));
            at.push_back(s.pos[i] + 1);
          }
        }
        const qwen3_5::Rollout::Draws draws{&seeds, &at, 0.9f};
        r.append(rows, ask ? &draws : nullptr);
        const std::vector<uint8_t> logits = r.logits_bytes();
        t.logits.insert(t.logits.end(), logits.begin(), logits.end());
        std::vector<uint16_t> final(static_cast<size_t>(r.rows() * r.config().hidden));
        copy_device_to_host(final.data(), r.final(), final.size() * 2);
        bytes_of(t.finals, final);
        const std::vector<float> lp = r.log_probs(targets);
        bytes_of(t.log_probs, lp);
        t.log_prob_values.insert(t.log_prob_values.end(), lp.begin(), lp.end());
        const std::vector<int64_t> drawn = r.sample(seeds, at, 0.9f);
        bytes_of(t.draws, drawn);
        // the draws' log-probabilities come with the draws; of other targets they are computed on their own: a row's
        // must be the same either way
        const std::vector<float> with = r.log_probs(drawn);
        bytes_of(t.draw_log_probs, with);
        std::vector<int64_t> other = drawn;
        other[0] = (other[0] + 1) % r.config().vocab;
        const std::vector<float> alone = r.log_probs(other);
        for (size_t i = 1; i < drawn.size(); ++i) {
          ++t.draw_rows;
          t.draw_differ += std::memcmp(&with[i], &alone[i], 4) != 0;
        }
        const size_t elem = dtype_size(r.logits_dtype());
        for (size_t i = 0; i < logits.size() / elem; ++i) {
          if (elem == 4) {
            float v;
            std::memcpy(&v, logits.data() + 4 * i, 4);
            t.logit_values.push_back(v);
          } else {
            uint16_t v;
            std::memcpy(&v, logits.data() + 2 * i, 2);
            t.logit_values.push_back(bf16_to_f32(v));
          }
        }
      };
      for (int32_t s = 0; s < 3; ++s) r.reset(s);
      std::vector<int64_t> p0, p1, p2;
      const int64_t half = n / 2;
      take({rows_of(0, 0, half, p0)});
      int64_t a = 0, b = 0;
      for (int64_t piece = 1; a < n || b < n; ++piece) {
        std::vector<qwen3_5::SessionRows> rows;
        const int64_t ta = std::min(n, a + piece), tb = std::min(n, b + 5);
        if (a < n) rows.push_back(rows_of(1, a, ta, p1));
        if (b < n) rows.push_back(rows_of(2, b, tb, p2));
        take(rows);
        a = ta;
        b = tb;
      }
      take({rows_of(0, half, std::min(n, half + 6), p0, 2)});       // two rows kept, the rest speculative
      take({rows_of(0, half + 2, std::min(n, half + 9), p0, -1)});  // the rows after the kept ones, again and further
      return t;
    };
    auto differ = [](const std::vector<uint8_t>& x, const std::vector<uint8_t>& y, size_t width) {
      if (x.size() != y.size()) return std::max(x.size(), y.size()) / width;
      size_t d = 0;
      for (size_t i = 0; i < x.size(); i += width) d += std::memcmp(x.data() + i, y.data() + i, width) != 0;
      return d;
    };

    auto one = std::make_unique<qwen3_5::Rollout>(dir, 3, 1024, layers, profile, std::vector<int>(devices.size(), first));
    auto two = std::make_unique<qwen3_5::Rollout>(dir, 3, 1024, layers, profile, devices);
    const size_t width = dtype_size(one->logits_dtype());
    const Trace t1 = run(*one), t2 = run(*two);
    {
      const size_t d = differ(t1.logits, t2.logits, width) + differ(t1.finals, t2.finals, 2) + differ(t1.log_probs, t2.log_probs, 4) + differ(t1.draws, t2.draws, 8);
      char text[240];
      std::snprintf(text, sizeof text, "calls: a device for each share == one device with all %zu (%zu logits, %zu states, %zu log-probabilities, %zu draws; %zu differ)",
                    devices.size(), t1.logits.size() / width, t1.finals.size() / 2, t1.log_probs.size() / 4, t1.draws.size() / 8, d);
      report(d == 0 && !t1.logits.empty(), text);
    }
    {
      const Trace asked1 = run(*one, true), asked2 = run(*two, true);
      const size_t alone = t1.draw_differ + t2.draw_differ;
      const size_t d = differ(t1.draws, asked1.draws, 8) + differ(t1.draw_log_probs, asked1.draw_log_probs, 4) + differ(t2.draws, asked2.draws, 8) +
                       differ(t2.draw_log_probs, asked2.draw_log_probs, 4) + differ(t1.draw_log_probs, t2.draw_log_probs, 4);
      char text[240];
      std::snprintf(text, sizeof text, "draws: their log-probabilities computed with them == on their own (%zu rows, %zu differ); asked with the call == after it (%zu differ)",
                    t1.draw_rows + t2.draw_rows, alone, d);
      report(alone == 0 && d == 0 && t1.draw_rows > 0, text);
    }
    if (one->has_draft_head()) {
      std::vector<int64_t> every;
      for (int64_t t = 0; t < one->config().vocab; ++t) every.push_back(t);
      auto generate = [&](qwen3_5::Rollout& r) {
        r.set_draft_list(every);
        qwen3_5::Decoder decoder(r);
        std::vector<qwen3_5::Stream> streams(2);
        std::vector<int64_t> p;
        for (int32_t s = 0; s < 2; ++s) {
          r.reset(s);
          r.append({rows_of(s, 0, n - 1, p)});
          streams[static_cast<size_t>(s)] = {s, 0x77770000ull + static_cast<uint64_t>(s), ids[static_cast<size_t>(n - 1)], pos[static_cast<size_t>(n - 1)], {}};
        }
        std::vector<uint8_t> out;
        std::vector<std::vector<int64_t>> drafts(2);
        std::vector<int64_t> made(2, 0);
        int64_t steps = 0;
        while (made[0] < want || made[1] < want) {
          const std::vector<qwen3_5::Emitted> e = decoder.step(streams, drafts);
          for (size_t s = 0; s < 2; ++s) {
            bytes_of(out, e[s].tokens);
            bytes_of(out, e[s].log_probs);
            made[s] += static_cast<int64_t>(e[s].tokens.size());
          }
          drafts = decoder.propose(streams, 3, true);
          for (const auto& d : drafts) bytes_of(out, d);
          ++steps;
        }
        bytes_of(out, std::vector<int64_t>{steps});
        return out;
      };
      const std::vector<uint8_t> g1 = generate(*one), g2 = generate(*two);
      char text[200];
      std::snprintf(text, sizeof text, "streams: tokens, log-probabilities, drafts and steps of two generated streams (%zu bytes, %s)", g1.size(),
                    g1 == g2 ? "the same" : "DIFFERENT");
      report(g1 == g2, text);
    }
    two.reset();
    one.reset();
    {
      qwen3_5::Rollout whole(dir, 3, 1024, layers, profile, std::vector<int>{first});
      const Trace t0 = run(whole);
      {
        const Trace asked = run(whole, true);
        const size_t d = differ(t0.draws, asked.draws, 8) + differ(t0.draw_log_probs, asked.draw_log_probs, 4);
        char text[200];
        std::snprintf(text, sizeof text, "draws of the uncut model: log-probabilities with them == on their own (%zu rows, %zu differ); asked with the call == after it (%zu differ)",
                      t0.draw_rows, t0.draw_differ, d);
        report(t0.draw_differ == 0 && d == 0 && t0.draw_rows > 0, text);
      }
      double num = 0.0, den = 0.0, lp = 0.0;
      for (size_t i = 0; i < t0.logit_values.size(); ++i) {
        num += (static_cast<double>(t1.logit_values[i]) - t0.logit_values[i]) * (static_cast<double>(t1.logit_values[i]) - t0.logit_values[i]);
        den += static_cast<double>(t0.logit_values[i]) * t0.logit_values[i];
      }
      for (size_t i = 0; i < t0.log_prob_values.size(); ++i) lp += std::fabs(static_cast<double>(t1.log_prob_values[i]) - t0.log_prob_values[i]);
      std::printf("reading: the cut model against the uncut one: logits %.3e (relative), log-probabilities mean |d| %.4f over %zu rows; draws equal %zu of %zu\n",
                  std::sqrt(num / std::max(den, 1e-300)), lp / static_cast<double>(std::max<size_t>(t0.log_prob_values.size(), 1)), t0.log_prob_values.size(),
                  t0.draws.size() / 8 - differ(t0.draws, t1.draws, 8), t0.draws.size() / 8);
    }
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 2;
  }
  std::printf(failures ? "%d FAILED\n" : "all ok\n", failures);
  return failures ? 1 : 0;
}
