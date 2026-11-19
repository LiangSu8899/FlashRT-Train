// The Qwen3.5-family decoder as a function of rows (models/qwen3_5/rollout) against the host's own forward.
//   test_lm_forward <dir> [layers=0] [sanity=0.05] [reference A=reference_float32] [reference B=reference_bfloat16]
//                   [profile=bf16|fp32_stream]
// <dir>: a checkpoint in the family's layout (config.json, model*.safetensors) and two dumps of
// tools/hosts/transformers/dump_reference_qwen3_5.py, <dir>/<reference>.safetensors.
//
// Reading: at every boundary of the forward (the embedding, each layer's token mixer and output, the final norm, the
// logits) the engine's relative L2 distance to the host's forward A, printed next to the host's own forward B
// against A. With A the host in fp32 and B the host in bf16, or A and B the host in bf16 on two devices, the second
// column is what the host differs from itself by rounding alone; the engine computes in bf16 with the host's rounding
// points and other accumulation orders, so its distance is expected at the host's own. The columns are for reading
// side by side. The check fails only on a distance beyond `sanity` (an arithmetic error, not rounding).
// Bit-level checks (logits and final states as bf16 codes):
//   cut      the rows appended in one call == the same rows appended in pieces of 1, 2, 3, ... rows
//   batch    a session alone == the session appended next to another one with other tokens, in other pieces
// Control: the same rows with two positions swapped must differ.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

#include "core/cuda_buffer.h"
#include "core/safetensors.h"
#include "models/qwen3_5/rollout.h"

using namespace flashrt_train;

namespace {

int failures = 0;
void report(bool ok, const std::string& text) {
  std::printf("%s  %s\n", ok ? "ok  " : "FAIL", text.c_str());
  if (!ok) ++failures;
}

std::vector<float> floats(const SafetensorsFile& f, const std::string& name) {
  const SafetensorsEntry* e = f.find(name);
  if (!e || e->dtype != DType::F32) throw std::runtime_error("reference: no f32 tensor " + name);
  std::vector<float> v(static_cast<size_t>(numel(e->shape)));
  std::memcpy(v.data(), f.data(*e), v.size() * 4);
  return v;
}

std::vector<int64_t> ints(const SafetensorsFile& f, const std::string& name) {
  const SafetensorsEntry* e = f.find(name);
  if (!e || e->dtype != DType::I64) throw std::runtime_error("reference: no int64 tensor " + name);
  std::vector<int64_t> v(static_cast<size_t>(numel(e->shape)));
  std::memcpy(v.data(), f.data(*e), v.size() * 8);
  return v;
}

double rel_l2(const std::vector<float>& got, const std::vector<float>& want) {
  if (got.size() != want.size()) return 1e30;
  double num = 0.0, den = 0.0;
  for (size_t i = 0; i < got.size(); ++i) {
    if (!std::isfinite(got[i])) return 1e30;
    num += (static_cast<double>(got[i]) - want[i]) * (static_cast<double>(got[i]) - want[i]);
    den += static_cast<double>(want[i]) * want[i];
  }
  return std::sqrt(num / std::max(den, 1e-300));
}

// A device tensor's elements as their bits (bf16 codes or fp32 words) and as values.
struct Bits {
  std::vector<uint8_t> bytes;
  size_t width = 2;
  size_t count() const { return bytes.size() / width; }
};

Bits download(const void* device, DType dtype, int64_t n) {
  Bits b;
  b.width = dtype_size(dtype);
  b.bytes.resize(static_cast<size_t>(n) * b.width);
  copy_device_to_host(b.bytes.data(), device, b.bytes.size());
  return b;
}

std::vector<float> values(const Bits& b) {
  std::vector<float> v(b.count());
  if (b.width == 4) {
    std::memcpy(v.data(), b.bytes.data(), b.bytes.size());
  } else {
    for (size_t i = 0; i < v.size(); ++i) {
      uint16_t code;
      std::memcpy(&code, b.bytes.data() + 2 * i, 2);
      v[i] = bf16_to_f32(code);
    }
  }
  return v;
}

void extend(Bits& a, const Bits& b) {
  a.width = b.width;
  a.bytes.insert(a.bytes.end(), b.bytes.begin(), b.bytes.end());
}

size_t differing(const Bits& a, const Bits& b) {
  if (a.bytes.size() != b.bytes.size()) return std::max(a.count(), b.count());
  size_t n = 0;
  for (size_t i = 0; i < a.count(); ++i) n += std::memcmp(a.bytes.data() + i * a.width, b.bytes.data() + i * a.width, a.width) != 0;
  return n;
}

// Appends rows [from, to) of the reference sequence to a session and returns (logits, final) of those rows.
struct Out {
  Bits logits, final;
};

Out append(qwen3_5::Rollout& r, const std::vector<qwen3_5::SessionRows>& rows) {
  r.append(rows);
  Bits logits;
  logits.width = dtype_size(r.logits_dtype());
  logits.bytes = r.logits_bytes();
  return {logits, download(r.final(), DType::BF16, r.rows() * r.config().hidden)};
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: %s <checkpoint and reference dir> [layers=0] [sanity=0.05] [reference A] [reference B] [profile]\n", argv[0]);
    return 2;
  }
  const std::string dir = argv[1];
  const int64_t layers = argc > 2 ? std::atoll(argv[2]) : 0;
  const double sanity = argc > 3 ? std::atof(argv[3]) : 0.05;
  try {
    const std::string name_a = argc > 4 ? argv[4] : "reference_float32", name_b = argc > 5 ? argv[5] : "reference_bfloat16";
    SafetensorsFile ref32(dir + "/" + name_a + ".safetensors"), ref16(dir + "/" + name_b + ".safetensors");
    std::printf("A = host %s, B = host %s\n", name_a.c_str(), name_b.c_str());
    const std::vector<int64_t> ids = ints(ref32, "input_ids");
    const std::vector<int64_t> pos4 = ints(ref32, "position_ids");
    const int64_t n = static_cast<int64_t>(ids.size());
    const std::vector<int64_t> pos(pos4.begin() + n, pos4.end());  // (t, h, w): the text row is not a rotary axis

    const std::string profile_name = argc > 6 ? argv[6] : "bf16";
    if (profile_name != "bf16" && profile_name != "fp32_stream") throw std::runtime_error("profile must be bf16 or fp32_stream");
    const qwen3_5::Profile profile = profile_name == "fp32_stream" ? qwen3_5::Profile::fp32_stream : qwen3_5::Profile::bf16;
    std::printf("profile %s\n", profile_name.c_str());
    qwen3_5::Rollout rollout(dir, 4, 1024, layers, profile);
    const qwen3_5::Config& c = rollout.config();
    std::printf("decoder: %lld layers, hidden %lld, %lld/%lld attention heads, %lld/%lld delta heads, vocab %lld; %lld rows\n",
                static_cast<long long>(c.layers), static_cast<long long>(c.hidden), static_cast<long long>(c.heads),
                static_cast<long long>(c.kv_heads), static_cast<long long>(c.key_heads), static_cast<long long>(c.value_heads),
                static_cast<long long>(c.vocab), static_cast<long long>(n));

    // ---- against the host, boundary by boundary ----
    std::map<std::string, std::vector<float>> got;
    std::vector<std::string> order;
    rollout.tap = [&](const std::string& name, const void* data, DType dtype, int64_t rows, int64_t dim) {
      got[name] = values(download(data, dtype, rows * dim));
      order.push_back(name);
    };
    const Out whole = append(rollout, {{0, n, ids.data(), pos.data()}});
    rollout.tap = nullptr;
    if (!got.count("logits")) {  // a model cut in shares has its logits in shares
      got["logits"] = values(whole.logits);
      order.push_back("logits");
    }
    std::printf("shares: %lld\n", static_cast<long long>(rollout.shares()));
    std::printf("%-10s %14s %14s %14s\n", "boundary", "engine - A", "B - A", "engine - B");
    double worst = 0.0;
    for (const std::string& name : order) {
      const std::vector<float> want32 = floats(ref32, name), want16 = floats(ref16, name);
      const double e32 = rel_l2(got[name], want32), h = rel_l2(want16, want32), e16 = rel_l2(got[name], want16);
      worst = std::max(worst, e32);
      std::printf("%-10s %14.3e %14.3e %14.3e\n", name.c_str(), e32, h, e16);
    }
    // log-probabilities from each side's logits, at two targets per row: the sequence's next token (an arbitrary
    // token here: the tail of the distribution) and the token A's logits rank first (a token a sampler would draw)
    {
      const std::vector<float> za = floats(ref32, "logits"), zb = floats(ref16, "logits");
      std::vector<int64_t> next(ids.begin() + 1, ids.end()), top(static_cast<size_t>(n));
      next.push_back(ids[0]);
      for (int64_t r = 0; r < n; ++r) {
        const float* row = za.data() + r * c.vocab;
        top[static_cast<size_t>(r)] = std::max_element(row, row + c.vocab) - row;
      }
      auto host_lp = [&](const std::vector<float>& z, const std::vector<int64_t>& target) {
        std::vector<double> lp(static_cast<size_t>(n));
        for (int64_t r = 0; r < n; ++r) {
          const float* row = z.data() + r * c.vocab;
          double m = row[0], sum = 0.0;
          for (int64_t i = 0; i < c.vocab; ++i) m = std::max<double>(m, row[i]);
          for (int64_t i = 0; i < c.vocab; ++i) sum += std::exp(row[i] - m);
          lp[static_cast<size_t>(r)] = row[target[static_cast<size_t>(r)]] - (m + std::log(sum));
        }
        return lp;
      };
      double kernel = 0.0;
      for (const auto& [label, target] : {std::pair<const char*, const std::vector<int64_t>*>{"the next token", &next}, {"A's first token", &top}}) {
        const std::vector<float> engine = rollout.log_probs(*target);
        const std::vector<double> own = host_lp(got["logits"], *target), a = host_lp(za, *target), b = host_lp(zb, *target);
        double ea = 0.0, ba = 0.0, eb = 0.0, mean_lp = 0.0;
        for (int64_t r = 0; r < n; ++r) {
          const size_t i = static_cast<size_t>(r);
          kernel = std::max(kernel, std::fabs(engine[i] - own[i]));
          ea += std::fabs(own[i] - a[i]);
          ba += std::fabs(b[i] - a[i]);
          eb += std::fabs(own[i] - b[i]);
          mean_lp += a[i];
        }
        std::printf("log p of %s (mean %.2f under A), mean |d|: engine - A %.4f, B - A %.4f, engine - B %.4f\n", label, mean_lp / n, ea / n, ba / n, eb / n);
      }
      char text[160];
      std::snprintf(text, sizeof text, "log-prob kernel against fp64 over the engine's own logits: worst |d| %.2e (bound 2e-5)", kernel);
      report(kernel < 2e-5, text);
    }
    char line[160];
    std::snprintf(line, sizeof line, "every boundary within the sanity bound of the host's forward A: worst %.3e (bound %.3g)", worst, sanity);
    report(worst < sanity, line);

    // ---- cut ----
    {
      Out joined;
      for (int64_t from = 0, size = 1; from < n; from += size, ++size) {
        const int64_t count = std::min(size, n - from);
        const std::vector<int64_t> piece_pos = [&] {
          std::vector<int64_t> p;
          for (int axis = 0; axis < 3; ++axis) p.insert(p.end(), pos.begin() + axis * n + from, pos.begin() + axis * n + from + count);
          return p;
        }();
        const Out part = append(rollout, {{1, count, ids.data() + from, piece_pos.data()}});
        extend(joined.logits, part.logits);
        extend(joined.final, part.final);
      }
      const size_t d = differing(joined.logits, whole.logits) + differing(joined.final, whole.final);
      report(d == 0, "cut: one call == the rows in pieces of 1, 2, 3, ... (" + std::to_string(d) + " codes differ)");
    }

    // ---- batch, and the control ----
    {
      std::vector<int64_t> other(ids.rbegin(), ids.rend());
      const int64_t first = n / 3;
      auto slice_pos = [&](int64_t from, int64_t count) {
        std::vector<int64_t> p;
        for (int axis = 0; axis < 3; ++axis) p.insert(p.end(), pos.begin() + axis * n + from, pos.begin() + axis * n + from + count);
        return p;
      };
      const std::vector<int64_t> pa = slice_pos(0, first), pb = slice_pos(first, n - first), pall = slice_pos(0, n);
      // call 1: session 3 gets all of the other sequence, session 2 the first third of ours; call 2: session 2 the rest
      const Out one = append(rollout, {{3, n, other.data(), pall.data()}, {2, first, ids.data(), pa.data()}});
      const Out two = append(rollout, {{2, n - first, ids.data() + first, pb.data()}});
      Bits logits;
      logits.width = one.logits.width;
      logits.bytes.assign(one.logits.bytes.begin() + static_cast<size_t>(n * c.vocab) * one.logits.width, one.logits.bytes.end());
      extend(logits, two.logits);
      const size_t d = differing(logits, whole.logits);
      report(d == 0, "batch: alone == next to another session, in other pieces (" + std::to_string(d) + " codes differ)");

      // rows given as embeddings: the table's own rows of the same tokens, for every third row, must change nothing
      {
        std::string file;
        for (const char* name : {"/model.safetensors", "/model-00001-of-00002.safetensors"}) {
          if (std::FILE* f = std::fopen((dir + name).c_str(), "rb")) {
            std::fclose(f);
            file = dir + name;
            break;
          }
        }
        SafetensorsFile ckpt(file);
        const SafetensorsEntry* table = ckpt.find("model.language_model.embed_tokens.weight");
        if (table != nullptr && table->dtype == DType::BF16) {
          const uint16_t* rows_of = reinterpret_cast<const uint16_t*>(ckpt.data(*table));
          std::vector<uint16_t> given;
          std::vector<int32_t> at(static_cast<size_t>(n), -1);
          for (int64_t r = 0; r < n; r += 3) {
            at[static_cast<size_t>(r)] = static_cast<int32_t>(given.size() / static_cast<size_t>(c.hidden));
            given.insert(given.end(), rows_of + ids[static_cast<size_t>(r)] * c.hidden, rows_of + (ids[static_cast<size_t>(r)] + 1) * c.hidden);
          }
          rollout.reset(3);
          std::vector<int64_t> blank = ids;
          for (int64_t r = 0; r < n; r += 3) blank[static_cast<size_t>(r)] = 0;  // the id of a given row is not read
          std::vector<float> wide(given.size());
          for (size_t i = 0; i < given.size(); ++i) wide[i] = bf16_to_f32(given[i]);
          const void* rows_given = profile == qwen3_5::Profile::fp32_stream ? static_cast<const void*>(wide.data()) : static_cast<const void*>(given.data());
          const Out with = append(rollout, {{3, n, blank.data(), pall.data(), rows_given, at.data()}});
          const size_t de = differing(with.logits, whole.logits);
          report(de == 0, "embeddings given for every third row == looked up (" + std::to_string(de) + " codes differ)");
        } else {
          std::printf("note  the embedding table was not found in the first checkpoint file: the given-embedding check is skipped\n");
        }
      }
      rollout.reset(3);
      std::vector<int64_t> swapped = ids;
      std::swap(swapped[1], swapped[2]);
      const Out control = append(rollout, {{3, n, swapped.data(), pall.data()}});
      const size_t dc = differing(control.logits, whole.logits);
      report(swapped[1] == swapped[2] || dc > static_cast<size_t>(n * c.vocab / 2),
             "control, two tokens swapped: " + std::to_string(dc) + " of " + std::to_string(n * c.vocab) + " codes differ (must be most)");
    }
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 2;
  }
  std::printf(failures ? "%d FAILED\n" : "all ok\n", failures);
  return failures ? 1 : 0;
}
