// A recorded trajectory through the decoder (models/qwen3_5/rollout), read against the trainer's log-probabilities
// of the same trajectory and the log-probabilities the rollout that sampled it recorded.
//   replay_trajectory <checkpoint dir> <trajectory.safetensors> [profile=fp32_stream|bf16] [rows per call=256]
// The trajectory file (a host-side export): input_ids [n] int64; position_ids [4, n] int64; image_rows [m] int32
// and image_embeds [m, hidden] (the stream rows given instead of looked up, fp32; rounded to bf16 for Profile::bf16);
// trainer_log_probs [n] fp32, log p(token t+1 | <= t) at row t under the trainer; rollout_log_probs [n] fp32, the
// same as the sampler recorded it (NaN where it recorded nothing); generated [n] uint8, 1 where token t+1 was sampled.
// Printed: over the sampled tokens, mean / p99 / max |d| of engine - trainer, rollout - trainer and engine - rollout.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include "core/safetensors.h"
#include "models/qwen3_5/rollout.h"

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

void stats(const char* label, const std::vector<double>& d) {
  if (d.empty()) {
    std::printf("%-20s no tokens\n", label);
    return;
  }
  std::vector<double> a(d.size());
  double sum = 0.0, signed_sum = 0.0;
  for (size_t i = 0; i < d.size(); ++i) {
    a[i] = std::fabs(d[i]);
    sum += a[i];
    signed_sum += d[i];
  }
  std::sort(a.begin(), a.end());
  std::printf("%-20s tokens %zu  mean |d| %.5f  mean d %+.5f  p50 %.5f  p99 %.4f  max %.3f\n", label, d.size(), sum / d.size(), signed_sum / d.size(),
              a[a.size() / 2], a[std::min(a.size() - 1, a.size() * 99 / 100)], a.back());
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 3) {
    std::fprintf(stderr, "usage: %s <checkpoint dir> <trajectory.safetensors> [profile=fp32_stream|bf16] [rows per call=256]\n", argv[0]);
    return 2;
  }
  try {
    const std::string profile_name = argc > 3 ? argv[3] : "fp32_stream";
    const qwen3_5::Profile profile = profile_name == "bf16" ? qwen3_5::Profile::bf16 : qwen3_5::Profile::fp32_stream;
    const int64_t step = argc > 4 ? std::atoll(argv[4]) : 256;
    SafetensorsFile file(argv[2]);
    const std::vector<int64_t> ids = read<int64_t>(file, "input_ids", DType::I64), pos4 = read<int64_t>(file, "position_ids", DType::I64);
    const std::vector<int32_t> image_rows = read<int32_t>(file, "image_rows", DType::I32);
    const std::vector<float> image = read<float>(file, "image_embeds", DType::F32);
    const std::vector<float> trainer = read<float>(file, "trainer_log_probs", DType::F32), sampler = read<float>(file, "rollout_log_probs", DType::F32);
    const std::vector<uint8_t> generated = read<uint8_t>(file, "generated", DType::U8);
    const int64_t n = static_cast<int64_t>(ids.size());
    qwen3_5::Rollout rollout(argv[1], 1, (n + 255) / 256 * 256, 0, profile);
    const int64_t hidden = rollout.config().hidden;
    std::vector<int32_t> at(static_cast<size_t>(n), -1);
    for (size_t i = 0; i < image_rows.size(); ++i) at[static_cast<size_t>(image_rows[i])] = static_cast<int32_t>(i);
    std::vector<uint16_t> rounded;
    if (profile == qwen3_5::Profile::bf16) {
      rounded.resize(image.size());
      for (size_t i = 0; i < image.size(); ++i) rounded[i] = f32_to_bf16(image[i]);
    }
    const void* given = profile == qwen3_5::Profile::bf16 ? static_cast<const void*>(rounded.data()) : static_cast<const void*>(image.data());
    std::printf("trajectory: %lld tokens, %zu rows given (%zu images of 256), profile %s, %lld rows per call\n", static_cast<long long>(n), image_rows.size(),
                image_rows.size() / 256, profile_name.c_str(), static_cast<long long>(step));
    (void)hidden;
    std::vector<float> engine(static_cast<size_t>(n), std::nanf(""));
    for (int64_t from = 0; from < n; from += step) {
      const int64_t count = std::min(step, n - from);
      std::vector<int64_t> piece_pos;
      for (int axis = 1; axis < 4; ++axis) piece_pos.insert(piece_pos.end(), pos4.begin() + axis * n + from, pos4.begin() + axis * n + from + count);
      rollout.append({{0, count, ids.data() + from, piece_pos.data(), given, at.data() + from}});
      std::vector<int64_t> next(static_cast<size_t>(count));
      for (int64_t t = 0; t < count; ++t) next[static_cast<size_t>(t)] = ids[static_cast<size_t>(std::min(n - 1, from + t + 1))];
      const std::vector<float> lp = rollout.log_probs(next);
      std::copy(lp.begin(), lp.end(), engine.begin() + from);
    }
    std::vector<double> et, st, es;
    for (int64_t t = 0; t + 1 < n; ++t) {
      const size_t i = static_cast<size_t>(t);
      if (!generated[i] || !std::isfinite(trainer[i])) continue;
      et.push_back(static_cast<double>(engine[i]) - trainer[i]);
      if (std::isfinite(sampler[i])) {
        st.push_back(static_cast<double>(sampler[i]) - trainer[i]);
        es.push_back(static_cast<double>(engine[i]) - sampler[i]);
      }
    }
    uint64_t digest = 1469598103934665603ull;
    for (const float lp : engine) {
      uint32_t bits;
      std::memcpy(&bits, &lp, 4);
      digest = (digest ^ bits) * 1099511628211ull;
    }
    std::printf("the engine's log-probabilities: digest %016llx\n", static_cast<unsigned long long>(digest));
    stats("engine - trainer", et);
    stats("rollout - trainer", st);
    stats("engine - rollout", es);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 2;
  }
  return 0;
}
