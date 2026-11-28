// The update's optimizer (models/qwen3_5/optimizer.h) on a small checkpoint, the model whole and cut in two on the
// current device, with the states in host memory and in files.
//   test_lm_optimizer <checkpoint dir> <scratch dir>
// Checks:
//   masters    the masters are the checkpoint's values: every bf16 parameter's master == its device values widened;
//              an fp32 one (A_log, dt_bias) == the checkpoint's fp32 values
//   steps      two steps of synthetic gradients (two a step from every share that holds the parameter): the masters
//              against torch's AdamW written out on the host in fp64 (the foreach kernel rounds every operation to
//              fp32: within 2 ulp of the master), the moments likewise (relative 1e-6), the clip coefficient; the
//              step's predicted change (the gradients times the change of the weights on the device) and its count
//              of changed weights against the same counted from the devices' values
//   weights    every share's device values of a trained parameter == the masters rounded (the norms' widened copies
//              with them), as bits
//   hand-over  the masters saved as a checkpoint, a rollout made from it: every parameter of every share (trained,
//              derived and the draft head's) the same bits as the updated rollout's, and the logits of the same rows
//              the same bits
//   files      the same run with the states in files (Config::state_dir): every step's result, every state and the
//              saved checkpoint the same bits as with the states in host memory
//   budget     the same with the gradients' budget of host memory (Config::grad_host_bytes): every gradient in the
//              file, and about half of them: the same bits again
//   device     the gradients given from device memory, the last share's device holding some of them
//              (set_grad_device_bytes), the states in host memory and in files: the same bits again
//   rows       the token embeddings' gradient of two trajectories a step, some rows each, given as its rows
//              (accumulate_rows) against given whole: over two steps, in host memory, in the gradients' file and
//              with the states in files, the accumulated gradient, the steps' results and every state the same bits
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <map>
#include <random>
#include <string>
#include <vector>

#include "core/cuda_buffer.h"
#include "core/safetensors.h"
#include "models/qwen3_5/optimizer.h"

using namespace flashrt_train;

namespace {

int failures = 0;
void expect(bool ok, const std::string& what) {
  std::printf("%s  %s\n", ok ? "ok  " : "FAIL", what.c_str());
  if (!ok) ++failures;
}

std::vector<uint8_t> device_bytes(const DeviceBuffer& b) {
  cuda_synchronize();
  std::vector<uint8_t> h(b.nbytes());
  copy_device_to_host(h.data(), b.data(), h.size());
  return h;
}

double ulp_of(double x) {
  const float f = static_cast<float>(std::fabs(x));
  return static_cast<double>(std::nextafter(f, INFINITY)) - f;
}

std::vector<float> logits_of(qwen3_5::Rollout& r, const std::vector<int64_t>& ids, const std::vector<int64_t>& pos) {
  r.reset(0);
  r.append({{0, static_cast<int64_t>(ids.size()), ids.data(), pos.data()}});
  const std::vector<uint8_t> b = r.logits_bytes();
  std::vector<float> out(b.size() / 4);
  std::memcpy(out.data(), b.data(), b.size());
  return out;
}

// A trained parameter's values on a share's device, as fp32.
std::vector<float> weights_of(qwen3_5::Rollout& rollout, int64_t share, const std::string& name) {
  const qwen3_5::Param& p = rollout.parts_for_tests()[static_cast<size_t>(share)]->params.at(name);
  const std::vector<uint8_t> dev = device_bytes(p.data);
  std::vector<float> out(dev.size() / (p.dtype == DType::BF16 ? 2 : 4));
  for (size_t i = 0; i < out.size(); ++i) {
    if (p.dtype == DType::BF16) {
      uint16_t h;
      std::memcpy(&h, dev.data() + i * 2, 2);
      out[i] = bf16_to_f32(h);
    } else {
      std::memcpy(&out[i], dev.data() + i * 4, 4);
    }
  }
  return out;
}

// What a run leaves: every step's result, every state's arrays, the saved checkpoint's bytes.
struct Outcome {
  std::vector<qwen3_5::Optimizer::Result> results;
  std::vector<float> states;
  std::vector<uint8_t> saved;
  std::vector<std::pair<int64_t, int64_t>> placement;  // every step's gradients: bytes in host memory, in the file
  std::vector<int64_t> on_device;                       // and in device memory
  size_t trained = 0;
};

// grad_device > 0: the gradients given from device memory (accumulate), the last share with that budget of its
// device memory for them (set_grad_device_bytes)
Outcome run(const std::string& dir, const std::string& scratch, int shares, const std::string& state_dir, int64_t grad_host_bytes = 0, int64_t grad_device = 0) {
  const int device = current_device();
  const std::vector<int> devices = shares == 2 ? std::vector<int>{device, device} : std::vector<int>{};
  qwen3_5::Rollout rollout(dir, 1, 512, 0, qwen3_5::Profile::fp32_stream, devices);
  qwen3_5::Optimizer::Config config;
  config.state_dir = state_dir;
  config.grad_host_bytes = grad_host_bytes;
  qwen3_5::Optimizer opt(rollout, config);
  if (grad_device > 0) opt.set_grad_device_bytes(shares - 1, grad_device);
  const auto params = opt.parameters();
  Outcome outcome;
  outcome.trained = params.size();
  char text[320];
  std::printf("-- shares %d, states %s: %zu trained states\n", shares, state_dir.empty() ? "in host memory" : (opt.direct_io() ? "in files (direct I/O)" : "in files"), params.size());

  // masters
  {
    size_t bf16_differ = 0, f32_differ = 0, compared = 0;
    SafetensorsFile ckpt(dir + "/model.safetensors");
    for (const auto& [share, name] : params) {
      const auto v = opt.view(share, name);
      auto& part = *rollout.parts_for_tests()[static_cast<size_t>(share)];
      const qwen3_5::Param& p = part.params.at(name);
      const std::vector<uint8_t> dev = device_bytes(p.data);
      if (p.dtype == DType::BF16) {
        const uint16_t* d = reinterpret_cast<const uint16_t*>(dev.data());
        for (size_t i = 0; i < v.master.size(); ++i) bf16_differ += bf16_to_f32(d[i]) != v.master[i];
      } else {
        // the checkpoint's fp32 values (a cut parameter's rows of them)
        for (const qwen3_5::Piece& piece : p.pieces) {
          const SafetensorsEntry* e = ckpt.find(piece.source);
          const float* src = reinterpret_cast<const float*>(ckpt.data(*e));
          for (int64_t r = 0; r < piece.rows; ++r) f32_differ += std::memcmp(&src[piece.source_row + r], &v.master[static_cast<size_t>(piece.row + r)], 4) != 0;
        }
      }
      compared += v.master.size();
    }
    std::snprintf(text, sizeof text, "masters: bf16 parameters' == their values widened (%zu differ), fp32 ones == the checkpoint's (%zu differ), %zu values", bf16_differ,
                  f32_differ, compared);
    expect(bf16_differ == 0 && f32_differ == 0, text);
  }

  // two steps
  std::mt19937 rng(7 + shares);
  std::normal_distribution<float> normal(0.0f, 1.0f);
  const double lr = 1e-3;
  std::map<std::string, std::vector<double>> ref_master, ref_m, ref_v;  // by "share/name" of the state's first holder
  for (const auto& [share, name] : params) {
    const auto v = opt.view(share, name);
    const std::string key = std::to_string(share) + "/" + name;
    ref_master[key].assign(v.master.begin(), v.master.end());
    ref_m[key].assign(v.master.size(), 0.0);
    ref_v[key].assign(v.master.size(), 0.0);
  }
  for (int step = 1; step <= 2; ++step) {
    std::vector<DeviceBuffer> given;                   // (the device gradients kept until the step)
    std::map<std::string, std::vector<float>> total;  // the gradient each state gets, as the optimizer adds them (fp32)
    for (const auto& [share, name] : params) {
      const std::string key = std::to_string(share) + "/" + name;
      const size_t n = ref_master[key].size();
      // every share that holds the parameter gives a gradient
      std::vector<int64_t> holders;
      for (int64_t s = 0; s < shares; ++s)
        if (const auto w = opt.view(s, name); w.found && w.state == opt.view(share, name).state) holders.push_back(s);
      std::vector<float>& sum = total[key];
      for (const int64_t s : holders)
        for (int trajectory = 0; trajectory < 2; ++trajectory) {  // (two a share: the first copied, the second added)
        std::vector<float> g(n);
        for (auto& x : g) x = 0.02f * normal(rng);
        if (grad_device > 0) {
          given.emplace_back(n * 4);
          copy_host_to_device(given.back().data(), g.data(), n * 4);
          opt.accumulate(s, name, static_cast<const float*>(given.back().data()), static_cast<int64_t>(n));
        } else {
          opt.accumulate_host(s, name, g.data(), static_cast<int64_t>(n));
        }
        if (sum.empty()) {
          sum = g;
        } else {
          for (size_t i = 0; i < n; ++i) sum[i] += g[i];
        }
        }
    }
    double squares = 0.0;
    for (const auto& [key, g] : total)
      for (const float x : g) squares += static_cast<double>(x) * x;
    std::map<std::string, std::vector<float>> before;  // the weights the rollout computes with, on the first holder
    for (const auto& [share, name] : params) before[std::to_string(share) + "/" + name] = weights_of(rollout, share, name);
    const qwen3_5::Optimizer::Result r = opt.step(lr);
    outcome.results.push_back(r);
    outcome.placement.push_back(opt.grad_placement());
    outcome.on_device.push_back(opt.grad_device_used());
    {
      double predicted = 0.0;
      int64_t changed = 0;
      for (const auto& [share, name] : params) {
        const std::string key = std::to_string(share) + "/" + name;
        const std::vector<float> after = weights_of(rollout, share, name);
        const std::vector<float>& was = before[key];
        const std::vector<float>& g = total[key];
        for (size_t i = 0; i < after.size(); ++i)
          if (after[i] != was[i]) {
            ++changed;
            predicted += static_cast<double>(g[i]) * (static_cast<double>(after[i]) - static_cast<double>(was[i]));
          }
      }
      std::snprintf(text, sizeof text, "step %d: predicted change %.9g (from the devices' weights %.9g), %lld weights changed (%lld)", step, r.predicted, predicted,
                    static_cast<long long>(r.changed), static_cast<long long>(changed));
      expect(r.changed == changed && changed > 0 && std::fabs(r.predicted - predicted) <= 1e-9 * std::fabs(predicted), text);
    }
    const float coef = std::min(static_cast<float>(config.max_grad_norm) / (static_cast<float>(std::sqrt(squares)) + 1e-6f), 1.0f);
    // torch's AdamW in fp64 from the reference state, the gradient clipped in fp32 first
    const double bc1 = 1.0 - std::pow(config.beta1, step), bc2 = 1.0 - std::pow(config.beta2, step);
    double worst_ulp = 0.0, worst_m = 0.0, worst_v = 0.0;
    for (const auto& [share, name] : params) {
      const std::string key = std::to_string(share) + "/" + name;
      const auto v = opt.view(share, name);
      std::vector<double>& p = ref_master[key];
      std::vector<double>& m = ref_m[key];
      std::vector<double>& s2 = ref_v[key];
      const std::vector<float>& g = total[key];
      for (size_t i = 0; i < p.size(); ++i) {
        const double gi = static_cast<double>(g[i] * coef);
        // the scales an fp32 result is read on: the parameter or its step (lr a step at most, about), the sum's terms
        const double m_scale = config.beta1 * std::fabs(m[i]) + (1.0 - config.beta1) * std::fabs(gi);
        const double v_scale = config.beta2 * s2[i] + (1.0 - config.beta2) * gi * gi;
        p[i] *= 1.0 - lr * config.weight_decay;
        m[i] = config.beta1 * m[i] + (1.0 - config.beta1) * gi;
        s2[i] = config.beta2 * s2[i] + (1.0 - config.beta2) * gi * gi;
        p[i] -= (lr / bc1) * m[i] / (std::sqrt(s2[i]) / std::sqrt(bc2) + config.eps);
        worst_ulp = std::max(worst_ulp, std::fabs(v.master[i] - p[i]) / ulp_of(std::max(std::fabs(p[i]), lr)));
        worst_m = std::max(worst_m, std::fabs(v.exp_avg[i] - m[i]) / std::max(m_scale, 1e-30));
        worst_v = std::max(worst_v, std::fabs(v.exp_avg_sq[i] - s2[i]) / std::max(v_scale, 1e-30));
        // the next step goes on from the optimizer's own state (fp32), as torch does
        p[i] = v.master[i];
        m[i] = v.exp_avg[i];
        s2[i] = v.exp_avg_sq[i];
      }
    }
    std::snprintf(text, sizeof text,
                  "step %d: norm %.6f (the gradients' %.6f), coefficient %.6g (%.6g), %lld states; masters within %.2f ulp of torch's AdamW in fp64, moments within %.1e and %.1e", step,
                  r.norm, std::sqrt(squares), r.coefficient, coef, static_cast<long long>(r.parameters), worst_ulp, worst_m, worst_v);
    expect(!r.skipped && r.coefficient == coef && std::fabs(r.norm - std::sqrt(squares)) <= 1e-9 * r.norm && worst_ulp <= 4.0 && worst_m < 1e-6 && worst_v < 1e-6 &&
               r.parameters == static_cast<int64_t>(params.size()),
           text);
  }

  // weights
  {
    size_t differ = 0, wide_differ = 0, compared = 0;
    for (const auto& [share0, name] : params) {
      const auto v = opt.view(share0, name);
      for (int64_t s = 0; s < shares; ++s) {
        if (const auto w = opt.view(s, name); !w.found || w.state != v.state) continue;
        auto& part = *rollout.parts_for_tests()[static_cast<size_t>(s)];
        const qwen3_5::Param& p = part.params.at(name);
        const std::vector<uint8_t> dev = device_bytes(p.data);
        for (size_t i = 0; i < v.master.size(); ++i) {
          const uint16_t want = f32_to_bf16(v.master[i]);
          if (p.dtype == DType::BF16) {
            uint16_t got;
            std::memcpy(&got, dev.data() + i * 2, 2);
            differ += got != want;
          } else {
            const float w = bf16_to_f32(want);
            differ += std::memcmp(dev.data() + i * 4, &w, 4) != 0;
          }
        }
        const auto wide = part.params.find(name + ".f32");
        if (wide != part.params.end()) {
          const std::vector<uint8_t> w = device_bytes(wide->second.data);
          for (size_t i = 0; i < v.master.size(); ++i) {
            const float want = bf16_to_f32(f32_to_bf16(v.master[i]));
            wide_differ += std::memcmp(w.data() + i * 4, &want, 4) != 0;
          }
        }
        compared += v.master.size();
      }
    }
    std::snprintf(text, sizeof text, "weights: every share's values == the masters rounded (%zu differ), the norms' widened copies (%zu differ), %zu values", differ,
                  wide_differ, compared);
    expect(differ == 0 && wide_differ == 0, text);
  }

  for (const auto& [share, name] : params) {
    const auto v = opt.view(share, name);
    for (const auto* a : {&v.master, &v.exp_avg, &v.exp_avg_sq}) outcome.states.insert(outcome.states.end(), a->begin(), a->end());
  }

  // hand-over
  const std::string out = scratch + "/saved_" + std::to_string(shares) + (state_dir.empty() ? "" : "_files") + (grad_host_bytes > 0 ? "_budget" : "");
  std::filesystem::remove_all(out);
  opt.save(out);
  qwen3_5::Rollout fresh(out, 1, 512, 0, qwen3_5::Profile::fp32_stream, devices);
  size_t params_differ = 0, params_compared = 0, bytes_differ = 0;
  for (int64_t s = 0; s < shares; ++s) {
    auto& a = *rollout.parts_for_tests()[static_cast<size_t>(s)];
    auto& b = *fresh.parts_for_tests()[static_cast<size_t>(s)];
    if (a.params.size() != b.params.size()) ++params_differ;
    for (const auto& [name, p] : a.params) {
      const auto q = b.params.find(name);
      ++params_compared;
      if (q == b.params.end() || q->second.data.nbytes() != p.data.nbytes()) {
        ++params_differ;
        continue;
      }
      const std::vector<uint8_t> x = device_bytes(p.data), y = device_bytes(q->second.data);
      size_t d = 0;
      for (size_t i = 0; i < x.size(); ++i) d += x[i] != y[i];
      bytes_differ += d;
      params_differ += d != 0;
    }
  }
  std::vector<int64_t> ids, pos;
  const int64_t vocab = rollout.config().vocab;
  for (int64_t i = 0; i < 40; ++i) ids.push_back((i * 37 + 11) % vocab);
  for (int axis = 0; axis < 3; ++axis)
    for (int64_t i = 0; i < 40; ++i) pos.push_back(i);
  const std::vector<float> la = logits_of(rollout, ids, pos), lb = logits_of(fresh, ids, pos);
  size_t logits_differ = 0;
  for (size_t i = 0; i < la.size(); ++i) logits_differ += std::memcmp(&la[i], &lb[i], 4) != 0;
  std::snprintf(text, sizeof text, "hand-over: a rollout of the saved masters == the updated one: %zu of %zu parameters differ (%zu bytes), logits %zu of %zu differ",
                params_differ, params_compared, bytes_differ, logits_differ, la.size());
  expect(params_differ == 0 && logits_differ == 0, text);
  {
    FILE* f = std::fopen((out + "/model.safetensors").c_str(), "rb");
    if (f != nullptr) {
      std::fseek(f, 0, SEEK_END);
      outcome.saved.resize(static_cast<size_t>(std::ftell(f)));
      std::fseek(f, 0, SEEK_SET);
      if (std::fread(outcome.saved.data(), 1, outcome.saved.size(), f) != outcome.saved.size()) outcome.saved.clear();
      std::fclose(f);
    }
  }
  return outcome;
}

bool same_result(const qwen3_5::Optimizer::Result& a, const qwen3_5::Optimizer::Result& b) {
  return std::memcmp(&a.norm, &b.norm, 8) == 0 && std::memcmp(&a.coefficient, &b.coefficient, 4) == 0 && a.skipped == b.skipped && a.parameters == b.parameters &&
         std::memcmp(&a.predicted, &b.predicted, 8) == 0 && a.changed == b.changed;
}

// Two steps in which the token embeddings' gradient comes from two trajectories of some rows each (the others
// zero, none -0, as the embeddings' backward leaves them), given whole (accumulate) or as its rows
// (accumulate_rows); the other parameters' the same in both. What it leaves: the embeddings' accumulated gradient
// before each step, every step's result and every state's arrays.
struct RowsOutcome {
  std::vector<float> grads, states;
  std::vector<qwen3_5::Optimizer::Result> results;
};

RowsOutcome rows_run(const std::string& dir, const std::string& state_dir, int64_t grad_host_bytes, bool by_rows) {
  qwen3_5::Rollout rollout(dir, 1, 512, 0, qwen3_5::Profile::fp32_stream, {});
  qwen3_5::Optimizer::Config config;
  config.state_dir = state_dir;
  config.grad_host_bytes = grad_host_bytes;
  qwen3_5::Optimizer opt(rollout, config);
  const std::string embed = "embed_tokens.weight";
  const int64_t width = rollout.config().hidden, count = static_cast<int64_t>(opt.view(0, embed).master.size()), table = count / width;
  std::mt19937 rng(11);
  std::normal_distribution<float> normal(0.0f, 1.0f);
  RowsOutcome out;
  for (int step = 1; step <= 2; ++step) {
    for (const auto& [share, name] : opt.parameters()) {
      if (name == embed) continue;
      std::vector<float> g(opt.view(share, name).master.size());
      for (auto& x : g) x = 0.02f * normal(rng);
      opt.accumulate_host(share, name, g.data(), static_cast<int64_t>(g.size()));
    }
    for (int trajectory = 0; trajectory < 2; ++trajectory) {
      std::vector<int64_t> rows;
      for (int64_t r = 0; r < table; ++r)
        if (rng() % 3 == 0 || (step == 2 && r == table - 1)) rows.push_back(r);
      std::vector<float> dense(static_cast<size_t>(count), 0.0f), gathered;
      for (const int64_t r : rows)
        for (int64_t j = 0; j < width; ++j) {
          float x = 0.02f * normal(rng);
          if (x == 0.0f) x = 0.0f;  // (no -0)
          dense[static_cast<size_t>(r * width + j)] = x;
          gathered.push_back(x);
        }
      const std::vector<float>& given = by_rows ? gathered : dense;
      DeviceBuffer d(given.size() * 4);
      copy_host_to_device(d.data(), given.data(), given.size() * 4);
      if (by_rows) {
        opt.accumulate_rows(0, embed, static_cast<const float*>(d.data()), width, rows);
      } else {
        opt.accumulate(0, embed, static_cast<const float*>(d.data()), count);
        opt.flush();
      }
    }
    const auto v = opt.view(0, embed);
    out.grads.insert(out.grads.end(), v.grad.begin(), v.grad.end());
    out.results.push_back(opt.step(1e-3));
  }
  for (const auto& [share, name] : opt.parameters()) {
    const auto v = opt.view(share, name);
    for (const auto* a : {&v.master, &v.exp_avg, &v.exp_avg_sq}) out.states.insert(out.states.end(), a->begin(), a->end());
  }
  return out;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 3) {
    std::fprintf(stderr, "usage: %s <checkpoint dir> <scratch dir>\n", argv[0]);
    return 2;
  }
  try {
    for (const int shares : {1, 2}) {
      const Outcome memory = run(argv[1], argv[2], shares, "");
      const std::string states = std::string(argv[2]) + "/states_" + std::to_string(shares);
      std::filesystem::remove_all(states);
      const Outcome files = run(argv[1], argv[2], shares, states);
      bool results = memory.results.size() == files.results.size();
      for (size_t i = 0; results && i < memory.results.size(); ++i) results = same_result(memory.results[i], files.results[i]);
      const bool arrays = memory.states.size() == files.states.size() && std::memcmp(memory.states.data(), files.states.data(), memory.states.size() * 4) == 0;
      const bool saved = !memory.saved.empty() && memory.saved == files.saved;
      char text[400];
      std::snprintf(text, sizeof text, "files (shares %d): the steps' results %s, %zu state values %s, the saved checkpoint (%zu bytes) %s", shares, results ? "the same" : "DIFFER",
                    memory.states.size(), arrays ? "the same bits" : "DIFFER", memory.saved.size(), saved ? "the same bytes" : "DIFFERS");
      expect(results && arrays && saved, text);
      std::filesystem::remove_all(states);
      // the gradients' budget: none fits (every one in the file), about half of the states' (2 MiB pages each)
      for (const int64_t budget : {int64_t{1}, static_cast<int64_t>(memory.trained / 2) * (int64_t{2} << 20)}) {
        const Outcome b = run(argv[1], argv[2], shares, states, budget);
        bool same = memory.results.size() == b.results.size();
        for (size_t i = 0; same && i < memory.results.size(); ++i) same = same_result(memory.results[i], b.results[i]);
        const bool b_arrays = memory.states.size() == b.states.size() && std::memcmp(memory.states.data(), b.states.data(), memory.states.size() * 4) == 0;
        const bool b_saved = !memory.saved.empty() && memory.saved == b.saved;
        const auto [in_host, in_file] = b.placement.empty() ? std::pair<int64_t, int64_t>{0, 0} : b.placement.back();
        const bool placed = budget == 1 ? in_host == 0 && in_file > 0 : in_host > 0 && in_host <= budget && in_file > 0;
        std::snprintf(text, sizeof text, "budget %lld B (shares %d): gradients %lld B in host memory, %lld B in the file; the steps' results %s, %zu state values %s, the saved checkpoint %s",
                      static_cast<long long>(budget), shares, static_cast<long long>(in_host), static_cast<long long>(in_file), same ? "the same" : "DIFFER", memory.states.size(),
                      b_arrays ? "the same bits" : "DIFFER", b_saved ? "the same bytes" : "DIFFERS");
        expect(placed && same && b_arrays && b_saved, text);
        std::filesystem::remove_all(states);
      }
      // the last share's device memory for about a third of the states' bytes: with the states in host memory, and in
      // files with every other gradient in the file
      for (const bool in_files : {false, true}) {
        const int64_t device_budget = static_cast<int64_t>(memory.trained / 3) * (int64_t{1} << 20);
        const Outcome d = run(argv[1], argv[2], shares, in_files ? states : "", in_files ? 1 : 0, device_budget);
        bool same = memory.results.size() == d.results.size();
        for (size_t i = 0; same && i < memory.results.size(); ++i) same = same_result(memory.results[i], d.results[i]);
        const bool d_arrays = memory.states.size() == d.states.size() && std::memcmp(memory.states.data(), d.states.data(), memory.states.size() * 4) == 0;
        const bool d_saved = !memory.saved.empty() && memory.saved == d.saved;
        const int64_t used = d.on_device.empty() ? 0 : d.on_device.back();
        const auto [in_host, in_file] = d.placement.empty() ? std::pair<int64_t, int64_t>{0, 0} : d.placement.back();
        const bool placed = used > 0 && used <= device_budget && (in_files ? in_host == 0 && in_file > 0 : in_host > 0);
        std::snprintf(text, sizeof text, "device (shares %d, %s): gradients %lld B in device memory (budget %lld), %lld B in host memory, %lld B in the file; the steps' results %s, %zu state values %s, the saved checkpoint %s",
                      shares, in_files ? "states in files" : "states in host memory", static_cast<long long>(used), static_cast<long long>(device_budget),
                      static_cast<long long>(in_host), static_cast<long long>(in_file), same ? "the same" : "DIFFER", memory.states.size(), d_arrays ? "the same bits" : "DIFFER",
                      d_saved ? "the same bytes" : "DIFFERS");
        expect(placed && same && d_arrays && d_saved, text);
        std::filesystem::remove_all(states);
      }
    }
    // the embeddings' gradient as its rows: in host memory, in the file (every gradient there), the states in files
    const std::string rows_states = std::string(argv[2]) + "/states_rows";
    for (const auto& [where, budget] : std::vector<std::pair<std::string, int64_t>>{{"", 0}, {rows_states, 1}, {rows_states, 0}}) {
      std::filesystem::remove_all(rows_states);
      const RowsOutcome whole = rows_run(argv[1], where, budget, false);
      std::filesystem::remove_all(rows_states);
      const RowsOutcome rows = rows_run(argv[1], where, budget, true);
      std::filesystem::remove_all(rows_states);
      bool results = whole.results.size() == rows.results.size();
      for (size_t i = 0; results && i < whole.results.size(); ++i) results = same_result(whole.results[i], rows.results[i]);
      const bool grads = whole.grads.size() == rows.grads.size() && std::memcmp(whole.grads.data(), rows.grads.data(), whole.grads.size() * 4) == 0;
      const bool arrays = whole.states.size() == rows.states.size() && std::memcmp(whole.states.data(), rows.states.data(), whole.states.size() * 4) == 0;
      char text[400];
      std::snprintf(text, sizeof text, "rows (%s): the embeddings' gradients of two steps (%zu values) %s, the steps' results %s, %zu state values %s",
                    where.empty() ? "in host memory" : budget == 1 ? "in the file" : "states in files", whole.grads.size(), grads ? "the same bits" : "DIFFER",
                    results ? "the same" : "DIFFER", whole.states.size(), arrays ? "the same bits" : "DIFFER");
      expect(results && grads && arrays, text);
    }
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 2;
  }
  std::printf(failures ? "%d FAILED\n" : "all ok\n", failures);
  return failures ? 1 : 0;
}
