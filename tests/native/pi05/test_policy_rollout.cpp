// The rollout gates of the policy schedule (Step::policy_prefix / policy_velocity) under width-invariant GEMMs:
//   schedule   the velocity of the policy schedule (prefix once, keys and values kept) is the action head's output of
//              the training forward at the same x and t, bit for bit
//   width      a sample's velocity is the same bits alone and in batches of other sizes and orders
//   replay     a ten-step rollout's transitions, recomputed in shuffled minibatches of another size (the prefix
//              recomputed per minibatch) through the policy schedule and through the training forward, give the
//              rollout's velocities bit for bit: the trainer's probability of a transition is the rollout's
// and the time of a rollout (prefix, per-step velocity) by width, next to ten training forwards.
// Usage: test_policy_rollout model.safetensors [--heuristic] [--widths 1 8 32] [--steps 10]
// Exit code 0 when every gate holds (--heuristic: the same readings with cuBLASLt's per-shape algorithms, reported only).
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#include "core/arena.h"
#include "core/blas.h"
#include "core/cuda_buffer.h"
#include "core/profile.h"
#include "core/weights.h"
#include "host_form.h"
#include "kernels/kernels.h"
#include "models/pi05/step.h"
#include "synthetic_samples.h"

using namespace flashrt_train;
using namespace flashrt_train::pi05;

namespace {

double ms_since(std::chrono::steady_clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

size_t differing(const float* a, const float* b, size_t n) {
  size_t d = 0;
  for (size_t i = 0; i < n; ++i) d += std::memcmp(a + i, b + i, sizeof(float)) != 0;
  return d;
}

}  // namespace

int main(int argc, char** argv) {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  if (argc < 2) {
    std::fprintf(stderr, "usage: %s model.safetensors [--heuristic] [--widths 1 8 32] [--steps 10]\n", argv[0]);
    return 2;
  }
  bool heuristic = false, time_only = false;
  int64_t reference_rows = 0, reference_batch = 0;
  int64_t reference_width = -1;  // -1: the library's (FRT_TRAIN_GEMM_REFERENCE_WIDTH, else the fixed reference)
  int steps = 10;
  std::vector<int64_t> widths = {1, 8, 32};
  for (int i = 2; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--heuristic") heuristic = true;
    if (arg == "--steps" && i + 1 < argc) steps = std::atoi(argv[++i]);
    if (arg == "--reference-rows" && i + 1 < argc) reference_rows = std::atoll(argv[++i]);
    if (arg == "--reference-batch" && i + 1 < argc) reference_batch = std::atoll(argv[++i]);
    if (arg == "--reference-width" && i + 1 < argc) reference_width = std::atoll(argv[++i]);
    if (arg == "--time-only") time_only = true;
    if (arg == "--widths") {
      widths.clear();
      while (i + 1 < argc && argv[i + 1][0] != '-') widths.push_back(std::atoll(argv[++i]));
    }
  }
  HostForm form = HostForm::from_env();
  form.objective = "policy";
  const Config config = form.config;
  const auto objective_ptr = form.make_objective();
  const Objective& objective = *objective_ptr;
  auto weights = form.load_weights(argv[1], objective);
  const int64_t S = config.suffix_len, A = weights.get("model.action_out_proj.weight").shape[0], T = config.text_tokens, SA = S * A;
  const int64_t count = 8;
  std::vector<Sample> samples;
  for (int64_t id = 0; id < count; ++id) samples.push_back(make_sample(id, T, S, A));

  Blas blas;
  if (reference_rows > 0 || reference_batch > 0) {  // a fixed reference of the caller's for every pinned call
    blas.set_invariant(!heuristic, reference_rows > 0 ? reference_rows : Blas::kReferenceRows, reference_batch > 0 ? reference_batch : Blas::kReferenceBatch);
  } else {
    blas.set_invariant(!heuristic);
  }
  if (reference_width >= 0) blas.set_reference_width(reference_width);
  Arena arena(cuda_free_bytes() - (static_cast<size_t>(8) << 30));  // room for the test's own gradient buffers and records
  Step step(weights, blas, arena, config, objective);
  std::printf("%s; GEMM algorithms: %s", form.describe().c_str(), heuristic ? "heuristic (per shape)" : "invariant");
  if (!heuristic && blas.reference_width() > 0) {
    std::printf(" (reference width %lld samples)", static_cast<long long>(blas.reference_width()));
  } else if (!heuristic) {
    std::printf(" (reference %lld rows, batch %lld)", static_cast<long long>(reference_rows), static_cast<long long>(reference_batch));
  }
  std::printf("\n");
  int failures = 0;
  auto gate = [&](const char* name, size_t differ, size_t total) {
    const bool ok = differ == 0;
    failures += !ok && !heuristic;
    std::printf("[%s] %-58s %zu of %zu elements differ\n", ok ? "PASS" : (heuristic ? "DIFF" : "FAIL"), name, differ, total);
  };

  // v of the samples `ids` at their (x, t) through the policy schedule: x rows are [ids.size(), S * A] fp32 on the host
  auto policy_v = [&](const std::vector<int64_t>& ids, const std::vector<float>& x, const std::vector<float>& times) {
    Batch obs = make_observation(samples, ids, T);
    const int64_t B = static_cast<int64_t>(ids.size());
    DeviceBuffer x_dev(x.size() * sizeof(float)), v_dev(x.size() * sizeof(float));
    copy_host_to_device(x_dev.data(), x.data(), x_dev.nbytes());
    const size_t mark = arena.mark();
    PolicyState ps;
    step.policy_prefix(obs.in, ps);
    step.policy_velocity(ps, {x_dev.data(), {B, S, A}, DType::F32}, times, {v_dev.data(), {B, S, A}, DType::F32});
    std::vector<float> v(x.size());
    copy_device_to_host(v.data(), v_dev.data(), v_dev.nbytes());
    arena.release(mark);
    return v;
  };
  // the same through the training forward (the policy objective feeds x as the action expert's input)
  auto train_v = [&](const std::vector<int64_t>& ids, const std::vector<float>& x, const std::vector<float>& times) {
    Batch obs = make_observation(samples, ids, T);
    const int64_t B = static_cast<int64_t>(ids.size());
    obs.in.actions = {obs.upload(x.data(), x.size() * sizeof(float)), {B, S, A}, DType::F32};
    obs.in.noise = obs.in.actions;
    obs.in.time = times;
    std::vector<float> v(x.size());
    const auto capture = [&](const std::string& name, const DTensor& t) {
      if (name == "action_out.0") copy_device_to_host(v.data(), t.data, v.size() * sizeof(float));
    };
    const size_t mark = arena.mark();
    StepState state;
    step.forward(obs.in, state, capture);
    arena.release(mark);
    return v;
  };
  auto sample_x = [&](int64_t id) { return samples[id].noise; };  // fp32 [S * A]
  auto gather = [&](const std::vector<int64_t>& ids, std::vector<float>* x, std::vector<float>* times) {
    x->clear();
    times->clear();
    for (int64_t id : ids) {
      const auto row = sample_x(id);
      x->insert(x->end(), row.begin(), row.end());
      times->push_back(samples[id].time);
    }
  };

  // ---- schedule: policy schedule == training forward ----
  if (!time_only) {
    const std::vector<int64_t> ids = {0, 1, 2, 3};
    std::vector<float> x, times;
    gather(ids, &x, &times);
    const auto a = policy_v(ids, x, times), b = train_v(ids, x, times);
    gate("schedule: policy schedule vs training forward, batch 4", differing(a.data(), b.data(), a.size()), a.size());
  }
  // ---- width: a sample alone vs in batches ----
  std::vector<std::vector<float>> alone(count);
  for (int64_t id = 0; !time_only && id < count; ++id) {
    std::vector<float> x, times;
    gather({id}, &x, &times);
    alone[id] = policy_v({id}, x, times);
  }
  for (const auto& ids : time_only ? std::vector<std::vector<int64_t>>{} : std::vector<std::vector<int64_t>>{{0, 1}, {3, 1, 0, 2}, {5, 0, 7, 2, 1}, {7, 3, 5, 1, 6, 2, 4, 0}}) {
    std::vector<float> x, times;
    gather(ids, &x, &times);
    const auto v = policy_v(ids, x, times);
    size_t d = 0;
    for (size_t row = 0; row < ids.size(); ++row) d += differing(v.data() + row * SA, alone[ids[row]].data(), SA);
    std::string label = "width: batch {";
    for (int64_t id : ids) label += std::to_string(id) + (id == ids.back() ? "}" : ",");
    gate((label + " vs each sample alone").c_str(), d, v.size());
  }
  // ---- replay: a rollout at width 4, its transitions recomputed in shuffled minibatches of 3 ----
  if (!time_only) {
    const std::vector<int64_t> ids = {0, 1, 2, 3};
    const int64_t W = static_cast<int64_t>(ids.size());
    Batch obs = make_observation(samples, ids, T);
    std::vector<float> x, unused;
    gather(ids, &x, &unused);
    std::vector<std::vector<float>> xs, vs;  // [step] -> [W * S * A]
    std::vector<float> ts;
    const float dt = -1.0f / static_cast<float>(steps);
    DeviceBuffer x_dev(x.size() * sizeof(float)), v_dev(x.size() * sizeof(float));
    const size_t mark = arena.mark();
    PolicyState ps;
    step.policy_prefix(obs.in, ps);
    float time = 1.0f;
    for (int s = 0; s < steps; ++s) {
      copy_host_to_device(x_dev.data(), x.data(), x_dev.nbytes());
      step.policy_velocity(ps, {x_dev.data(), {W, S, A}, DType::F32}, std::vector<float>(W, time), {v_dev.data(), {W, S, A}, DType::F32});
      std::vector<float> v(x.size());
      copy_device_to_host(v.data(), v_dev.data(), v_dev.nbytes());
      xs.push_back(x);
      vs.push_back(v);
      ts.push_back(time);
      for (size_t i = 0; i < x.size(); ++i) x[i] = x[i] + dt * v[i];
      time += dt;
    }
    arena.release(mark);
    std::vector<std::pair<int64_t, int>> pairs;  // (row of the rollout, step)
    for (int64_t row = 0; row < W; ++row)
      for (int s = 0; s < steps; ++s) pairs.emplace_back(row, s);
    std::mt19937 rng(99);
    std::shuffle(pairs.begin(), pairs.end(), rng);
    size_t d_policy = 0, d_train = 0, total = 0;
    const size_t minibatch = 3;
    for (size_t lo = 0; lo < pairs.size(); lo += minibatch) {
      const size_t n = std::min(minibatch, pairs.size() - lo);
      std::vector<int64_t> mb_ids;
      std::vector<float> mb_x, mb_t;
      for (size_t i = 0; i < n; ++i) {
        const auto [row, s] = pairs[lo + i];
        mb_ids.push_back(ids[row]);
        mb_x.insert(mb_x.end(), xs[s].begin() + row * SA, xs[s].begin() + (row + 1) * SA);
        mb_t.push_back(ts[s]);
      }
      const auto a = policy_v(mb_ids, mb_x, mb_t), b = train_v(mb_ids, mb_x, mb_t);
      for (size_t i = 0; i < n; ++i) {
        const auto [row, s] = pairs[lo + i];
        d_policy += differing(a.data() + i * SA, vs[s].data() + row * SA, SA);
        d_train += differing(b.data() + i * SA, vs[s].data() + row * SA, SA);
        total += SA;
      }
    }
    gate("replay: rollout (width 4) vs policy schedule, minibatches of 3", d_policy, total);
    gate("replay: rollout (width 4) vs training forward, minibatches of 3", d_train, total);
  }
  // ---- update: the backward on the kept prefix gives the gradients of the training step's backward ----
  if (!time_only && step.policy_tape_ready()) {
    const std::vector<int64_t> ids = {2, 0, 3};
    const int64_t B = static_cast<int64_t>(ids.size());
    std::vector<float> x, times;
    gather(ids, &x, &times);
    std::vector<float> cot(x.size());
    std::mt19937 crng(5);
    std::normal_distribution<float> normal(0.0f, 1e-3f);
    for (auto& c : cot) c = normal(crng);
    DeviceBuffer grads_a(weights.grad_total_bytes()), grads_b(weights.grad_total_bytes()), grads_c(weights.grad_total_bytes());
    DeviceBuffer cot_dev(cot.size() * sizeof(float));
    kernels::zero_bytes(grads_a.data(), static_cast<int64_t>(grads_a.nbytes()));
    kernels::zero_bytes(grads_b.data(), static_cast<int64_t>(grads_b.nbytes()));
    kernels::zero_bytes(grads_c.data(), static_cast<int64_t>(grads_c.nbytes()));
    copy_host_to_device(cot_dev.data(), cot.data(), cot_dev.nbytes());
    Batch obs = make_observation(samples, ids, T);
    obs.in.actions = {obs.upload(x.data(), x.size() * sizeof(float)), {B, S, A}, DType::F32};
    obs.in.time = times;
    obs.in.cotangent = {cot_dev.data(), {B, S, A}, DType::F32};
    {  // the training step: joint forward, backward
      const size_t mark = arena.mark();
      StepState state;
      state.defer_loss_read = true;
      step.forward(obs.in, state);
      step.backward(obs.in, state, grads_a);
      arena.release(mark);
    }
    {  // the policy schedule: prefix kept (through a record, in another order and width), taped evaluation, the same backward
      const std::vector<int64_t> wide = {3, 1, 2, 0};
      Batch wide_obs = make_observation(samples, wide, T);
      const int64_t record = step.policy_record_bytes();
      DeviceBuffer records(static_cast<size_t>(record) * wide.size()), picked(static_cast<size_t>(record) * ids.size());
      const size_t mark = arena.mark();
      PolicyState ps;
      step.policy_prefix(wide_obs.in, ps);
      step.policy_export(ps, records.data());
      arena.release(mark);
      std::vector<int64_t> store_rows(ids.size());
      for (size_t row = 0; row < ids.size(); ++row) {  // the records of the update's samples, in its order
        const size_t at_row = std::find(wide.begin(), wide.end(), ids[row]) - wide.begin();
        store_rows[row] = static_cast<int64_t>(at_row);
        copy_device_to_device(static_cast<char*>(picked.data()) + row * record, static_cast<const char*>(records.data()) + at_row * record, record);
      }
      DeviceBuffer v_dev(x.size() * sizeof(float));
      {
        PolicyState kept;
        step.policy_import(B, picked.data(), kept);
        StepState tape;
        step.policy_velocity(kept, obs.in.actions, times, {v_dev.data(), {B, S, A}, DType::F32}, &tape);
        step.backward(obs.in, tape, grads_b);
        arena.release(mark);
      }
      {  // the same records picked out of the store by their rows
        DeviceBuffer rows_dev(store_rows.size() * sizeof(int64_t));
        copy_host_to_device(rows_dev.data(), store_rows.data(), rows_dev.nbytes());
        PolicyState kept;
        step.policy_import(B, records.data(), kept, static_cast<const int64_t*>(rows_dev.data()));
        StepState tape;
        step.policy_velocity(kept, obs.in.actions, times, {v_dev.data(), {B, S, A}, DType::F32}, &tape);
        step.backward(obs.in, tape, grads_c);
        arena.release(mark);
      }
    }
    std::vector<uint8_t> a(grads_a.nbytes()), b(grads_b.nbytes());
    copy_device_to_host(a.data(), grads_a.data(), a.size());
    copy_device_to_host(b.data(), grads_b.data(), b.size());
    size_t d = 0;
    for (size_t i = 0; i + 1 < a.size(); i += 2) d += a[i] != b[i] || a[i + 1] != b[i + 1];
    gate("update: gradients on the kept prefix vs the training step's", d, a.size() / 2);
    copy_device_to_host(a.data(), grads_c.data(), a.size());
    d = 0;
    for (size_t i = 0; i + 1 < a.size(); i += 2) d += a[i] != b[i] || a[i + 1] != b[i + 1];
    gate("update: the prefix kept from a store's rows vs from gathered records", d, a.size() / 2);
  } else if (!time_only) {
    std::printf("[SKIP] update on the kept prefix: the form trains prefix parameters (FRT_TRAIN_FROZEN=paligemma. or an adapter over the expert)\n");
  }
  // ---- time ----
  for (int64_t W : widths) {
    std::vector<int64_t> ids(W);
    for (int64_t i = 0; i < W; ++i) ids[i] = i % count;
    Batch obs = make_observation(samples, ids, T);
    std::vector<float> x, times;
    gather(ids, &x, &times);
    DeviceBuffer x_dev(x.size() * sizeof(float)), v_dev(x.size() * sizeof(float));
    copy_host_to_device(x_dev.data(), x.data(), x_dev.nbytes());
    const DTensor xt{x_dev.data(), {W, S, A}, DType::F32}, vt{v_dev.data(), {W, S, A}, DType::F32};
    double prefix_ms = 0.0, velocity_ms = 0.0, forward_ms = 0.0;
    for (int rep = 0; rep < 3; ++rep) {  // the last repetition is read
      const size_t mark = arena.mark();
      if (rep == 2 && profile::enabled()) profile::reset();
      cuda_synchronize();
      auto t0 = std::chrono::steady_clock::now();
      PolicyState ps;
      step.policy_prefix(obs.in, ps);
      cuda_synchronize();
      prefix_ms = ms_since(t0);
      t0 = std::chrono::steady_clock::now();
      for (int s = 0; s < steps; ++s) step.policy_velocity(ps, xt, times, vt);
      cuda_synchronize();
      velocity_ms = ms_since(t0) / steps;
      arena.release(mark);
    }
    if (profile::enabled()) {  // FRT_TRAIN_SYNC_PROFILE=1: where a rollout's time goes, by operation (synchronized, so the total is longer)
      std::printf("---- rollout of width %lld (one prefix, %d velocity steps)\n", static_cast<long long>(W), steps);
      profile::report(1.0);
    }
    if (W <= 16) {
      obs.in.actions = xt;
      obs.in.noise = xt;
      obs.in.time = times;
      for (int rep = 0; rep < 2; ++rep) {
        const size_t mark = arena.mark();
        cuda_synchronize();
        const auto t0 = std::chrono::steady_clock::now();
        StepState state;
        state.defer_loss_read = true;
        step.forward(obs.in, state);
        cuda_synchronize();
        forward_ms = ms_since(t0);
        arena.release(mark);
      }
    }
    // the update on the kept prefix: a taped evaluation and its backward, W transitions
    double update_ms = 0.0;
    if (step.policy_tape_ready()) {
      static DeviceBuffer grads(weights.grad_total_bytes());
      static bool zeroed = false;
      if (!zeroed) kernels::zero_bytes(grads.data(), static_cast<int64_t>(grads.nbytes()));
      zeroed = true;
      StepInputs upd;
      upd.batch = W;
      upd.actions = xt;
      upd.time = times;
      upd.cotangent = xt;  // any f32 [W, S, A]: the time of the backward does not depend on it
      for (int rep = 0; rep < 3; ++rep) {
        const size_t mark = arena.mark();
        PolicyState ps;
        step.policy_prefix(obs.in, ps);
        cuda_synchronize();
        if (rep == 2 && profile::enabled()) profile::reset();
        const auto t0 = std::chrono::steady_clock::now();
        const size_t tape_mark = arena.mark();
        StepState tape;
        step.policy_velocity(ps, xt, times, vt, &tape);
        step.backward(upd, tape, grads);
        arena.release(tape_mark);
        cuda_synchronize();
        update_ms = ms_since(t0);
        arena.release(mark);
      }
      if (profile::enabled()) {
        std::printf("---- update on the kept prefix, %lld transitions (taped evaluation + backward)\n", static_cast<long long>(W));
        profile::report(1.0);
      }
    }
    const double rollout = prefix_ms + steps * velocity_ms;
    std::printf("width %3lld: prefix %.1f ms, velocity %.2f ms per step, rollout of %d steps %.1f ms = %.2f ms per sample, %.1f samples/s", static_cast<long long>(W),
                prefix_ms, velocity_ms, steps, rollout, rollout / W, 1e3 * W / rollout);
    if (forward_ms > 0) std::printf("; %d training forwards %.1f ms (%.1fx)", steps, steps * forward_ms, steps * forward_ms / rollout);
    if (update_ms > 0) std::printf("; update on the kept prefix %.1f ms = %.2f ms per transition", update_ms, update_ms / W);
    std::printf("\n");
  }
  std::printf("%s\n", failures ? "POLICY_ROLLOUT FAIL" : (heuristic ? "POLICY_ROLLOUT REPORTED" : "POLICY_ROLLOUT PASS"));
  return failures ? 1 : 0;
}
