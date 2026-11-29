// A sample with an absent camera against the same sample with that camera's tokens left out of the layout.
// With the stated joint attention (FRT_TRAIN_JOINT_ATTENTION=stated) a sample's keys are gathered compact and every query
// row is computed in its own row: an absent camera's tokens are padding that no row reads, so every valid row of the
// sample is the bits of the layout without them (Config::cameras = 2, the present cameras in their order; the
// positions are the same, since an absent camera's tokens do not count in them). Both layouts run under one GEMM
// reference (the fixed reference rows, reference width 0), so no linear's algorithm follows the prefix length.
//   forward    the training forward: the prefix embeddings, every joint layer's prefix and suffix outputs at the valid
//              rows, the velocity
//   schedule   the policy schedule: the velocity and every layer's kept keys and values at the valid rows
//   update     the backward on the kept prefix (taped evaluation) against the training step's backward, both with the
//              absent cameras, bit for bit (the prefix frozen, the form the update runs in)
//   control    the same samples with every camera present: their valid rows are other bits (must differ)
//   backward   every trained parameter's gradient finite and the same bits twice, and none of the action expert's all
//              zero (a lost key's probability, a block's own keys say, leaves its value projection without one)
// and, read and not gated, the gradients of the two layouts (the backward's products run over the step's key layout,
// so the layouts are two accumulation orders there) and, with the stated attention, against the library's products
// in the same layout (another arithmetic: the yardstick is the products' own difference between the two layouts).
// Without the stated attention every comparison is reported only.
// Usage: test_absent_camera model.safetensors [--train-prefix]
//   --train-prefix  the whole model trains (the form of FRT_TRAIN_FROZEN, none by default): the backward walks the
//                   prefix too; the update gate needs a frozen prefix and is skipped
// Exit code 0 when every gate holds.
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <random>
#include <string>
#include <tuple>
#include <vector>

#include "core/arena.h"
#include "core/blas.h"
#include "core/cuda_buffer.h"
#include "core/weights.h"
#include "host_form.h"
#include "kernels/kernels.h"
#include "models/pi05/step.h"
#include "synthetic_samples.h"

using namespace flashrt_train;
using namespace flashrt_train::pi05;

namespace {

using Captured = std::map<std::string, std::vector<uint8_t>>;  // name -> the tensor's bytes, batch-major

// The samples of the test and which of their cameras are present (two of three each: the layout without the absent
// one is a two-camera layout).
struct Case {
  int64_t id;
  std::array<uint8_t, 3> present;
};

// A sample's prefix rows in the two layouts: (row in the three-camera layout, row in the two-camera layout, valid).
struct RowMap {
  std::vector<int64_t> full, kept;
  std::vector<bool> valid;
};

RowMap row_map(const Case& c, const Sample& s, int64_t T) {
  RowMap m;
  const int64_t V = arch::kVisionTokens;
  int64_t slot = 0;
  for (int cam = 0; cam < 3; ++cam) {
    if (!c.present[cam]) continue;
    for (int64_t t = 0; t < V; ++t) {
      m.full.push_back(cam * V + t);
      m.kept.push_back(slot * V + t);
      m.valid.push_back(true);
    }
    ++slot;
  }
  for (int64_t t = 0; t < T; ++t) {
    m.full.push_back(3 * V + t);
    m.kept.push_back(2 * V + t);
    m.valid.push_back(s.mask[t] != 0);
  }
  return m;
}

// The observation of `cases` in a layout: every camera with the masks (`cameras` 3), or the present ones alone (2).
// With `all_present` the three-camera layout's masks are all ones (the control).
Batch observation(const std::vector<Sample>& samples, const std::vector<Case>& cases, int64_t T, int cameras, bool all_present = false) {
  Batch b;
  const int64_t B = static_cast<int64_t>(cases.size());
  b.in.batch = B;
  for (int slot = 0; slot < cameras; ++slot) {
    std::vector<uint16_t> host;
    for (const Case& c : cases) {
      int cam = slot;
      if (cameras == 2) {  // the slot-th present camera
        int seen = -1;
        for (cam = 0; cam < 3; ++cam) {
          if (c.present[cam] && ++seen == slot) break;
        }
      }
      host.insert(host.end(), samples[c.id].images[cam].begin(), samples[c.id].images[cam].end());
    }
    b.in.images[slot] = {b.upload(host.data(), host.size() * 2), {B, 1, 3, arch::kImage, arch::kImage}, DType::BF16};
  }
  std::vector<int64_t> tokens;
  for (const Case& c : cases) {
    tokens.insert(tokens.end(), samples[c.id].tokens.begin(), samples[c.id].tokens.end());
    b.in.lang_masks.insert(b.in.lang_masks.end(), samples[c.id].mask.begin(), samples[c.id].mask.end());
    if (cameras == 3) {
      for (int cam = 0; cam < 3; ++cam) b.in.image_masks.push_back(all_present ? 1 : c.present[cam]);
    }
  }
  b.in.lang_tokens = {b.upload(tokens.data(), tokens.size() * sizeof(int64_t)), {B, T}, DType::I64};
  return b;
}

std::vector<uint8_t> download(const DTensor& t) {
  std::vector<uint8_t> host(t.nbytes());
  copy_device_to_host(host.data(), t.data, host.size());
  return host;
}

// Elements of rows `rows_a` of a (a batch of `len_a` rows a sample, `width` bytes a row) that differ from rows
// `rows_b` of b, over the rows marked in `use`; `elem` bytes an element. Adds to *total.
size_t differing_rows(const uint8_t* a, int64_t len_a, const uint8_t* b, int64_t len_b, int64_t sample, const std::vector<int64_t>& rows_a,
                      const std::vector<int64_t>& rows_b, const std::vector<bool>& use, size_t width, size_t elem, size_t* total) {
  size_t d = 0;
  for (size_t i = 0; i < rows_a.size(); ++i) {
    if (!use[i]) continue;
    const uint8_t* ra = a + (static_cast<size_t>(sample * len_a + rows_a[i])) * width;
    const uint8_t* rb = b + (static_cast<size_t>(sample * len_b + rows_b[i])) * width;
    for (size_t e = 0; e < width; e += elem) d += std::memcmp(ra + e, rb + e, elem) != 0;
    *total += width / elem;
  }
  return d;
}

}  // namespace

int main(int argc, char** argv) {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  if (argc < 2) {
    std::fprintf(stderr, "usage: %s model.safetensors [--train-prefix]\n", argv[0]);
    return 2;
  }
  const bool train_prefix = argc > 2 && std::strcmp(argv[2], "--train-prefix") == 0;
  HostForm form = HostForm::from_env();
  form.objective = "policy";
  if (!train_prefix && form.frozen.empty() && form.adapter.empty()) form.frozen.push_back("paligemma.");  // the update's form: the prefix frozen
  Config full = form.config;
  if (full.image_frames != 1 || full.soft_prompt_tokens != 0 || full.cameras != 3) {
    std::fprintf(stderr, "test_absent_camera covers the plain tower of three cameras without a soft prompt\n");
    return 2;
  }
  Config kept = full;
  kept.cameras = 2;
  const auto objective_ptr = form.make_objective();
  const Objective& objective = *objective_ptr;
  auto weights = form.load_weights(argv[1], objective);
  const int64_t S = full.suffix_len, A = weights.get("model.action_out_proj.weight").shape[0], T = full.text_tokens, SA = S * A;
  const int64_t V = arch::kVisionTokens, HD = arch::kHeadDim, P3 = 3 * V + T, P2 = 2 * V + T;
  std::vector<Sample> samples;
  for (int64_t id = 0; id < 3; ++id) samples.push_back(make_sample(id, T, S, A));
  // the middle camera absent, the first (no real token leads the prefix), the last (text right behind a gap)
  const std::vector<Case> cases = {{0, {1, 0, 1}}, {1, {0, 1, 1}}, {2, {1, 1, 0}}};
  const int64_t B = static_cast<int64_t>(cases.size());

  Blas blas;
  blas.set_invariant(true);
  blas.set_reference_width(0);  // the fixed reference everywhere: one algorithm per operator for both prefix lengths
  Arena arena(cuda_free_bytes() - (static_cast<size_t>(8) << 30) - (train_prefix ? weights.grad_total_bytes() : 0));  // room for a gradient buffer
  Step step3(weights, blas, arena, full, objective);
  Step step2(weights, blas, arena, kept, objective);
  const bool stated = Step::default_joint_attention_stated();
  std::printf("%s; GEMM algorithms: invariant (the fixed reference); joint attention: %s\n", form.describe().c_str(),
              stated ? "stated (gates)" : "the library's products (reported only)");
  int failures = 0;
  auto gate = [&](const std::string& name, size_t differ, size_t total, bool must_differ = false, bool applies = true) {
    const bool ok = must_differ ? differ > 0 : differ == 0;
    if (!ok && applies) ++failures;
    std::printf("[%s] %-74s %zu of %zu elements differ\n", ok ? "PASS" : (applies ? "FAIL" : "DIFF"), name.c_str(), differ, total);
  };
  std::vector<RowMap> maps;
  for (const Case& c : cases) maps.push_back(row_map(c, samples[c.id], T));

  std::vector<float> x, times;
  for (const Case& c : cases) {
    x.insert(x.end(), samples[c.id].noise.begin(), samples[c.id].noise.end());
    times.push_back(samples[c.id].time);
  }
  // ---- the training forward ----
  const std::vector<std::string> prefix_names = [] {
    std::vector<std::string> n = {"prefix_embs"};
    for (int64_t layer = 0; layer + 1 < arch::kLayers; ++layer) n.push_back("joint." + std::to_string(layer) + ".prefix_out");
    return n;
  }();
  auto forward = [&](Step& step, Batch& obs) {
    obs.in.actions = {obs.upload(x.data(), x.size() * sizeof(float)), {B, S, A}, DType::F32};
    obs.in.noise = obs.in.actions;
    obs.in.time = times;
    Captured captured;
    const auto capture = [&](const std::string& name, const DTensor& t) {
      if (name == "prefix_embs" || name == "action_out.0" || name.rfind("joint.", 0) == 0) captured[name] = download(t);
    };
    const size_t mark = arena.mark();
    StepState state;
    step.forward(obs.in, state, capture);
    arena.release(mark);
    return captured;
  };
  Batch obs3 = observation(samples, cases, T, 3), obs2 = observation(samples, cases, T, 2), obs_all = observation(samples, cases, T, 3, true);
  const Captured f3 = forward(step3, obs3), f2 = forward(step2, obs2), f_all = forward(step3, obs_all);
  {
    size_t d = 0, total = 0, d_ctl = 0, total_ctl = 0, d_pad = 0, total_pad = 0;
    for (const auto& name : prefix_names) {
      const size_t width = arch::kVlmDim * 2;
      for (int64_t b = 0; b < B; ++b) {
        const RowMap& m = maps[b];
        std::vector<bool> padded(m.valid.size());
        for (size_t i = 0; i < padded.size(); ++i) padded[i] = !m.valid[i];
        d += differing_rows(f3.at(name).data(), P3, f2.at(name).data(), P2, b, m.full, m.kept, m.valid, width, 2, &total);
        d_pad += differing_rows(f3.at(name).data(), P3, f2.at(name).data(), P2, b, m.full, m.kept, padded, width, 2, &total_pad);
        d_ctl += differing_rows(f_all.at(name).data(), P3, f2.at(name).data(), P2, b, m.full, m.kept, m.valid, width, 2, &total_ctl);
      }
    }
    gate("forward: prefix embeddings and 17 prefix outputs, the valid rows", d, total, false, stated);
    std::printf("       (the padded text rows: %zu of %zu elements differ, read only)\n", d_pad, total_pad);
    size_t ds = 0, totals = 0, ds_ctl = 0, totals_ctl = 0;
    for (int64_t layer = 0; layer < arch::kLayers; ++layer) {
      const std::string name = "joint." + std::to_string(layer) + ".suffix_out";
      const auto& a = f3.at(name);
      const auto& b = f2.at(name);
      const auto& c = f_all.at(name);
      for (size_t i = 0; i < a.size(); i += 2) {
        ds += std::memcmp(&a[i], &b[i], 2) != 0;
        ds_ctl += std::memcmp(&c[i], &b[i], 2) != 0;
      }
      totals += a.size() / 2, totals_ctl += a.size() / 2;
    }
    gate("forward: 18 suffix outputs (the action rows)", ds, totals, false, stated);
    const auto& va = f3.at("action_out.0");
    const auto& vb = f2.at("action_out.0");
    const auto& vc = f_all.at("action_out.0");
    size_t dv = 0, dv_ctl = 0;
    for (size_t i = 0; i < va.size(); i += 4) dv += std::memcmp(&va[i], &vb[i], 4) != 0, dv_ctl += std::memcmp(&vc[i], &vb[i], 4) != 0;
    gate("forward: the velocity", dv, va.size() / 4, false, stated);
    gate("control: every camera present vs the layout without it, valid prefix rows", d_ctl, total_ctl, true);
    gate("control: every camera present, the action rows and the velocity", ds_ctl + dv_ctl, totals_ctl + va.size() / 4, true);
  }

  // ---- the policy schedule ----
  {
    DeviceBuffer x_dev(x.size() * sizeof(float)), v3(x.size() * sizeof(float)), v2(x.size() * sizeof(float));
    copy_host_to_device(x_dev.data(), x.data(), x_dev.nbytes());
    std::vector<std::vector<uint8_t>> k3, val3, k2, val2;
    for (auto [step, obs, v, k, val] : {std::make_tuple(&step3, &obs3, &v3, &k3, &val3), std::make_tuple(&step2, &obs2, &v2, &k2, &val2)}) {
      const size_t mark = arena.mark();
      PolicyState ps;
      step->policy_prefix(obs->in, ps);
      step->policy_velocity(ps, {x_dev.data(), {B, S, A}, DType::F32}, times, {v->data(), {B, S, A}, DType::F32});
      for (int64_t layer = 0; layer < arch::kLayers; ++layer) k->push_back(download(ps.k[layer])), val->push_back(download(ps.v[layer]));
      arena.release(mark);
    }
    std::vector<float> a(x.size()), b(x.size());
    copy_device_to_host(a.data(), v3.data(), v3.nbytes());
    copy_device_to_host(b.data(), v2.data(), v2.nbytes());
    size_t dv = 0;
    for (size_t i = 0; i < a.size(); ++i) dv += std::memcmp(&a[i], &b[i], 4) != 0;
    gate("schedule: the velocity", dv, a.size(), false, stated);
    size_t d = 0, total = 0;
    for (int64_t layer = 0; layer < arch::kLayers; ++layer)
      for (int64_t s = 0; s < B; ++s) {
        RowMap m = maps[s];
        for (int64_t t = 0; t < S; ++t) {  // the action rows behind the prefix
          m.full.push_back(P3 + t);
          m.kept.push_back(P2 + t);
          m.valid.push_back(true);
        }
        d += differing_rows(k3[layer].data(), P3 + S, k2[layer].data(), P2 + S, s, m.full, m.kept, m.valid, HD * 2, 2, &total);
        d += differing_rows(val3[layer].data(), P3 + S, val2[layer].data(), P2 + S, s, m.full, m.kept, m.valid, HD * 2, 2, &total);
      }
    gate("schedule: every layer's kept keys and values, the valid and the action rows", d, total, false, stated);
  }

  // ---- the backward: the kept prefix against the training step, both with the absent cameras; the layouts read ----
  {
    std::vector<float> cot(x.size());
    std::mt19937 crng(5);
    std::normal_distribution<float> normal(0.0f, 1e-3f);
    for (auto& c : cot) c = normal(crng);
    DeviceBuffer cot_dev(cot.size() * sizeof(float));
    copy_host_to_device(cot_dev.data(), cot.data(), cot_dev.nbytes());
    auto train_grads = [&](Step& step, Batch& obs) {
      DeviceBuffer grads(weights.grad_total_bytes());
      kernels::zero_bytes(grads.data(), static_cast<int64_t>(grads.nbytes()));
      obs.in.cotangent = {cot_dev.data(), {B, S, A}, DType::F32};
      const size_t mark = arena.mark();
      StepState state;
      state.defer_loss_read = true;
      step.forward(obs.in, state);
      step.backward(obs.in, state, grads);
      arena.release(mark);
      return download({grads.data(), {static_cast<int64_t>(grads.nbytes())}, DType::U8});
    };
    const auto g3 = train_grads(step3, obs3), g2 = train_grads(step2, obs2), g3_again = train_grads(step3, obs3);
    std::vector<uint8_t> g_products, g_products2;
    if (stated) {  // the same layouts by the library's products, for the readings
      Step products3(weights, blas, arena, full, objective), products2(weights, blas, arena, kept, objective);
      products3.set_joint_attention_stated(false);
      products2.set_joint_attention_stated(false);
      g_products = train_grads(products3, obs3);
      g_products2 = train_grads(products2, obs2);
    }
    const bool tape = step3.policy_tape_ready();
    std::vector<uint8_t> gt;
    if (tape) {
      DeviceBuffer grads(weights.grad_total_bytes());
      kernels::zero_bytes(grads.data(), static_cast<int64_t>(grads.nbytes()));
      const int64_t record = step3.policy_record_bytes();
      DeviceBuffer records(static_cast<size_t>(record) * B);
      const size_t mark = arena.mark();
      {
        PolicyState ps;
        step3.policy_prefix(obs3.in, ps);
        step3.policy_export(ps, records.data());
      }
      arena.release(mark);
      PolicyState kept_ps;
      step3.policy_import(B, records.data(), kept_ps);
      StepState tape;
      DeviceBuffer v_dev(x.size() * sizeof(float));
      step3.policy_velocity(kept_ps, obs3.in.actions, times, {v_dev.data(), {B, S, A}, DType::F32}, &tape);
      step3.backward(obs3.in, tape, grads);
      arena.release(mark);
      gt = download({grads.data(), {static_cast<int64_t>(grads.nbytes())}, DType::U8});
    }
    size_t d = 0, d_layouts = 0, d_again = 0, nonfinite = 0, zero_params = 0, expert_params = 0;
    // relative L2 of a against b over every gradient, and the largest of a parameter's
    struct Distance {
      double num = 0.0, den = 0.0, worst = 0.0;
      std::string worst_name;
      void add(const std::string& name, double pn, double pd) {
        num += pn, den += pd;
        const double r = pd > 0.0 ? std::sqrt(pn / pd) : (pn > 0.0 ? 1.0 : 0.0);
        if (r > worst) worst = r, worst_name = name;
      }
      double rel() const { return den > 0.0 ? std::sqrt(num / den) : 0.0; }
    };
    Distance layouts, arithmetics, products_layouts;
    size_t total = 0;
    const auto value = [](const std::vector<uint8_t>& g, size_t at, size_t elem) {
      if (elem == 4) {
        float f;
        std::memcpy(&f, &g[at], 4);
        return static_cast<double>(f);
      }
      uint16_t u;
      std::memcpy(&u, &g[at], 2);
      return static_cast<double>(bf16_to_f32(u));
    };
    for (const auto& p : weights.params()) {  // each gradient in its parameter's dtype
      if (!p.in_graph || p.grad_offset == ParamView::kNoGrad) continue;
      const size_t elem = dtype_size(p.dtype), n = p.nbytes / elem;
      total += n;
      double pn[3] = {0, 0, 0}, pd[3] = {0, 0, 0};
      bool all_zero = true;
      for (size_t i = 0; i < n; ++i) {
        const size_t at = p.grad_offset + i * elem;
        if (tape) d += std::memcmp(&gt[at], &g3[at], elem) != 0;
        d_layouts += std::memcmp(&g2[at], &g3[at], elem) != 0;
        d_again += std::memcmp(&g3_again[at], &g3[at], elem) != 0;
        const double a = value(g3, at, elem), b = value(g2, at, elem);
        nonfinite += !std::isfinite(a);
        all_zero = all_zero && a == 0.0;
        pn[0] += (a - b) * (a - b), pd[0] += b * b;
        if (stated) {
          const double c = value(g_products, at, elem), e = value(g_products2, at, elem);
          pn[1] += (a - c) * (a - c), pd[1] += c * c;
          pn[2] += (c - e) * (c - e), pd[2] += e * e;
        }
      }
      // the action expert's: every one of its parameters reaches the velocity (a prefix parameter may not: a key bias
      // moves no probability, the last layer's prefix queries have no reader)
      if (p.name.find("gemma_expert.") != std::string::npos) {
        ++expert_params;
        if (all_zero) {
          ++zero_params;
          std::printf("       all-zero gradient: %s\n", p.name.c_str());
        }
      }
      layouts.add(p.name, pn[0], pd[0]);
      if (stated) arithmetics.add(p.name, pn[1], pd[1]), products_layouts.add(p.name, pn[2], pd[2]);
    }
    gate("backward: the training step's gradients, finite and the same bits twice", d_again + nonfinite, total);
    gate("backward: the action expert's parameters whose gradient is all zero", zero_params, expert_params);
    if (tape) {
      gate("update: gradients on the kept prefix vs the training step's, absent cameras", d, total);
    } else {
      std::printf("[SKIP] update on the kept prefix: the form trains prefix parameters\n");
    }
    std::printf("[READ] the gradients of the two layouts (%s): %zu of %zu elements differ, relative L2 %.3e (largest %.3e, %s)\n",
                tape ? "the action expert's" : "every trained parameter's", d_layouts, total, layouts.rel(), layouts.worst, layouts.worst_name.c_str());
    if (stated) {
      std::printf("[READ] stated attention vs the library's products, the layout with the cameras absent: relative L2 %.3e (largest %.3e, %s)\n",
                  arithmetics.rel(), arithmetics.worst, arithmetics.worst_name.c_str());
      std::printf("[READ] the yardstick: the products' own two layouts: relative L2 %.3e (largest %.3e, %s)\n", products_layouts.rel(),
                  products_layouts.worst, products_layouts.worst_name.c_str());
    }
  }
  std::printf("%s\n", failures ? "ABSENT_CAMERA FAIL" : (stated ? "ABSENT_CAMERA PASS" : "ABSENT_CAMERA REPORTED"));
  return failures ? 1 : 0;
}
