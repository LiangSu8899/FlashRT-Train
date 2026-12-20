// The Gated DeltaNet token mixer's backward (kernels/gated_delta_backward.cu): the column form against the plain
// form, its reference.
//   test_gated_delta_backward            the checks
//   test_gated_delta_backward bench      ms of a call of 256 rows of a share's shape (8 key heads, 24 value heads)
//   test_gated_delta_backward one S E    the same for one form (S 1: staged; E: the history's interval)
//   test_gated_delta_backward bench VH   the bench with VH value heads (and VH / 3 key heads)
//   test_gated_delta_backward digest     a hash of every output of the column form, unstaged and staged, for calls of
//                                        several lengths and value heads: two builds' (another blocking of the
//                                        columns) the same bits when their lines are
// Checks, for calls of 1, 5, 70 and 257 rows, from an empty state and from a given one, with and without an adjoint
// of the state after the call:
//   history   the column form's state after every row == the plain form's history, as bits; and the state after the
//             last row == the forward's (gated_delta_scan_bf16 from the same state), as bits
//   outputs   every output of the backward (the adjoints of the convolution's output, z, b and a, of the state before
//             the call; the gradients of the gated norm's weight, A_log and dt_bias) against the plain form's, rel-L2
//             (the same values summed in other orders: about 1e-7 to 1e-6; the bound, 1e-5, catches a wrong term)
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <utility>
#include <random>
#include <string>
#include <vector>

#include "core/cuda_buffer.h"
#include "kernels/kernels.h"

using namespace flashrt_train;

namespace {

constexpr int kD = 128;
int failures = 0;

void expect(bool ok, const std::string& what) {
  std::printf("%s  %s\n", ok ? "ok  " : "FAIL", what.c_str());
  if (!ok) ++failures;
}

uint16_t to_bf16(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  u += 0x7fffu + ((u >> 16) & 1u);
  return static_cast<uint16_t>(u >> 16);
}

template <typename T>
DeviceBuffer upload(const std::vector<T>& v) {
  DeviceBuffer d(std::max<size_t>(v.size(), 1) * sizeof(T));
  if (!v.empty()) copy_host_to_device(d.data(), v.data(), v.size() * sizeof(T));
  return d;
}

std::vector<float> download(const DeviceBuffer& d, size_t n) {
  cuda_synchronize();
  std::vector<float> h(n);
  copy_device_to_host(h.data(), d.data(), n * 4);
  return h;
}

double rel_l2(const std::vector<float>& got, const std::vector<float>& want) {
  double num = 0.0, den = 0.0;
  for (size_t i = 0; i < got.size(); ++i) {
    const double d = static_cast<double>(got[i]) - want[i];
    num += d * d;
    den += static_cast<double>(want[i]) * want[i];
  }
  return den > 0.0 ? std::sqrt(num / den) : std::sqrt(num);
}

struct Inputs {
  int rows = 0, key_heads = 0, value_heads = 0;
  int channels = 0, value_dim = 0, gate_pitch = 0;
  DeviceBuffer qkv, gates, a_log, dt_bias, norm_weight, initial, adjoint_in, d_out;
  bool has_initial = false, has_adjoint = false;
};

Inputs make(int rows, int key_heads, int value_heads, bool initial, bool adjoint, uint32_t seed) {
  std::mt19937 rng(seed);
  std::normal_distribution<float> normal(0.0f, 1.0f);
  Inputs in;
  in.rows = rows, in.key_heads = key_heads, in.value_heads = value_heads;
  in.value_dim = value_heads * kD;
  in.channels = 2 * key_heads * kD + in.value_dim;
  in.gate_pitch = in.value_dim + 2 * value_heads;  // [z | b | a], as a layer's stacked projections lay them
  std::vector<uint16_t> qkv(static_cast<size_t>(rows) * in.channels), gates(static_cast<size_t>(rows) * in.gate_pitch), w(kD), dy(static_cast<size_t>(rows) * in.value_dim);
  for (auto& x : qkv) x = to_bf16(normal(rng));
  for (int t = 0; t < rows; ++t)
    for (int c = 0; c < in.gate_pitch; ++c) gates[static_cast<size_t>(t) * in.gate_pitch + c] = to_bf16(c < in.value_dim ? normal(rng) : 1.5f * normal(rng));
  for (auto& x : w) x = to_bf16(1.0f + 0.2f * normal(rng));
  for (auto& x : dy) x = to_bf16(0.05f * normal(rng));
  std::vector<float> a_log(static_cast<size_t>(value_heads)), dt_bias(a_log.size());
  for (int h = 0; h < value_heads; ++h) {
    a_log[static_cast<size_t>(h)] = std::log(0.05f + 3.0f * std::fabs(normal(rng)) / 3.0f);
    dt_bias[static_cast<size_t>(h)] = normal(rng);
  }
  const size_t state = static_cast<size_t>(value_heads) * kD * kD;
  std::vector<float> s0(state), a0(state);
  for (auto& x : s0) x = 0.05f * normal(rng);
  for (auto& x : a0) x = 0.01f * normal(rng);
  in.qkv = upload(qkv), in.gates = upload(gates), in.norm_weight = upload(w), in.d_out = upload(dy);
  in.a_log = upload(a_log), in.dt_bias = upload(dt_bias);
  in.has_initial = initial, in.has_adjoint = adjoint;
  in.initial = upload(initial ? s0 : std::vector<float>{});
  in.adjoint_in = upload(adjoint ? a0 : std::vector<float>{});
  return in;
}

struct Outputs {
  std::vector<float> d_mixed, d_z, d_b, d_a, d_norm, d_a_log, d_dt_bias, adjoint, history;
};

// One backward of a form. plain: the history from gated_delta_history_bf16, the plain kernels; else the column form.
// staged: the column form's staged kernels; every > 0: the history every so many rows (0: FRT_TRAIN_LM_DELTA_EVERY)
Outputs run(const Inputs& in, bool plain, double* ms = nullptr, int reps = 0, bool staged = false, int every = 0) {
  const int64_t R = in.rows, KH = in.key_heads, VH = in.value_heads;
  const size_t state = static_cast<size_t>(VH) * kD * kD;
  const uint16_t* z = static_cast<const uint16_t*>(in.gates.data());
  DeviceBuffer d_mixed(static_cast<size_t>(R * in.channels) * 4), d_z(static_cast<size_t>(R * in.value_dim) * 4), d_b(static_cast<size_t>(R * VH) * 4),
      d_a(static_cast<size_t>(R * VH) * 4), d_norm(static_cast<size_t>(VH * kD) * 4), d_a_log(static_cast<size_t>(VH) * 4), d_dt_bias(static_cast<size_t>(VH) * 4),
      adjoint(state * 4);
  DeviceBuffer history, d_q, d_k, d_v, scratch;
  if (plain) {
    history = DeviceBuffer(static_cast<size_t>(kernels::gated_delta_history_floats(R, VH)) * 4);
    d_q = DeviceBuffer(static_cast<size_t>(R * VH * kD) * 4);
    d_k = DeviceBuffer(static_cast<size_t>(R * VH * kD) * 4);
    d_v = DeviceBuffer(static_cast<size_t>(R * in.value_dim) * 4);
  } else {
    scratch = DeviceBuffer(static_cast<size_t>(kernels::gated_delta_backward_scratch_floats(R, KH, VH)) * 4);
  }
  kernels::GatedDeltaBackward p;
  p.qkv = static_cast<const uint16_t*>(in.qkv.data());
  p.z = z;
  p.b = z + in.value_dim;
  p.a = z + in.value_dim + VH;
  p.z_pitch = in.gate_pitch;
  p.gate_pitch = in.gate_pitch;
  p.a_log = static_cast<const float*>(in.a_log.data());
  p.dt_bias = static_cast<const float*>(in.dt_bias.data());
  p.norm_weight = static_cast<const uint16_t*>(in.norm_weight.data());
  p.initial = in.has_initial ? static_cast<const float*>(in.initial.data()) : nullptr;
  p.history = plain ? static_cast<const float*>(history.data()) : nullptr;
  p.adjoint = in.has_adjoint ? static_cast<float*>(adjoint.data()) : nullptr;
  p.d_out = static_cast<const uint16_t*>(in.d_out.data());
  p.d_q = static_cast<float*>(d_q.data());
  p.d_k = static_cast<float*>(d_k.data());
  p.d_v = static_cast<float*>(d_v.data());
  p.d_mixed = static_cast<float*>(d_mixed.data());
  p.d_z = static_cast<float*>(d_z.data());
  p.d_b = static_cast<float*>(d_b.data());
  p.d_a = static_cast<float*>(d_a.data());
  p.d_norm = static_cast<float*>(d_norm.data());
  p.d_a_log = static_cast<float*>(d_a_log.data());
  p.d_dt_bias = static_cast<float*>(d_dt_bias.data());
  p.rows = R, p.key_heads = KH, p.value_heads = VH;
  p.plain = plain;
  if (const char* how = std::getenv("FRT_TRAIN_LM_DELTA_EVERY")) p.history_every = std::max(1, std::atoi(how));
  if (const char* how = std::getenv("FRT_TRAIN_LM_DELTA_AHEAD")) p.ahead = std::string(how) == "1";
  if (every > 0) p.history_every = every;
  p.staged = staged;
  p.scratch = static_cast<float*>(scratch.data());
  auto once = [&] {
    if (in.has_adjoint) copy_device_to_device(adjoint.data(), in.adjoint_in.data(), state * 4);
    if (plain) kernels::gated_delta_history_bf16(p.qkv, p.a, p.b, in.gate_pitch, p.a_log, p.dt_bias, p.initial, static_cast<float*>(history.data()), R, KH, VH);
    kernels::gated_delta_backward_bf16(p);
  };
  once();
  if (ms != nullptr) {
    std::vector<double> t;
    for (int r = 0; r < reps; ++r) {
      cuda_synchronize();
      const auto t0 = std::chrono::steady_clock::now();
      once();
      cuda_synchronize();
      t.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    }
    std::sort(t.begin(), t.end());
    *ms = t[t.size() / 2];
  }
  Outputs out;
  out.d_mixed = download(d_mixed, static_cast<size_t>(R * in.channels));
  out.d_z = download(d_z, static_cast<size_t>(R * in.value_dim));
  out.d_b = download(d_b, static_cast<size_t>(R * VH));
  out.d_a = download(d_a, static_cast<size_t>(R * VH));
  out.d_norm = download(d_norm, static_cast<size_t>(VH * kD));
  out.d_a_log = download(d_a_log, static_cast<size_t>(VH));
  out.d_dt_bias = download(d_dt_bias, static_cast<size_t>(VH));
  if (in.has_adjoint) out.adjoint = download(adjoint, state);
  out.history = plain ? download(history, static_cast<size_t>(kernels::gated_delta_history_floats(R, VH))) : download(scratch, static_cast<size_t>(kernels::gated_delta_history_floats(R, VH)));
  return out;
}

// The forward's state after the call's rows, from the same state (one session in slot 0).
std::vector<float> forward_state(const Inputs& in) {
  const int64_t R = in.rows, VH = in.value_heads;
  const size_t state = static_cast<size_t>(VH) * kD * kD;
  DeviceBuffer s(state * 4), out(static_cast<size_t>(R * in.value_dim) * 2);
  if (in.has_initial) {
    copy_device_to_device(s.data(), in.initial.data(), state * 4);
  } else {
    zero_device(s.data(), state * 4);
  }
  const std::vector<int32_t> arrays = {0, 0, static_cast<int32_t>(R), static_cast<int32_t>(R)};  // slot | row_begin [2] | commit
  const DeviceBuffer a = upload(arrays);
  const uint16_t* z = static_cast<const uint16_t*>(in.gates.data());
  kernels::GatedDeltaScan g;
  g.qkv = static_cast<const uint16_t*>(in.qkv.data());
  g.z = z;
  g.b = z + in.value_dim;
  g.a = z + in.value_dim + VH;
  g.z_pitch = in.gate_pitch;
  g.gate_pitch = in.gate_pitch;
  g.a_log = static_cast<const float*>(in.a_log.data());
  g.dt_bias = static_cast<const float*>(in.dt_bias.data());
  g.norm_weight = static_cast<const uint16_t*>(in.norm_weight.data());
  g.state = static_cast<float*>(s.data());
  g.slot = static_cast<const int32_t*>(a.data());
  g.row_begin = static_cast<const int32_t*>(a.data()) + 1;
  g.commit = static_cast<const int32_t*>(a.data()) + 3;
  g.out = static_cast<uint16_t*>(out.data());
  g.sessions = 1;
  g.key_heads = in.key_heads;
  g.value_heads = VH;
  kernels::gated_delta_scan_bf16(g);
  return download(s, state);
}

void check(int rows, bool initial, bool adjoint, uint32_t seed) {
  const int KH = 2, VH = 6;
  const Inputs in = make(rows, KH, VH, initial, adjoint, seed);
  const Outputs plain = run(in, true), columns = run(in, false);
  char tag[96];
  std::snprintf(tag, sizeof tag, " [%d rows, %s state, %s adjoint after]", rows, initial ? "a given" : "an empty", adjoint ? "an" : "no");
  // the column form keeps the state after every `every`-th row (FRT_TRAIN_LM_DELTA_EVERY; slot s: after row
  // (s + 1) every - 1), the plain form after every row
  const int every = [] {
    const char* how = std::getenv("FRT_TRAIN_LM_DELTA_EVERY");
    const char* ahead = std::getenv("FRT_TRAIN_LM_DELTA_AHEAD");
    return how != nullptr && !(ahead != nullptr && std::string(ahead) == "1") ? std::max(1, std::atoi(how)) : 1;
  }();
  const size_t square = static_cast<size_t>(kD) * kD;
  size_t differ = 0, compared = 0;
  for (int h = 0; h < VH; ++h)
    for (int slot = 0; (slot + 1) * every <= rows; ++slot) {
      const size_t at = (static_cast<size_t>(h) * rows + slot) * square, want = (static_cast<size_t>(h) * rows + (slot + 1) * every - 1) * square;
      for (size_t e = 0; e < square; ++e) differ += std::memcmp(&plain.history[want + e], &columns.history[at + e], 4) != 0;
      compared += square;
    }
  const std::vector<float> fwd = forward_state(in);
  size_t fwd_differ = 0;
  if (rows % every == 0)
    for (int h = 0; h < VH; ++h)
      for (size_t e = 0; e < square; ++e)
        fwd_differ += std::memcmp(&fwd[static_cast<size_t>(h) * square + e], &columns.history[(static_cast<size_t>(h) * rows + rows / every - 1) * square + e], 4) != 0;
  expect(differ == 0 && fwd_differ == 0, "history: the column form's kept states == the plain form's (" + std::to_string(differ) + " of " + std::to_string(compared) +
                                             " differ, every " + std::to_string(every) + " rows), its last == the forward's state (" + std::to_string(fwd_differ) +
                                             " differ)" + tag);
  struct Item {
    const char* name;
    const std::vector<float>& got;
    const std::vector<float>& want;
  };
  std::vector<Item> items = {{"d_mixed", columns.d_mixed, plain.d_mixed}, {"d_z", columns.d_z, plain.d_z},          {"d_b", columns.d_b, plain.d_b},
                             {"d_a", columns.d_a, plain.d_a},             {"d_norm", columns.d_norm, plain.d_norm}, {"d_a_log", columns.d_a_log, plain.d_a_log},
                             {"d_dt_bias", columns.d_dt_bias, plain.d_dt_bias}};
  if (adjoint) items.push_back({"adjoint", columns.adjoint, plain.adjoint});
  std::string line = "outputs against the plain form, rel-L2:";
  bool ok = true;
  for (const Item& it : items) {
    const double r = rel_l2(it.got, it.want);
    char buf[48];
    std::snprintf(buf, sizeof buf, " %s %.1e", it.name, r);
    line += buf;
    ok = ok && r < 1e-5 && std::isfinite(r);
  }
  expect(ok, line + tag);
}

// The staged form against the column form of the same history interval: every output and the kept states, as bits.
void staged_check(int rows, bool initial, bool adjoint, uint32_t seed) {
  const int KH = 2, VH = 6;
  const Inputs in = make(rows, KH, VH, initial, adjoint, seed);
  for (const int every : {1, 2, 4}) {
    const Outputs want = run(in, false, nullptr, 0, false, every), got = run(in, false, nullptr, 0, true, every);
    size_t differ = 0, compared = 0;
    auto cmp = [&](const std::vector<float>& a, const std::vector<float>& b, size_t n) {
      for (size_t i = 0; i < n; ++i) differ += std::memcmp(&a[i], &b[i], 4) != 0;
      compared += n;
    };
    cmp(got.d_mixed, want.d_mixed, want.d_mixed.size());
    cmp(got.d_z, want.d_z, want.d_z.size());
    cmp(got.d_b, want.d_b, want.d_b.size());
    cmp(got.d_a, want.d_a, want.d_a.size());
    cmp(got.d_norm, want.d_norm, want.d_norm.size());
    cmp(got.d_a_log, want.d_a_log, want.d_a_log.size());
    cmp(got.d_dt_bias, want.d_dt_bias, want.d_dt_bias.size());
    cmp(got.adjoint, want.adjoint, want.adjoint.size());
    const size_t square = static_cast<size_t>(kD) * kD;
    for (int h = 0; h < VH; ++h)
      for (int slot = 0; (slot + 1) * every <= rows; ++slot) {
        const size_t at = (static_cast<size_t>(h) * rows + slot) * square;
        for (size_t e = 0; e < square; ++e) differ += std::memcmp(&got.history[at + e], &want.history[at + e], 4) != 0;
        compared += square;
      }
    char text[200];
    std::snprintf(text, sizeof text, "staged: the staged form == the column form, every output and kept state as bits (%zu of %zu differ) [%d rows, every %d, %s state, %s adjoint after]",
                  differ, compared, rows, every, initial ? "a given" : "an empty", adjoint ? "an" : "no");
    expect(differ == 0 && compared > 0, text);
  }
}

// The causal convolution's backward: the weight's gradient over a window of inputs against a thread a (channel, tap),
// every output as bits (a width of 4, with and without carried inputs and the adjoints of the rows after the call).
void conv_check() {
  std::mt19937 rng(7);
  std::normal_distribution<float> normal(0.0f, 1.0f);
  const int64_t channels = 640, width = 4, pitch = channels + 96;
  for (const int64_t rows : {1, 2, 3, 5, 70, 256, 257})
    for (const bool carried : {false, true}) {
      std::vector<uint16_t> x(static_cast<size_t>(rows * pitch)), w(static_cast<size_t>(channels * width)), before(static_cast<size_t>(channels * (width - 1)));
      for (auto& v : x) v = to_bf16(normal(rng));
      for (auto& v : w) v = to_bf16(0.3f * normal(rng));
      for (auto& v : before) v = to_bf16(normal(rng));
      std::vector<float> d_out(static_cast<size_t>(rows * channels)), d_after(static_cast<size_t>((width - 1) * channels)), d_w0(static_cast<size_t>(channels * width));
      for (auto& v : d_out) v = 0.01f * normal(rng);
      for (auto& v : d_after) v = 0.01f * normal(rng);
      for (auto& v : d_w0) v = 0.001f * normal(rng);
      const DeviceBuffer xd = upload(x), wd = upload(w), bd = upload(before), od = upload(d_out), ad = upload(d_after);
      std::vector<float> got[2][3];
      for (const bool window : {false, true}) {
        DeviceBuffer dx(static_cast<size_t>(rows * channels) * 4), dw = upload(d_w0), dh(static_cast<size_t>((width - 1) * channels) * 4);
        kernels::CausalConvBackward c;
        c.x = static_cast<const uint16_t*>(xd.data());
        c.x_pitch = pitch;
        c.weight = static_cast<const uint16_t*>(wd.data());
        c.before = carried ? static_cast<const uint16_t*>(bd.data()) : nullptr;
        c.d_out = static_cast<const float*>(od.data());
        c.d_after = carried ? static_cast<const float*>(ad.data()) : nullptr;
        c.d_x = static_cast<float*>(dx.data());
        c.d_weight = static_cast<float*>(dw.data());
        c.d_head = static_cast<float*>(dh.data());
        c.rows = rows, c.channels = channels, c.width = width;
        c.window = window;
        kernels::causal_conv_silu_backward_bf16(c);
        got[window][0] = download(dx, static_cast<size_t>(rows * channels));
        got[window][1] = download(dw, d_w0.size());
        got[window][2] = download(dh, static_cast<size_t>((width - 1) * channels));
      }
      size_t differ = 0, compared = 0;
      for (int k = 0; k < 3; ++k) {
        for (size_t i = 0; i < got[0][k].size(); ++i) differ += std::memcmp(&got[0][k][i], &got[1][k][i], 4) != 0;
        compared += got[0][k].size();
      }
      size_t moved = 0;  // (the weight's gradient was added to)
      for (size_t i = 0; i < d_w0.size(); ++i) moved += got[1][1][i] != d_w0[i];
      char text[200];
      std::snprintf(text, sizeof text, "conv: the weight's gradient over a window == a thread a tap, every output as bits (%zu of %zu differ, %zu of %zu weights moved) [%lld rows, %s carried]",
                    differ, compared, moved, d_w0.size(), static_cast<long long>(rows), carried ? "inputs" : "nothing");
      expect(differ == 0 && moved > 0, text);
    }
}

// The RMS norm's backward with the caller's scratch against the library's (the same values, other sums' order).
void norm_check() {
  std::mt19937 rng(5);
  std::normal_distribution<float> normal(0.0f, 1.0f);
  for (const auto& [rows, dim] : {std::pair<int64_t, int64_t>{1, 256}, {70, 256}, {3000, 256}, {129, 5120}}) {
    std::vector<float> x(static_cast<size_t>(rows * dim)), g(x.size()), w(static_cast<size_t>(dim)), dw0(w.size());
    for (auto& v : x) v = normal(rng);
    for (auto& v : g) v = 0.1f * normal(rng);
    for (auto& v : w) v = 0.2f * normal(rng);
    for (auto& v : dw0) v = 0.01f * normal(rng);
    const DeviceBuffer xd = upload(x), gd = upload(g), wd = upload(w);
    DeviceBuffer inv(static_cast<size_t>(rows) * 4), gx_a(x.size() * 4), gx_b(x.size() * 4);
    DeviceBuffer dw_a = upload(dw0), dw_b = upload(dw0);
    DeviceBuffer scratch(static_cast<size_t>(kernels::rms_norm_backward_scratch_floats(rows, dim)) * 4);
    kernels::row_inv_rms_f32(static_cast<const float*>(xd.data()), static_cast<float*>(inv.data()), 1e-6f, rows, dim);
    kernels::rms_norm_backward_f32(static_cast<const float*>(xd.data()), static_cast<const float*>(inv.data()), static_cast<const float*>(wd.data()),
                                   static_cast<const float*>(gd.data()), static_cast<float*>(gx_a.data()), static_cast<float*>(dw_a.data()), rows, dim, true);
    kernels::rms_norm_backward_f32(static_cast<const float*>(xd.data()), static_cast<const float*>(inv.data()), static_cast<const float*>(wd.data()),
                                   static_cast<const float*>(gd.data()), static_cast<float*>(gx_b.data()), static_cast<float*>(dw_b.data()), rows, dim, true,
                                   static_cast<float*>(scratch.data()));
    const double rx = rel_l2(download(gx_b, x.size()), download(gx_a, x.size())), rw = rel_l2(download(dw_b, w.size()), download(dw_a, w.size()));
    char text[160];
    std::snprintf(text, sizeof text, "norm: the caller-scratch RMS norm backward against the library's, %lld rows of %lld: grad_x rel-L2 %.1e, grad_weight %.1e",
                  static_cast<long long>(rows), static_cast<long long>(dim), rx, rw);
    expect(rx < 1e-5 && rw < 1e-5, text);
  }
}

// FNV-1a over the outputs' bytes
uint64_t digest_of(const Outputs& o) {
  uint64_t h = 1469598103934665603ull;
  for (const std::vector<float>* v : {&o.d_mixed, &o.d_z, &o.d_b, &o.d_a, &o.d_norm, &o.d_a_log, &o.d_dt_bias, &o.adjoint, &o.history}) {
    const auto* bytes = reinterpret_cast<const unsigned char*>(v->data());
    for (size_t i = 0; i < v->size() * sizeof(float); ++i) h = (h ^ bytes[i]) * 1099511628211ull;
  }
  return h;
}

void digest() {
  uint32_t seed = 101;
  for (const int vh : {12, 24})
    for (const int rows : {1, 17, 70, 257})
      for (const bool initial : {false, true}) {
        const Inputs in = make(rows, vh / 3, vh, initial, initial, seed++);
        std::printf("digest %d value heads, %d rows, initial %d: columns %016llx", vh, rows, initial ? 1 : 0,
                    static_cast<unsigned long long>(digest_of(run(in, false))));
        for (const int every : {1, 2, 4}) std::printf(", staged every %d %016llx", every, static_cast<unsigned long long>(digest_of(run(in, false, nullptr, 0, true, every))));
        std::printf("\n");
      }
}

void bench(int VH = 24) {
  const int R = 256, KH = VH / 3;
  const Inputs in = make(R, KH, VH, true, true, 11);
  double plain_ms = 0.0, columns_ms = 0.0;
  run(in, true, &plain_ms, 5);
  run(in, false, &columns_ms, 9);
  std::printf("a call of %d rows, %d key heads, %d value heads (the history included): plain %.3f ms, columns %.3f ms (%.1fx)\n", R, KH, VH, plain_ms, columns_ms,
              plain_ms / columns_ms);
  for (const int every : {1, 2, 4}) {
    double unstaged_ms = 0.0, staged_ms = 0.0;
    for (int round = 0; round < 2; ++round) {
      run(in, false, &unstaged_ms, 9, false, every);
      run(in, false, &staged_ms, 9, true, every);
      std::printf("  history every %d, round %d: columns %.3f ms, staged %.3f ms\n", every, round + 1, unstaged_ms, staged_ms);
    }
  }
}

}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc > 1 && std::string(argv[1]) == "bench") {
      bench(argc > 2 ? std::atoi(argv[2]) : 24);
      return 0;
    }
    if (argc > 1 && std::string(argv[1]) == "digest") {
      digest();
      return 0;
    }
    if (argc > 3 && std::string(argv[1]) == "one") {  // one <staged 0|1> <every>: one form timed (with FRT_TRAIN_LM_DELTA_TIMING=1, its kernels)
      const Inputs in = make(256, 8, 24, true, true, 11);
      double ms = 0.0;
      run(in, false, &ms, 21, std::atoi(argv[2]) != 0, std::atoi(argv[3]));
      std::printf("a call of 256 rows, staged %s, history every %s: %.3f ms\n", argv[2], argv[3], ms);
      return 0;
    }
    uint32_t seed = 1;
    for (const int rows : {1, 5, 70, 257})
      for (const bool initial : {false, true}) check(rows, initial, initial, seed++);
    check(70, true, false, seed++);
    check(70, false, true, seed++);
    for (const int rows : {1, 5, 8, 17, 70, 256, 257})
      for (const bool initial : {false, true}) staged_check(rows, initial, initial, seed++);
    staged_check(70, true, false, seed++);
    staged_check(70, false, true, seed++);
    conv_check();
    norm_check();
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 2;
  }
  std::printf(failures ? "%d FAILED\n" : "all ok\n", failures);
  return failures ? 1 : 0;
}
