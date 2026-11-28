// The Gated DeltaNet token mixer (kernels/gated_delta.cu): the causal convolution with carried inputs and the gated
// delta rule with its gated norm, against an fp64 reference, and the properties the kernels claim.
//   test_gated_delta            the checks
// Accuracy: outputs (bf16) and the state (fp32) against the rule in fp64 with the same rounding points.
// Bit-level checks (outputs as bf16 codes, the state and the carried inputs as their bits):
//   cut      a session's rows in one call == the same rows cut into several calls
//   batch    a session alone == the session among others
//   commit   a call that commits its first c rows leaves the state of a call on those c rows alone, gives the outputs
//            of the full call, and the remaining rows given again from that state get the same outputs; commit 0
//            leaves the state's bits as they were
// Controls: the reference without the state's decay, and the reference with the keys' norm left out, must miss the
// accuracy bound; state entries of slots no session uses hold NaN before and after.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include <cuda_runtime_api.h>

#include "kernels/kernels.h"

namespace {

constexpr int kD = 128, kKeyHeads = 16, kValueHeads = 48, kWidth = 4;
constexpr int kKeyDim = kKeyHeads * kD, kValueDim = kValueHeads * kD, kChannels = 2 * kKeyDim + kValueDim;
constexpr int kSlots = 6, kStageRows = 6;
constexpr float kEps = 1e-6f;
int failures = 0;

uint16_t to_bf16(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  if ((u & 0x7fffffffu) > 0x7f800000u) return 0x7fc0;
  u += 0x7fffu + ((u >> 16) & 1u);
  return static_cast<uint16_t>(u >> 16);
}
float from_bf16(uint16_t b) {
  const uint32_t u = static_cast<uint32_t>(b) << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}
double rounded(double x) { return from_bf16(to_bf16(static_cast<float>(x))); }

void check(cudaError_t e, const char* what) {
  if (e != cudaSuccess) {
    std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e));
    std::exit(2);
  }
}

template <typename T>
struct Device {
  T* p = nullptr;
  size_t n = 0;
  explicit Device(const std::vector<T>& host) : n(host.size()) {
    void* raw = nullptr;
    check(cudaMalloc(&raw, std::max<size_t>(n, 1) * sizeof(T)), "cudaMalloc");
    p = static_cast<T*>(raw);
    check(cudaMemcpy(p, host.data(), n * sizeof(T), cudaMemcpyHostToDevice), "upload");
  }
  Device(const Device&) = delete;
  Device& operator=(const Device&) = delete;
  ~Device() { cudaFree(p); }
  std::vector<T> download() const {
    std::vector<T> host(n);
    check(cudaMemcpy(host.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost), "download");
    return host;
  }
};

std::string fmt(double x) {
  char buf[32];
  std::snprintf(buf, sizeof buf, "%.3g", x);
  return buf;
}

void report(bool ok, const std::string& text) {
  std::printf("%s  %s\n", ok ? "ok  " : "FAIL", text.c_str());
  if (!ok) ++failures;
}

struct Params {
  std::vector<uint16_t> conv_weight;  // [channels, width]
  std::vector<float> a_log, dt_bias;  // [value heads]
  std::vector<uint16_t> norm_weight;  // [128]
};

// A session's rows of one call.
struct Rows {
  int slot = 0, rows = 0, commit = 0;
  std::vector<uint16_t> x;            // [rows, channels]: the convolution's input, or the rule's q, k, v
  std::vector<uint16_t> a, b, z;      // [rows, value heads], [rows, value heads], [rows, value dim]
};

Rows slice(const Rows& r, int from, int to, int commit) {
  Rows s;
  s.slot = r.slot;
  s.rows = to - from;
  s.commit = commit;
  s.x.assign(r.x.begin() + static_cast<size_t>(from) * kChannels, r.x.begin() + static_cast<size_t>(to) * kChannels);
  s.a.assign(r.a.begin() + static_cast<size_t>(from) * kValueHeads, r.a.begin() + static_cast<size_t>(to) * kValueHeads);
  s.b.assign(r.b.begin() + static_cast<size_t>(from) * kValueHeads, r.b.begin() + static_cast<size_t>(to) * kValueHeads);
  s.z.assign(r.z.begin() + static_cast<size_t>(from) * kValueDim, r.z.begin() + static_cast<size_t>(to) * kValueDim);
  return s;
}

struct Packed {
  std::vector<uint16_t> x, a, b, z;
  std::vector<int32_t> slot, row_session, row_begin, commit;
  int rows = 0;
};

Packed pack(const std::vector<Rows>& sessions) {
  Packed p;
  p.row_begin.push_back(0);
  for (size_t s = 0; s < sessions.size(); ++s) {
    const Rows& r = sessions[s];
    p.x.insert(p.x.end(), r.x.begin(), r.x.end());
    p.a.insert(p.a.end(), r.a.begin(), r.a.end());
    p.b.insert(p.b.end(), r.b.begin(), r.b.end());
    p.z.insert(p.z.end(), r.z.begin(), r.z.end());
    p.slot.push_back(r.slot);
    p.commit.push_back(r.commit);
    for (int t = 0; t < r.rows; ++t) p.row_session.push_back(static_cast<int32_t>(s));
    p.rows += r.rows;
    p.row_begin.push_back(p.rows);
  }
  return p;
}

// With `stacked` set the kernels get their inputs the way the model hands them: x | z | b | a side by side in one array,
// each read by its row pitch.
bool stacked = false;
int column_parts = 0;               // the rule kernel's blocks a head (0: its own choice)
int value_heads = 0, key_heads = 0;  // other heads than the model's for a launch (the timing of a share's)
std::vector<uint16_t> side_by_side(const Packed& p) {
  const size_t wide = static_cast<size_t>(kChannels) + kValueDim + 2 * kValueHeads, rows = static_cast<size_t>(p.rows);
  std::vector<uint16_t> all(rows * wide);
  for (size_t r = 0; r < rows; ++r) {
    std::copy(p.x.begin() + r * kChannels, p.x.begin() + (r + 1) * kChannels, all.begin() + r * wide);
    std::copy(p.z.begin() + r * kValueDim, p.z.begin() + (r + 1) * kValueDim, all.begin() + r * wide + kChannels);
    std::copy(p.b.begin() + r * kValueHeads, p.b.begin() + (r + 1) * kValueHeads, all.begin() + r * wide + kChannels + kValueDim);
    std::copy(p.a.begin() + r * kValueHeads, p.a.begin() + (r + 1) * kValueHeads, all.begin() + r * wide + kChannels + kValueDim + kValueHeads);
  }
  return all;
}
constexpr int64_t kWide = static_cast<int64_t>(kChannels) + kValueDim + 2 * kValueHeads;

// The convolution on the device: outputs per session, `carried` updated in place.
// With `staged` ([slots, kStageRows, channels]): the rows after the committed ones are staged, and the first `kept`
// staged rows of every session precede the call's rows.
std::vector<std::vector<uint16_t>> run_conv(const Params& pm, const std::vector<Rows>& sessions, std::vector<uint16_t>& carried,
                                            std::vector<uint16_t>* staged = nullptr, int kept = 0) {
  const Packed p = pack(sessions);
  Device<uint16_t> x(p.x), weight(pm.conv_weight), carry(carried), out(std::vector<uint16_t>(p.x.size(), 0x7fc0));
  Device<int32_t> slot(p.slot), row_session(p.row_session), row_begin(p.row_begin), commit(p.commit);
  Device<uint16_t> wide(stacked ? side_by_side(p) : std::vector<uint16_t>(1, 0));
  if (staged == nullptr && !stacked) {
    flashrt_train::kernels::causal_conv_silu_bf16(x.p, weight.p, carry.p, slot.p, row_session.p, row_begin.p, commit.p, out.p,
                                                  static_cast<int64_t>(sessions.size()), p.rows, kChannels, kWidth);
  } else if (staged == nullptr) {
    flashrt_train::kernels::CausalConv c;
    c.x = wide.p; c.x_pitch = kWide; c.weight = weight.p; c.carried = carry.p; c.slot = slot.p; c.row_session = row_session.p;
    c.row_begin = row_begin.p; c.commit = commit.p; c.out = out.p; c.sessions = static_cast<int64_t>(sessions.size()); c.rows = p.rows;
    c.channels = kChannels; c.width = kWidth;
    flashrt_train::kernels::causal_conv_silu_bf16(c);
  } else {
    Device<uint16_t> st(*staged);
    Device<int32_t> apply(std::vector<int32_t>(sessions.size(), kept));
    flashrt_train::kernels::CausalConv c;
    c.x = x.p; c.weight = weight.p; c.carried = carry.p; c.slot = slot.p; c.row_session = row_session.p; c.row_begin = row_begin.p;
    c.commit = commit.p; c.out = out.p; c.sessions = static_cast<int64_t>(sessions.size()); c.rows = p.rows; c.channels = kChannels;
    c.width = kWidth; c.staged = st.p; c.apply = apply.p; c.stage_rows = kStageRows;
    if (stacked) {
      c.x = wide.p;
      c.x_pitch = kWide;
    }
    flashrt_train::kernels::causal_conv_silu_bf16(c);
    check(cudaDeviceSynchronize(), "conv");
    *staged = st.download();
  }
  check(cudaDeviceSynchronize(), "conv");
  carried = carry.download();
  const std::vector<uint16_t> all = out.download();
  std::vector<std::vector<uint16_t>> result;
  for (size_t s = 0; s < sessions.size(); ++s)
    result.emplace_back(all.begin() + static_cast<size_t>(p.row_begin[s]) * kChannels, all.begin() + static_cast<size_t>(p.row_begin[s + 1]) * kChannels);
  return result;
}

// `plain`: the rule one element at a time (the default kernel's reference). `ms`: the median time of a launch, over
// launches that go on from each other's state (the outputs and the state returned are then not one call's).
std::vector<std::vector<uint16_t>> run_scan(const Params& pm, const std::vector<Rows>& sessions, std::vector<float>& state, bool plain = false,
                                            float* ms = nullptr, std::vector<float>* stage = nullptr, int kept = 0) {
  const Packed p = pack(sessions);
  Device<uint16_t> qkv(p.x), a(p.a), b(p.b), z(p.z), norm(pm.norm_weight), out(std::vector<uint16_t>(p.z.size(), 0x7fc0));
  Device<float> a_log(pm.a_log), dt_bias(pm.dt_bias), st(state);
  Device<int32_t> slot(p.slot), row_begin(p.row_begin), commit(p.commit);
  flashrt_train::kernels::GatedDeltaScan g;
  g.qkv = qkv.p; g.a = a.p; g.b = b.p; g.z = z.p; g.a_log = a_log.p; g.dt_bias = dt_bias.p; g.norm_weight = norm.p;
  g.state = st.p; g.slot = slot.p; g.row_begin = row_begin.p; g.commit = commit.p; g.out = out.p;
  g.sessions = static_cast<int64_t>(sessions.size()); g.key_heads = kKeyHeads; g.value_heads = kValueHeads; g.norm_eps = kEps;
  g.plain = plain;
  g.rows = p.rows;
  g.column_parts = column_parts;
  if (value_heads > 0) {  // (the rows' own arrays are wider than such a launch reads)
    g.value_heads = value_heads;
    g.key_heads = key_heads;
  }
  Device<uint16_t> wide(stacked ? side_by_side(p) : std::vector<uint16_t>(1, 0));
  if (stacked) {  // qkv is the convolution's output, an array of its own; z, b and a are columns of the wide one
    g.z = wide.p + kChannels; g.b = wide.p + kChannels + kValueDim; g.a = wide.p + kChannels + kValueDim + kValueHeads;
    g.z_pitch = kWide; g.gate_pitch = kWide;
  }
  Device<float> stage_dev(stage != nullptr ? *stage : std::vector<float>(1, 0.0f));
  Device<int32_t> apply(std::vector<int32_t>(sessions.size(), kept));
  if (stage != nullptr) {
    g.stage = stage_dev.p;
    g.apply = apply.p;
    g.stage_rows = kStageRows;
  }
  flashrt_train::kernels::gated_delta_scan_bf16(g);
  check(cudaDeviceSynchronize(), "scan");
  if (stage != nullptr) *stage = stage_dev.download();
  if (ms != nullptr) {
    cudaEvent_t e0 = nullptr, e1 = nullptr;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    std::vector<float> times(31);
    for (float& t : times) {
      cudaEventRecord(e0);
      flashrt_train::kernels::gated_delta_scan_bf16(g);
      cudaEventRecord(e1);
      cudaEventSynchronize(e1);
      cudaEventElapsedTime(&t, e0, e1);
    }
    std::sort(times.begin(), times.end());
    *ms = times[times.size() / 2];
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
  }
  state = st.download();
  const std::vector<uint16_t> all = out.download();
  std::vector<std::vector<uint16_t>> result;
  for (size_t s = 0; s < sessions.size(); ++s)
    result.emplace_back(all.begin() + static_cast<size_t>(p.row_begin[s]) * kValueDim, all.begin() + static_cast<size_t>(p.row_begin[s + 1]) * kValueDim);
  return result;
}

// ---- references in fp64 ----
double silu(double x) { return x / (1.0 + std::exp(-x)); }

// carried: the session's [channels, width - 1] entry, updated to the state after `commit` rows.
std::vector<uint16_t> conv_reference(const Params& pm, const Rows& r, uint16_t* carried) {
  std::vector<uint16_t> out(r.x.size());
  for (int c = 0; c < kChannels; ++c) {
    for (int t = 0; t < r.rows; ++t) {
      double acc = 0.0;
      for (int j = 0; j < kWidth; ++j) {
        const int at = t - (kWidth - 1) + j;
        const double v = at >= 0 ? from_bf16(r.x[static_cast<size_t>(at) * kChannels + c]) : from_bf16(carried[c * (kWidth - 1) + kWidth - 1 + at]);
        acc += static_cast<double>(from_bf16(pm.conv_weight[static_cast<size_t>(c) * kWidth + j])) * v;
      }
      out[static_cast<size_t>(t) * kChannels + c] = to_bf16(static_cast<float>(silu(rounded(acc))));
    }
    uint16_t next[kWidth - 1];
    for (int j = 0; j < kWidth - 1; ++j) {
      const int at = r.commit - (kWidth - 1) + j;
      next[j] = at >= 0 ? r.x[static_cast<size_t>(at) * kChannels + c] : carried[c * (kWidth - 1) + kWidth - 1 + at];
    }
    if (r.commit > 0) std::copy(next, next + kWidth - 1, carried + c * (kWidth - 1));
  }
  return out;
}

// state: the session's [value heads, 128, 128] entry in fp64, updated to the state after `commit` rows.
// decay / key_norm: the two controls switch a term off.
std::vector<uint16_t> scan_reference(const Params& pm, const Rows& r, std::vector<double>& state, bool decay = true, bool key_norm = true) {
  std::vector<uint16_t> out(r.z.size());
  const int ratio = kValueHeads / kKeyHeads;
  for (int h = 0; h < kValueHeads; ++h) {
    std::vector<double> S(state.begin() + static_cast<size_t>(h) * kD * kD, state.begin() + static_cast<size_t>(h + 1) * kD * kD);
    const int kh = h / ratio;
    for (int t = 0; t < r.rows; ++t) {
      const uint16_t* x = r.x.data() + static_cast<size_t>(t) * kChannels;
      double q[kD], k[kD], nq = 0.0, nk = 0.0;
      for (int i = 0; i < kD; ++i) {
        q[i] = from_bf16(x[kh * kD + i]);
        k[i] = from_bf16(x[kKeyDim + kh * kD + i]);
        nq += rounded(q[i] * q[i]);
        nk += rounded(k[i] * k[i]);
      }
      const double inv_q = rounded(1.0 / std::sqrt(rounded(rounded(nq) + 1e-6))), inv_k = rounded(1.0 / std::sqrt(rounded(rounded(nk) + 1e-6)));
      for (int i = 0; i < kD; ++i) {
        q[i] = rounded(q[i] * inv_q) / std::sqrt(static_cast<double>(kD));
        if (key_norm) k[i] = rounded(k[i] * inv_k);
      }
      const double beta = rounded(1.0 / (1.0 + std::exp(-static_cast<double>(from_bf16(r.b[static_cast<size_t>(t) * kValueHeads + h])))));
      const double pre = static_cast<double>(from_bf16(r.a[static_cast<size_t>(t) * kValueHeads + h])) + pm.dt_bias[h];
      const double e = decay ? std::exp(-std::exp(static_cast<double>(pm.a_log[h])) * (pre > 20.0 ? pre : std::log1p(std::exp(pre)))) : 1.0;
      double c[kD], mean = 0.0;
      for (int v = 0; v < kD; ++v) {
        double memory = 0.0;
        for (int i = 0; i < kD; ++i) {
          S[i * kD + v] *= e;
          memory += S[i * kD + v] * k[i];
        }
        const double delta = (from_bf16(x[2 * kKeyDim + h * kD + v]) - memory) * beta;
        double o = 0.0;
        for (int i = 0; i < kD; ++i) {
          S[i * kD + v] += k[i] * delta;
          o += S[i * kD + v] * q[i];
        }
        c[v] = rounded(o);
        mean += c[v] * c[v];
      }
      const double inv = 1.0 / std::sqrt(mean / kD + kEps);
      for (int v = 0; v < kD; ++v) {
        const double n = rounded(c[v] * inv);
        const double gated = rounded(from_bf16(pm.norm_weight[v]) * n) * silu(from_bf16(r.z[static_cast<size_t>(t) * kValueDim + h * kD + v]));
        out[static_cast<size_t>(t) * kValueDim + h * kD + v] = to_bf16(static_cast<float>(gated));
      }
      if (t + 1 == r.commit) std::copy(S.begin(), S.end(), state.begin() + static_cast<size_t>(h) * kD * kD);
    }
  }
  return out;
}

double rel_l2(const std::vector<uint16_t>& got, const std::vector<uint16_t>& want) {
  double num = 0.0, den = 0.0;
  for (size_t i = 0; i < got.size(); ++i) {
    const double g = from_bf16(got[i]), w = from_bf16(want[i]);
    num += (g - w) * (g - w);
    den += w * w;
  }
  return std::sqrt(num / std::max(den, 1e-300));
}

template <typename T>
size_t differing(const std::vector<T>& a, const std::vector<T>& b) {
  if (a.size() != b.size()) return std::max(a.size(), b.size());
  size_t n = 0;
  for (size_t i = 0; i < a.size(); ++i) n += std::memcmp(&a[i], &b[i], sizeof(T)) != 0;
  return n;
}

Rows random_rows(int slot, int rows, std::mt19937& rng) {
  std::normal_distribution<float> normal(0.0f, 1.0f);
  Rows r;
  r.slot = slot;
  r.rows = rows;
  r.commit = rows;
  r.x.resize(static_cast<size_t>(rows) * kChannels);
  r.a.resize(static_cast<size_t>(rows) * kValueHeads);
  r.b.resize(r.a.size());
  r.z.resize(static_cast<size_t>(rows) * kValueDim);
  for (auto& v : r.x) v = to_bf16(normal(rng));
  for (auto& v : r.a) v = to_bf16(2.0f * normal(rng));
  for (auto& v : r.b) v = to_bf16(2.0f * normal(rng));
  for (auto& v : r.z) v = to_bf16(normal(rng));
  return r;
}

std::vector<float> slot_of(const std::vector<float>& state, int slot) {
  const size_t n = static_cast<size_t>(kValueHeads) * kD * kD;
  return std::vector<float>(state.begin() + slot * n, state.begin() + (slot + 1) * n);
}
std::vector<uint16_t> carry_of(const std::vector<uint16_t>& carried, int slot) {
  const size_t n = static_cast<size_t>(kChannels) * (kWidth - 1);
  return std::vector<uint16_t>(carried.begin() + slot * n, carried.begin() + (slot + 1) * n);
}

}  // namespace

int main() {
  std::mt19937 rng(20261119);
  std::normal_distribution<float> normal(0.0f, 1.0f);
  std::uniform_real_distribution<float> uniform(0.0f, 1.0f);
  Params pm;
  pm.conv_weight.resize(static_cast<size_t>(kChannels) * kWidth);
  for (auto& v : pm.conv_weight) v = to_bf16(0.5f * normal(rng));
  pm.a_log.resize(kValueHeads);
  pm.dt_bias.resize(kValueHeads);
  for (int h = 0; h < kValueHeads; ++h) {
    pm.a_log[h] = std::log(0.01f + 4.0f * uniform(rng));
    pm.dt_bias[h] = normal(rng);
  }
  pm.norm_weight.resize(kD);
  for (auto& v : pm.norm_weight) v = to_bf16(1.0f + 0.2f * normal(rng));

  const size_t slot_state = static_cast<size_t>(kValueHeads) * kD * kD;
  const size_t slot_carry = static_cast<size_t>(kChannels) * (kWidth - 1);
  // slots 0..3 are used; 4 and 5 hold NaN throughout
  auto fresh_state = [&](bool random) {
    std::vector<float> s(kSlots * slot_state, std::nanf(""));
    std::mt19937 local(7);
    for (size_t i = 0; i < 4 * slot_state; ++i) s[i] = random ? 0.05f * normal(local) : 0.0f;
    return s;
  };
  auto fresh_carry = [&](bool random) {
    std::vector<uint16_t> c(kSlots * slot_carry, 0x7fc0);
    std::mt19937 local(11);
    for (size_t i = 0; i < 4 * slot_carry; ++i) c[i] = random ? to_bf16(normal(local)) : 0;
    return c;
  };
  auto nan_slots_intact = [&](const std::vector<float>& s) {
    for (size_t i = 4 * slot_state; i < s.size(); ++i)
      if (!std::isnan(s[i])) return false;
    return true;
  };

  const std::vector<Rows> batch = {random_rows(2, 1, rng), random_rows(0, 4, rng), random_rows(3, 37, rng), random_rows(1, 150, rng)};

  // ---- the convolution ----
  {
    std::vector<uint16_t> carried = fresh_carry(true);
    const std::vector<uint16_t> before = carried;
    const auto got = run_conv(pm, batch, carried);
    {  // the inputs as columns of a wider array: the batch (rows kernel), a session of a few rows (one-pass kernel), staged rows
      std::vector<uint16_t> again = before, few = before, few_own = before;
      std::vector<uint16_t> staged(static_cast<size_t>(kSlots) * kStageRows * kChannels, 0x7fc0), staged_own = staged;
      stacked = true;
      const auto wide = run_conv(pm, batch, again);
      const auto some = run_conv(pm, {slice(batch[3], 0, 5, 2)}, few);
      const auto kept = run_conv(pm, {slice(batch[3], 3, 9, 4)}, few, &staged, 0);
      stacked = false;
      const auto some_own = run_conv(pm, {slice(batch[3], 0, 5, 2)}, few_own);
      const auto kept_own = run_conv(pm, {slice(batch[3], 3, 9, 4)}, few_own, &staged_own, 0);
      size_t sd = differing(again, carried) + differing(some[0], some_own[0]) + differing(kept[0], kept_own[0]) + differing(few, few_own);
      for (size_t i = 0; i < batch.size(); ++i) sd += differing(wide[i], got[i]);
      report(sd == 0, "conv inputs side by side in a wider array == in their own (" + std::to_string(sd) + " codes differ)");
    }
    double worst = 0.0;
    size_t carry_diff = 0;
    for (size_t s = 0; s < batch.size(); ++s) {
      std::vector<uint16_t> ref_carry = carry_of(before, batch[s].slot);
      const auto want = conv_reference(pm, batch[s], ref_carry.data());
      worst = std::max(worst, rel_l2(got[s], want));
      carry_diff += differing(carry_of(carried, batch[s].slot), ref_carry);
    }
    report(worst < 1e-2, "conv accuracy: worst rel-L2 of a session against fp64 " + fmt(worst) + " (bound 1e-2)");
    report(carry_diff == 0, "conv carried inputs after the call == the reference's (" + std::to_string(carry_diff) + " codes differ)");

    size_t cut_diff = 0, batch_diff = 0;
    for (size_t s = 0; s < batch.size(); ++s) {
      const Rows& r = batch[s];
      // alone
      std::vector<uint16_t> alone = before;
      const auto single = run_conv(pm, {r}, alone);
      batch_diff += differing(single[0], got[s]) + differing(carry_of(alone, r.slot), carry_of(carried, r.slot));
      // cut into pieces of 1, 2, 3, ... rows
      std::vector<uint16_t> pieces_carry = before, joined;
      for (int from = 0, size = 1; from < r.rows; from += size, ++size) {
        const int to = std::min(r.rows, from + size);
        const auto part = run_conv(pm, {slice(r, from, to, to - from)}, pieces_carry);
        joined.insert(joined.end(), part[0].begin(), part[0].end());
      }
      cut_diff += differing(joined, got[s]) + differing(carry_of(pieces_carry, r.slot), carry_of(carried, r.slot));
    }
    report(batch_diff == 0, "conv batch: alone == in the batch (" + std::to_string(batch_diff) + " codes differ)");
    report(cut_diff == 0, "conv cut: one call == the rows in pieces (" + std::to_string(cut_diff) + " codes differ)");

    // commit: 150 rows, commit 2 (fewer than the carried width), then the rest from there
    const Rows& r = batch[3];
    std::vector<uint16_t> c1 = before, c2 = before;
    const auto full = run_conv(pm, {slice(r, 0, r.rows, 2)}, c1);
    run_conv(pm, {slice(r, 0, 2, 2)}, c2);
    size_t d = differing(carry_of(c1, r.slot), carry_of(c2, r.slot)) + differing(full[0], got[3]);
    const auto rest = run_conv(pm, {slice(r, 2, r.rows, r.rows - 2)}, c1);
    d += differing(rest[0], std::vector<uint16_t>(got[3].begin() + 2 * kChannels, got[3].end()));
    std::vector<uint16_t> c0 = before;
    run_conv(pm, {slice(r, 0, r.rows, 0)}, c0);
    d += differing(c0, before);
    report(d == 0, "conv commit: partial commit, the rest from it, commit 0 (" + std::to_string(d) + " codes differ)");
  }

  // ---- rows kept without being given again ----
  {
    const Rows& r = batch[3];
    size_t d = 0;
    // the convolution: 5 rows of which 1 is committed; 2 of the others kept; the next calls go on from there
    {
      std::vector<uint16_t> direct = fresh_carry(true), carried = direct, staged(static_cast<size_t>(kSlots) * kStageRows * kChannels, 0x7fc0);
      const auto want = run_conv(pm, {slice(r, 0, 12, 12)}, direct);
      const auto first = run_conv(pm, {slice(r, 0, 5, 1)}, carried, &staged, 0);
      const auto second = run_conv(pm, {slice(r, 3, 9, 4)}, carried, &staged, 2);
      const auto third = run_conv(pm, {slice(r, 7, 12, 5)}, carried, &staged, 0);
      d += differing(first[0], std::vector<uint16_t>(want[0].begin(), want[0].begin() + 5 * kChannels));
      d += differing(second[0], std::vector<uint16_t>(want[0].begin() + 3 * kChannels, want[0].begin() + 9 * kChannels));
      d += differing(third[0], std::vector<uint16_t>(want[0].begin() + 7 * kChannels, want[0].begin() + 12 * kChannels));
      d += differing(carry_of(carried, r.slot), carry_of(direct, r.slot));
      // three kept, then a call that commits one row: fewer rows than the carried width on both sides
      std::vector<uint16_t> direct2 = fresh_carry(true), carried2 = direct2;
      run_conv(pm, {slice(r, 0, 5, 5)}, direct2);
      run_conv(pm, {slice(r, 0, 4, 1)}, carried2, &staged, 0);
      const auto next = run_conv(pm, {slice(r, 4, 6, 1)}, carried2, &staged, 3);
      d += differing(next[0], std::vector<uint16_t>(want[0].begin() + 4 * kChannels, want[0].begin() + 6 * kChannels));
      d += differing(carry_of(carried2, r.slot), carry_of(direct2, r.slot));
    }
    report(d == 0, "conv kept: staged rows applied == the rows given again (" + std::to_string(d) + " codes differ)");
    // the rule, the kernel and the plain one
    size_t e = 0;
    for (int variant = 0; variant < 5; ++variant) {  // the kernel by its own choice, the plain one, the kernel's columns over 2, 4, 8 blocks
      const bool plain = variant == 1;
      column_parts = variant >= 2 ? 1 << (variant - 1) : 0;
      setenv("FRT_TRAIN_LM_SCAN_AHEAD", variant == 2 ? "32" : variant == 3 ? "16" : "4", 1);
      setenv("FRT_TRAIN_LM_SCAN_COLUMN", variant == 2 ? "4" : "8", 1);
      std::vector<float> direct = fresh_state(true), state = direct, stage(static_cast<size_t>(flashrt_train::kernels::gated_delta_stage_floats(kSlots, kStageRows, kValueHeads)), NAN);
      const auto want = run_scan(pm, {slice(r, 0, 12, 12)}, direct, plain);
      const auto first = run_scan(pm, {slice(r, 0, 5, 1)}, state, plain, nullptr, &stage, 0);
      const auto second = run_scan(pm, {slice(r, 3, 9, 4)}, state, plain, nullptr, &stage, 2);
      const auto third = run_scan(pm, {slice(r, 7, 12, 5)}, state, plain, nullptr, &stage, 0);
      e += differing(first[0], std::vector<uint16_t>(want[0].begin(), want[0].begin() + 5 * kValueDim));
      e += differing(second[0], std::vector<uint16_t>(want[0].begin() + 3 * kValueDim, want[0].begin() + 9 * kValueDim));
      e += differing(third[0], std::vector<uint16_t>(want[0].begin() + 7 * kValueDim, want[0].begin() + 12 * kValueDim));
      e += differing(slot_of(state, r.slot), slot_of(direct, r.slot));
      // kept rows and no committed row after them: the state is still the one after the kept rows
      std::vector<float> direct2 = fresh_state(true), state2 = direct2;
      run_scan(pm, {slice(r, 0, 4, 4)}, direct2, plain);
      run_scan(pm, {slice(r, 0, 4, 1)}, state2, plain, nullptr, &stage, 0);
      const auto verify = run_scan(pm, {slice(r, 4, 6, 0)}, state2, plain, nullptr, &stage, 3);
      e += differing(verify[0], std::vector<uint16_t>(want[0].begin() + 4 * kValueDim, want[0].begin() + 6 * kValueDim));
      e += differing(slot_of(state2, r.slot), slot_of(direct2, r.slot));
      // more kept rows than the kernel prepares together
      std::vector<float> state3 = fresh_state(true);
      run_scan(pm, {slice(r, 0, 7, 1)}, state3, plain, nullptr, &stage, 0);
      const auto many = run_scan(pm, {slice(r, 6, 12, 6)}, state3, plain, nullptr, &stage, 5);
      e += differing(many[0], std::vector<uint16_t>(want[0].begin() + 6 * kValueDim, want[0].begin() + 12 * kValueDim));
      e += differing(slot_of(state3, r.slot), slot_of(direct, r.slot));
    }
    column_parts = 0;
    unsetenv("FRT_TRAIN_LM_SCAN_AHEAD");
    unsetenv("FRT_TRAIN_LM_SCAN_COLUMN");
    report(e == 0, "rule kept: staged rows applied == the rows given again, the kernel (its columns over 1, 2, 4, 8 blocks) and the plain one (" +
                       std::to_string(e) + " codes or state words differ)");
  }

  // ---- the rule ----
  {
    std::vector<float> state = fresh_state(true);
    const std::vector<float> before = state;
    const auto got = run_scan(pm, batch, state);
    double worst = 0.0, worst_state = 0.0, no_decay = 0.0, no_key_norm = 0.0;
    for (size_t s = 0; s < batch.size(); ++s) {
      const std::vector<float> start = slot_of(before, batch[s].slot);
      std::vector<double> ref_state(start.begin(), start.end()), control(start.begin(), start.end()), control2(start.begin(), start.end());
      const auto want = scan_reference(pm, batch[s], ref_state);
      worst = std::max(worst, rel_l2(got[s], want));
      const std::vector<float> end = slot_of(state, batch[s].slot);
      double num = 0.0, den = 0.0;
      for (size_t i = 0; i < end.size(); ++i) {
        num += (end[i] - ref_state[i]) * (end[i] - ref_state[i]);
        den += ref_state[i] * ref_state[i];
      }
      worst_state = std::max(worst_state, std::sqrt(num / den));
      if (batch[s].rows >= 4) {
        no_decay = std::max(no_decay, rel_l2(got[s], scan_reference(pm, batch[s], control, false, true)));
        no_key_norm = std::max(no_key_norm, rel_l2(got[s], scan_reference(pm, batch[s], control2, true, false)));
      }
    }
    report(worst < 1e-2, "rule accuracy: worst rel-L2 of a session's outputs against fp64 " + fmt(worst) + " (bound 1e-2)");
    report(worst_state < 1e-4, "rule state: worst rel-L2 of a session's state against fp64 " + fmt(worst_state) + " (bound 1e-4)");
    report(no_decay > 1e-2, "control, reference without the decay: rel-L2 " + fmt(no_decay) + " (must exceed 1e-2)");
    report(no_key_norm > 1e-2, "control, reference without the keys' norm: rel-L2 " + fmt(no_key_norm) + " (must exceed 1e-2)");
    report(nan_slots_intact(state), "state of unused slots still NaN");

    size_t cut_diff = 0, batch_diff = 0;
    for (size_t s = 0; s < batch.size(); ++s) {
      const Rows& r = batch[s];
      std::vector<float> alone = before;
      const auto single = run_scan(pm, {r}, alone);
      batch_diff += differing(single[0], got[s]) + differing(slot_of(alone, r.slot), slot_of(state, r.slot));
      std::vector<float> pieces = before;
      std::vector<uint16_t> joined;
      for (int from = 0, size = 1; from < r.rows; from += size, ++size) {
        const int to = std::min(r.rows, from + size);
        const auto part = run_scan(pm, {slice(r, from, to, to - from)}, pieces);
        joined.insert(joined.end(), part[0].begin(), part[0].end());
      }
      cut_diff += differing(joined, got[s]) + differing(slot_of(pieces, r.slot), slot_of(state, r.slot));
    }
    report(batch_diff == 0, "rule batch: alone == in the batch (" + std::to_string(batch_diff) + " codes or state words differ)");
    report(cut_diff == 0, "rule cut: one call == the rows in pieces (" + std::to_string(cut_diff) + " codes or state words differ)");

    // commit: a verify step of 4 rows that commits nothing, then 3 of them accepted and given again with 2 new rows
    const Rows& r = batch[2];
    std::vector<float> s0 = before;
    const auto verify = run_scan(pm, {slice(r, 0, 4, 0)}, s0);
    size_t d = differing(s0, before);
    const auto next = run_scan(pm, {slice(r, 0, 5, 3)}, s0);
    std::vector<float> s1 = before;
    run_scan(pm, {slice(r, 0, 3, 3)}, s1);
    d += differing(slot_of(s0, r.slot), slot_of(s1, r.slot));
    d += differing(verify[0], std::vector<uint16_t>(got[2].begin(), got[2].begin() + 4 * kValueDim));
    d += differing(next[0], std::vector<uint16_t>(got[2].begin(), got[2].begin() + 5 * kValueDim));
    const auto rest = run_scan(pm, {slice(r, 3, r.rows, r.rows - 3)}, s0);
    d += differing(rest[0], std::vector<uint16_t>(got[2].begin() + 3 * kValueDim, got[2].end()));
    d += differing(slot_of(s0, r.slot), slot_of(state, r.slot));
    report(d == 0, "rule commit: verify without commit, accepted rows given again, the rest (" + std::to_string(d) + " codes or state words differ)");

    // the kernel against the rule written one element at a time: the batch, and a verify step that keeps one row
    std::vector<float> plain_state = before;
    const auto plain = run_scan(pm, batch, plain_state, true);
    size_t pd = differing(plain_state, state);
    for (size_t i = 0; i < batch.size(); ++i) pd += differing(plain[i], got[i]);
    std::vector<float> f1 = before, p1 = before;
    const auto fast_verify = run_scan(pm, {slice(r, 0, 5, 1)}, f1), plain_verify = run_scan(pm, {slice(r, 0, 5, 1)}, p1, true);
    pd += differing(fast_verify[0], plain_verify[0]) + differing(f1, p1);
    report(pd == 0, "rule kernel == the rule one element at a time (" + std::to_string(pd) + " codes or state words differ)");
    {  // a head's columns over 1, 2, 4 and 8 blocks (over several, the rows prepared 4, 16 or 32 at a time): the batch,
       // a session alone, a verify step
      size_t cd = 0;
      for (int variant = 0; variant < 19; ++variant) {  // one block, then 2, 4, 8 x 4, 16, 32 rows x 4, 8 threads a column
        const int w = (variant - 1) % 9, parts = variant == 0 ? 1 : 1 << (w / 3 + 1), ahead = variant == 0 ? 4 : w % 3 == 0 ? 4 : w % 3 == 1 ? 16 : 32;
        column_parts = parts;
        setenv("FRT_TRAIN_LM_SCAN_AHEAD", std::to_string(ahead).c_str(), 1);
        setenv("FRT_TRAIN_LM_SCAN_COLUMN", variant >= 10 ? "8" : "4", 1);
        std::vector<float> again = before;
        const auto got_parts = run_scan(pm, batch, again);
        cd += differing(again, plain_state);
        for (size_t i = 0; i < batch.size(); ++i) cd += differing(got_parts[i], plain[i]);
        std::vector<float> alone = before, alone_plain = before;
        cd += differing(run_scan(pm, {batch[3]}, alone)[0], run_scan(pm, {batch[3]}, alone_plain, true)[0]) + differing(alone, alone_plain);
        std::vector<float> f2 = before;
        const auto verify_parts = run_scan(pm, {slice(r, 0, 5, 1)}, f2);
        cd += differing(verify_parts[0], plain_verify[0]) + differing(f2, p1);
      }
      column_parts = 0;
      unsetenv("FRT_TRAIN_LM_SCAN_AHEAD");
      unsetenv("FRT_TRAIN_LM_SCAN_COLUMN");
      report(cd == 0, "rule kernel, a head's columns over 1, 2, 4 and 8 blocks, rows prepared 4, 16, 32 at a time, 4 or 8 threads a column == the rule one element at a time (" +
                          std::to_string(cd) + " codes or state words differ)");
    }
    {  // z, b and a as columns of a wider array, the kernel and the plain one
      size_t sd = 0;
      stacked = true;
      for (bool plain_one : {false, true}) {
        std::vector<float> again = before;
        const auto wide = run_scan(pm, batch, again, plain_one);
        sd += differing(again, state);
        for (size_t i = 0; i < batch.size(); ++i) sd += differing(wide[i], got[i]);
      }
      stacked = false;
      report(sd == 0, "rule inputs side by side in a wider array == in their own (" + std::to_string(sd) + " codes or state words differ)");
    }

    {  // the convolution of a decode step: sessions of four rows after three kept ones (microseconds, median of 31)
      std::vector<Rows> some;
      for (size_t i = 0; i < batch.size(); ++i) some.push_back(slice(batch[2 + i % 2], 0, 4, 1));
      for (size_t i = 0; i < some.size(); ++i) some[i].slot = static_cast<int>(i);
      const Packed p = pack(some);
      Device<uint16_t> x(p.x), weight(pm.conv_weight), carry(fresh_carry(true)), out(std::vector<uint16_t>(p.x.size(), 0x7fc0));
      Device<uint16_t> st(std::vector<uint16_t>(static_cast<size_t>(kSlots) * kStageRows * kChannels, 0x3c00));
      Device<int32_t> slot(p.slot), row_session(p.row_session), row_begin(p.row_begin), commit(p.commit), apply(std::vector<int32_t>(some.size(), 3));
      flashrt_train::kernels::CausalConv c;
      c.x = x.p; c.weight = weight.p; c.carried = carry.p; c.slot = slot.p; c.row_session = row_session.p; c.row_begin = row_begin.p;
      c.commit = commit.p; c.out = out.p; c.sessions = static_cast<int64_t>(some.size()); c.rows = p.rows; c.channels = kChannels;
      c.width = kWidth; c.staged = st.p; c.apply = apply.p; c.stage_rows = kStageRows;
      cudaEvent_t e0 = nullptr, e1 = nullptr;
      cudaEventCreate(&e0);
      cudaEventCreate(&e1);
      std::vector<float> times(31);
      for (float& t : times) {
        cudaEventRecord(e0);
        flashrt_train::kernels::causal_conv_silu_bf16(c);
        cudaEventRecord(e1);
        cudaEventSynchronize(e1);
        cudaEventElapsedTime(&t, e0, e1);
      }
      std::sort(times.begin(), times.end());
      std::printf("conv launch, %zu sessions of 4 rows: %.1f microseconds\n", some.size(), 1e3f * times[times.size() / 2]);
      cudaEventDestroy(e0);
      cudaEventDestroy(e1);
    }
    // what a launch costs, by rows a session and sessions (microseconds, median of 31): the kernel, then the plain one
    std::printf("rule launch, microseconds (kernel / plain):");
    for (int sessions : {1, 2}) {
      for (int rows : {1, 4, 7, 32, 128}) {
        if (sessions > 1 && rows > 32) continue;
        std::vector<Rows> some;  // the two long sessions of the batch, their first rows
        for (int i = 0; i < sessions; ++i) some.push_back(slice(batch[static_cast<size_t>(3 - i)], 0, rows, 1));
        std::vector<float> ts = before;
        float fast_ms = 0.0f, plain_ms = 0.0f;
        run_scan(pm, some, ts, false, &fast_ms);
        ts = before;
        run_scan(pm, some, ts, true, &plain_ms);
        std::printf("  %d x %d rows %.1f / %.1f", sessions, rows, 1e3f * fast_ms, 1e3f * plain_ms);
      }
    }
    std::printf("\n");
    // a session of many rows (a prefill, an update's call): the columns over 1, 2, 4, 8 blocks, the model's heads and a
    // share's of two (microseconds, median of 31)
    {
      std::mt19937 long_rng(5);
      const Rows longest = random_rows(0, 1024, long_rng);
      for (int share : {1, 2}) {
        value_heads = kValueHeads / share;
        key_heads = kKeyHeads / share;
        for (int rows : {256, 1024}) {
          std::printf("rule launch, one session of %d rows, %d value heads, microseconds by the blocks a head x the rows prepared together x a column's threads:", rows,
                      value_heads);
          for (const char* column : {"4", "8"}) {
            for (int parts : {1, 2, 4, 8}) {
              for (const char* ahead : {"4", "16", "32"}) {
                if (parts == 1 && (ahead[0] != '4' || column[0] != '4')) continue;
                column_parts = parts;
                setenv("FRT_TRAIN_LM_SCAN_AHEAD", ahead, 1);
                setenv("FRT_TRAIN_LM_SCAN_COLUMN", column, 1);
                std::vector<float> ts = fresh_state(true);
                float ms = 0.0f;
                run_scan(pm, {slice(longest, 0, rows, rows)}, ts, false, &ms);
                std::printf("  %dx%sx%s: %.1f", parts, ahead, column, 1e3f * ms);
              }
            }
          }
          unsetenv("FRT_TRAIN_LM_SCAN_AHEAD");
          unsetenv("FRT_TRAIN_LM_SCAN_COLUMN");
          std::printf("\n");
        }
      }
      value_heads = key_heads = 0;
      column_parts = 0;
    }
  }

  std::printf(failures ? "%d FAILED\n" : "all ok\n", failures);
  return failures ? 1 : 0;
}
