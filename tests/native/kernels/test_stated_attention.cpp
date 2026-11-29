// The softmax attention of stated arithmetic (native/kernels/shared_arith/attention.cuh) against a host evaluation of
// what it states. A host does not reproduce the tensor-core products bit for bit, so the test takes the kernel's own
// scaled scores t (its t_out) for everything after them and bounds the products:
//   - t against the dot products in double, within the fp32 accumulation's bound;
//   - from t: the row maximum M, the weights e (the stated power-of-two chain), their bf16 rounding w and the sum l in
//     the stated structure, bit for bit against the kernel's w_out and l_out;
//   - controls that must differ: l as one ascending chain (another summation structure), and w as bf16(e / l) (another
//     rounding point);
//   - out against sum(w v) / l in double within the accumulation's bound, then one bf16 code;
//   - a row alone and a group alone give the bits they have in the batch; what lies behind a group's valid keys does
//     not matter; the output is the same with and without the w output; counts of 1, 31, 32, 33 and more.
// Usage: test_stated_attention
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "core/cuda_buffer.h"
#include "core/tensor.h"
#include "kernels/kernels.h"

using namespace flashrt_train;

namespace {

int failures = 0;
void expect(bool ok, const std::string& what) {
  std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
  if (!ok) ++failures;
}

template <typename T>
struct Dev {
  DeviceBuffer buffer;
  size_t count;
  explicit Dev(size_t n) : buffer(std::max<size_t>(n, 1) * sizeof(T)), count(n) {}
  explicit Dev(const std::vector<T>& host) : Dev(host.size()) { copy_host_to_device(buffer.data(), host.data(), host.size() * sizeof(T)); }
  T* ptr() const { return static_cast<T*>(buffer.data()); }
  std::vector<T> download() const {
    std::vector<T> host(count);
    cuda_synchronize();
    copy_device_to_host(host.data(), buffer.data(), count * sizeof(T));
    return host;
  }
};

std::vector<uint16_t> normal_bf16(size_t n, float scale, uint64_t seed) {
  std::mt19937_64 rng(seed);
  std::normal_distribution<float> normal(0.0f, scale);
  std::vector<uint16_t> out(n);
  for (auto& v : out) v = f32_to_bf16(normal(rng));
  return out;
}

// e of the definition on the host: n = t to the nearest integer (ties to even), f = t - n, 2^f by the stated chain,
// scaled by 2^(n - M); 0 when M - n > 64.
float host_weight(float t, float m) {
  static const float c[8] = {0.0f, 0.6931471805599453f, 0.2402265069591007f, 0.05550410866482158f, 0.009618129107628477f,
                             0.0013333558146428443f, 0.00015403530393381608f, 1.5252733804059841e-05f};
  const float n = std::nearbyintf(t), f = t - n, below = m - n;
  float g = c[7];
  for (int j = 6; j >= 1; --j) g = std::fmaf(f, g, c[j]);
  g = std::fmaf(f, g, 1.0f);
  if (below > 64.0f) return 0.0f;
  return std::ldexp(g, -static_cast<int>(below));
}

// l of the definition: chunks of 32 keys ascending, a chunk's sum (a0 + a1) + (a2 + a3) with a_j over the keys with
// (k mod 8) in {2j, 2j + 1} ascending from +0.
float host_sum(const std::vector<float>& e, int count) {
  volatile float l = 0.0f;
  for (int k0 = 0; k0 < count; k0 += 32) {
    volatile float a[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int k = k0; k < std::min(k0 + 32, count); ++k) a[(k % 8) / 2] = a[(k % 8) / 2] + e[k];
    volatile float lo = a[0] + a[1], hi = a[2] + a[3];
    volatile float chunk = lo + hi;
    l = l + chunk;
  }
  return l;
}

struct Case {
  int64_t groups, minor, rows, head_dim, keys;  // keys: the capacity of k and v
  std::vector<int32_t> counts;
};

struct Result {
  std::vector<uint16_t> out, w;
  std::vector<float> l, t;
};

Result run(const Case& c, const std::vector<uint16_t>& q, const std::vector<uint16_t>& k, const std::vector<uint16_t>& v, bool weights, int64_t w_pitch,
           bool pairs = false) {
  const int64_t q_group = c.rows * c.minor * c.head_dim, kv_group = c.keys * c.minor * c.head_dim;
  const Dev<uint16_t> dq(q), dk(k), dv(v);
  const Dev<int32_t> dc(c.counts);
  Dev<uint16_t> out(c.groups * q_group), w(weights ? c.groups * c.minor * c.rows * w_pitch : 0);
  Dev<float> l(weights ? c.groups * c.minor * c.rows : 0), t(weights ? c.groups * c.minor * c.rows * w_pitch : 0);
  if (weights) kernels::zero_bytes(w.ptr(), static_cast<int64_t>(w.count * 2));
  const float scale = 1.0f / std::sqrt(static_cast<float>(c.head_dim));
  kernels::attention_stated_bf16(dq.ptr(), dk.ptr(), dv.ptr(), out.ptr(), dc.ptr(), weights ? w.ptr() : nullptr, weights ? l.ptr() : nullptr,
                                 weights ? t.ptr() : nullptr, w_pitch, scale, c.groups, c.minor, c.rows, c.head_dim, q_group, kv_group, pairs);
  Result r;
  r.out = out.download();
  if (weights) r.w = w.download(), r.l = l.download(), r.t = t.download();
  return r;
}

void check(const Case& c, uint64_t seed, const std::string& name) {
  const int64_t HD = c.head_dim, q_group = c.rows * c.minor * HD, kv_group = c.keys * c.minor * HD;
  const auto q = normal_bf16(c.groups * q_group, 1.0f, seed), k = normal_bf16(c.groups * kv_group, 1.0f, seed + 1);
  const auto v = normal_bf16(c.groups * kv_group, 1.0f, seed + 2);
  const int64_t w_pitch = (c.keys + 7) / 8 * 8;
  const Result got = run(c, q, k, v, true, w_pitch);
  const float scale = 1.0f / std::sqrt(static_cast<float>(HD));
  const float cf = static_cast<float>(static_cast<double>(scale) * 1.4426950408889634);
  size_t t_far = 0, w_differ = 0, l_differ = 0, l_chain_differs = 0, w_normalized_differs = 0, out_far = 0, elements = 0;
  double t_worst = 0.0;
  for (int64_t g = 0; g < c.groups; ++g)
    for (int64_t h = 0; h < c.minor; ++h)
      for (int64_t r = 0; r < c.rows; ++r) {
        const int count = c.counts[g];
        const size_t row = static_cast<size_t>((g * c.minor + h) * c.rows + r);
        const uint16_t* qv = &q[g * q_group + (r * c.minor + h) * HD];
        std::vector<float> e(count);
        float m = -3.0e38f;
        for (int key = 0; key < count; ++key) {
          const uint16_t* kv = &k[g * kv_group + (key * c.minor + h) * HD];
          double dot = 0.0, mag = 0.0;
          for (int64_t d = 0; d < HD; ++d) {
            const double p = static_cast<double>(bf16_to_f32(qv[d])) * bf16_to_f32(kv[d]);
            dot += p, mag += std::fabs(p);
          }
          const float t = got.t[row * w_pitch + key];
          const double err = std::fabs(static_cast<double>(t) - dot * cf);
          // the accumulation of head_dim products in fp32: (head_dim / 16 + 1) roundings of a partial sum
          if (err > (HD / 16 + 2) * 6.0e-8 * mag * cf + 1e-30) ++t_far;
          t_worst = std::max(t_worst, err / (mag * cf + 1e-30));
          m = std::max(m, std::nearbyintf(t));
        }
        for (int key = 0; key < count; ++key) e[key] = host_weight(got.t[row * w_pitch + key], m);
        const float l = host_sum(e, count);
        volatile float running = 0.0f;
        for (int key = 0; key < count; ++key) running = running + e[key];
        const float chain = running;
        l_differ += std::memcmp(&l, &got.l[row], 4) != 0;
        l_chain_differs += std::memcmp(&chain, &got.l[row], 4) != 0;
        for (int key = 0; key < count; ++key) {
          w_differ += got.w[row * w_pitch + key] != f32_to_bf16(e[key]);
          w_normalized_differs += got.w[row * w_pitch + key] != f32_to_bf16(e[key] / l);
        }
        for (int64_t d = 0; d < HD; ++d) {
          double acc = 0.0, mag = 0.0;
          for (int key = 0; key < count; ++key) {
            const double p = static_cast<double>(bf16_to_f32(got.w[row * w_pitch + key])) * bf16_to_f32(v[g * kv_group + (key * c.minor + h) * HD + d]);
            acc += p, mag += std::fabs(p);
          }
          const double want = acc / got.l[row], have = bf16_to_f32(got.out[g * q_group + (r * c.minor + h) * HD + d]);
          const double bound = (count / 16 + 3) * 6.0e-8 * mag / got.l[row] + std::fabs(want) / 128.0 + 1e-30;  // the accumulation, then one bf16 step
          if (std::fabs(have - want) > bound) ++out_far;
          ++elements;
        }
      }
  expect(t_far == 0, name + ": the scaled scores against the dot products in double, " + std::to_string(t_far) + " beyond the fp32 accumulation's bound (worst " +
                         std::to_string(t_worst / 6.0e-8) + " units of the products' magnitude)");
  expect(w_differ == 0 && l_differ == 0, name + ": w and l from the kernel's scores by the stated arithmetic, bit for bit (" + std::to_string(w_differ) +
                                             " weights, " + std::to_string(l_differ) + " sums differ)");
  if (c.counts[0] > 40) {
    expect(l_chain_differs > 0, "control: one ascending chain is another sum for " + std::to_string(l_chain_differs) + " rows");
    expect(w_normalized_differs > 0, "control: bf16(e / l) is another rounding point for " + std::to_string(w_normalized_differs) + " weights");
  }
  expect(out_far == 0, name + ": out against sum(w v) / l in double, " + std::to_string(out_far) + " of " + std::to_string(elements) + " beyond the bound");

  // with and without the weights' output
  const Result plain = run(c, q, k, v, false, w_pitch);
  expect(plain.out == got.out, name + ": the output is the same bits without the w output");
  // what lies behind the valid keys does not matter
  auto k_dirty = k, v_dirty = v;
  for (int64_t g = 0; g < c.groups; ++g)
    for (int64_t key = c.counts[g]; key < c.keys; ++key)
      for (int64_t x = 0; x < c.minor * HD; ++x) {
        k_dirty[g * kv_group + key * c.minor * HD + x] = 0x7fc0;  // NaN
        v_dirty[g * kv_group + key * c.minor * HD + x] = 0x7f80;  // infinity
      }
  expect(run(c, q, k_dirty, v_dirty, false, w_pitch).out == got.out, name + ": NaN keys and infinite values behind the valid keys change nothing");
  // rows stored with their rotary pairs adjacent: the model's column order is read back, the same bits
  if (HD == 256) {
    const auto interleave = [&](const std::vector<uint16_t>& x) {
      std::vector<uint16_t> y(x.size());
      for (size_t row = 0; row < x.size() / HD; ++row)
        for (int64_t j = 0; j < HD / 2; ++j) {
          y[row * HD + 2 * j] = x[row * HD + j];
          y[row * HD + 2 * j + 1] = x[row * HD + HD / 2 + j];
        }
      return y;
    };
    const auto q_pairs = interleave(q), k_pairs = interleave(k);
    expect(run(c, q_pairs, k_pairs, v, false, w_pitch, true).out == got.out, name + ": q and k stored as adjacent rotary pairs give the same bits");
    if (c.rows >= 64 && c.counts[0] > 40) {  // (enough elements for an accumulation-order difference to reach a bf16 code)
      expect(run(c, q_pairs, k_pairs, v, false, w_pitch, false).out != got.out,
             "control: the pairs' order taken as the columns' is another accumulation (other bits)");
    }
  }
  // a row alone, a group alone
  {
    Case one = c;
    one.groups = 1, one.rows = 1;
    const int64_t g = c.groups - 1, r = c.rows / 2;
    one.counts = {c.counts[g]};
    std::vector<uint16_t> q1(q.begin() + g * q_group + r * c.minor * HD, q.begin() + g * q_group + (r + 1) * c.minor * HD);
    std::vector<uint16_t> k1(k.begin() + g * kv_group, k.begin() + (g + 1) * kv_group), v1(v.begin() + g * kv_group, v.begin() + (g + 1) * kv_group);
    const Result alone = run(one, q1, k1, v1, false, w_pitch);
    expect(std::memcmp(alone.out.data(), &got.out[g * q_group + r * c.minor * HD], c.minor * HD * 2) == 0,
           name + ": a row alone (its group alone) is the same bits as in the batch");
  }
}

}  // namespace

int main() {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  check(Case{2, 1, 70, 256, 150, {97, 131}}, 1, "2 groups x 70 rows, 256 wide, 97 and 131 of 150 keys");
  check(Case{1, 1, 400, 256, 866, {831}}, 11, "400 rows over 831 keys");
  check(Case{3, 1, 9, 256, 64, {1, 32, 33}}, 21, "counts 1, 32 and 33");
  check(Case{1, 1, 130, 256, 40, {31}}, 31, "130 rows, 31 keys");
  check(Case{2, 4, 40, 72, 48, {48, 17}}, 41, "4 interleaved heads of 72, 40 rows");
  std::printf("%s\n", failures == 0 ? "STATED_ATTENTION PASS" : "STATED_ATTENTION FAIL");
  return failures == 0 ? 0 : 1;
}
