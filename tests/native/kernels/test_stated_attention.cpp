// The softmax attention of stated arithmetic (native/kernels/shared_arith/attention.cuh) against a host evaluation of
// what it states. A host does not reproduce the tensor-core products bit for bit, so the test takes the kernel's own
// scaled scores t and its segments' products A_j (kernels::attention_stated_bf16_view) for everything after them and
// bounds the products:
//   - t against the dot products in double, within the fp32 accumulation's bound;
//   - from t: the row maximum M, the weights e (the stated power-of-two chain), their bf16 rounding w, the segments'
//     sums l_j (128 keys a segment, chunks of 32 inside) and l (the l_j in ascending order), bit for bit against the
//     kernel's outputs;
//   - each A_j against the sum of its segment's w v in double within the accumulation's bound, and the output from the
//     kernel's A_j (ascending order from +0, one division, bf16), bit for bit; the output against sum(w v) / l in
//     double within the bound;
//   - controls that must differ: l as one ascending chain over every chunk (no segments), l with segments of 64 keys, l
//     and A with the segments added pairwise or in descending order, and w as bf16(e / l) (the weights divided first);
//   - a row alone and a group alone give the bits they have in the batch; so does every launch choice (the blocks a row
//     tile's segments are spread over, the rows a block, the walk of one block a tile, q and k in either layout); what
//     lies behind a group's valid keys does not matter; the output is the same with and without the w output; counts of
//     1, 31, 32, 33, one segment, one segment + 1, a segment short of two, and many segments (more than a cluster's
//     blocks: the passes).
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

constexpr int kSegment = 128;  // G of the definition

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

// a chunk's sum over keys [k0, k1): (a0 + a1) + (a2 + a3), a_i over the keys with (k mod 8) in {2 i, 2 i + 1}, ascending
// from +0
float host_chunk(const std::vector<float>& e, int k0, int k1) {
  volatile float a[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  for (int k = k0; k < k1; ++k) a[(k % 8) / 2] = a[(k % 8) / 2] + e[k];
  volatile float lo = a[0] + a[1], hi = a[2] + a[3];
  volatile float sum = lo + hi;
  return sum;
}
// the segments' sums for segments of `segment` keys: a segment's chunks of 32 in ascending order from +0
std::vector<float> host_segment_sums(const std::vector<float>& e, int count, int segment) {
  std::vector<float> out;
  for (int s0 = 0; s0 < count; s0 += segment) {
    volatile float l = 0.0f;
    for (int k0 = s0; k0 < std::min(s0 + segment, count); k0 += 32) l = l + host_chunk(e, k0, std::min(k0 + 32, count));
    out.push_back(static_cast<float>(l));
  }
  return out;
}
// the stated combine: ascending order from +0
float host_ascending(const std::vector<float>& parts) {
  volatile float sum = 0.0f;
  for (const float p : parts) sum = sum + p;
  return sum;
}
// a control: adjacent pairs level by level (an odd last one passes up)
float host_pairwise(std::vector<float> parts) {
  while (parts.size() > 1) {
    std::vector<float> next;
    for (size_t i = 0; i + 1 < parts.size(); i += 2) {
      volatile float sum = parts[i] + parts[i + 1];
      next.push_back(static_cast<float>(sum));
    }
    if (parts.size() % 2) next.push_back(parts.back());
    parts = next;
  }
  return parts.empty() ? 0.0f : parts[0];
}

struct Case {
  int64_t groups, minor, rows, head_dim, keys;  // keys: the room of k and v
  std::vector<int32_t> counts;
};

struct Result {
  std::vector<uint16_t> out, w;
  std::vector<float> l, t, m, l_seg, a_seg;
};

int64_t seg_pitch(const Case& c) { return (c.keys + kSegment - 1) / kSegment; }

struct Launch {
  bool view = false;  // the w, l, t, M, l_j and A_j outputs
  int spread = 0, block_rows = 0;
  bool pairs = false;
  int padded = 0;  // 64: the kernels instantiated for 64 columns
};

Result run(const Case& c, const std::vector<uint16_t>& q, const std::vector<uint16_t>& k, const std::vector<uint16_t>& v, const Launch& how) {
  const int64_t q_group = c.rows * c.minor * c.head_dim, kv_group = c.keys * c.minor * c.head_dim;
  const int64_t w_pitch = (c.keys + 7) / 8 * 8, rows_all = c.groups * c.minor * c.rows, sp = seg_pitch(c);
  const Dev<uint16_t> dq(q), dk(k), dv(v);
  const Dev<int32_t> dc(c.counts);
  Dev<uint16_t> out(std::vector<uint16_t>(c.groups * q_group, 0xffff)), w(how.view ? rows_all * w_pitch : 0);  // out: NaN before
  Dev<float> l(how.view ? rows_all : 0), t(how.view ? rows_all * w_pitch : 0), m(how.view ? rows_all : 0), l_seg(how.view ? rows_all * sp : 0),
      a_seg(how.view ? rows_all * sp * c.head_dim : 0);
  if (how.view) kernels::zero_bytes(w.ptr(), static_cast<int64_t>(w.count * 2));
  const float scale = 1.0f / std::sqrt(static_cast<float>(c.head_dim));
  kernels::attention_stated_bf16_view(dq.ptr(), dk.ptr(), dv.ptr(), out.ptr(), dc.ptr(), how.view ? w.ptr() : nullptr, how.view ? l.ptr() : nullptr,
                                      how.view ? t.ptr() : nullptr, how.view ? m.ptr() : nullptr, how.view ? l_seg.ptr() : nullptr,
                                      how.view ? a_seg.ptr() : nullptr, w_pitch, sp, scale, c.groups, c.minor, c.rows, c.head_dim, q_group, kv_group, how.pairs,
                                      how.spread, how.block_rows, how.padded);
  Result r;
  r.out = out.download();
  if (how.view) r.w = w.download(), r.l = l.download(), r.t = t.download(), r.m = m.download(), r.l_seg = l_seg.download(), r.a_seg = a_seg.download();
  return r;
}

struct Controls {
  size_t rows = 0, multi = 0, l_chain = 0, l_seg64 = 0, l_pairwise = 0, l_descending = 0, w_normalized = 0, o_pairwise = 0, o_descending = 0, pairs_order = 0;
};
Controls controls;

void check(const Case& c, uint64_t seed, const std::string& name, Launch view = Launch{true}) {
  const int64_t HD = c.head_dim, q_group = c.rows * c.minor * HD, kv_group = c.keys * c.minor * HD, sp = seg_pitch(c);
  const auto q = normal_bf16(c.groups * q_group, 1.0f, seed), k = normal_bf16(c.groups * kv_group, 1.0f, seed + 1);
  const auto v = normal_bf16(c.groups * kv_group, 1.0f, seed + 2);
  const int64_t w_pitch = (c.keys + 7) / 8 * 8;
  view.view = true;
  const Result got = run(c, q, k, v, view);
  const float scale = 1.0f / std::sqrt(static_cast<float>(HD));
  const float cf = static_cast<float>(static_cast<double>(scale) * 1.4426950408889634);
  size_t t_far = 0, m_differ = 0, w_differ = 0, ls_differ = 0, l_differ = 0, o_differ = 0, a_far = 0, out_far = 0, elements = 0;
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
        m_differ += std::memcmp(&m, &got.m[row], 4) != 0;
        for (int key = 0; key < count; ++key) e[key] = host_weight(got.t[row * w_pitch + key], m);
        const std::vector<float> lj = host_segment_sums(e, count, kSegment);
        const float l = host_ascending(lj);
        for (size_t j = 0; j < lj.size(); ++j) ls_differ += std::memcmp(&lj[j], &got.l_seg[row * sp + j], 4) != 0;
        l_differ += std::memcmp(&l, &got.l[row], 4) != 0;
        // the controls of l: one chain over every chunk, segments of 64 keys, the segments pairwise or descending
        const float chain = host_ascending(host_segment_sums(e, count, 1 << 30)), seg64 = host_ascending(host_segment_sums(e, count, 64));
        const float pairwise = host_pairwise(lj), descending = host_ascending(std::vector<float>(lj.rbegin(), lj.rend()));
        ++controls.rows;
        controls.multi += lj.size() > 2;
        controls.l_chain += std::memcmp(&chain, &l, 4) != 0, controls.l_seg64 += std::memcmp(&seg64, &l, 4) != 0;
        controls.l_pairwise += std::memcmp(&pairwise, &l, 4) != 0, controls.l_descending += std::memcmp(&descending, &l, 4) != 0;
        for (int key = 0; key < count; ++key) {
          w_differ += got.w[row * w_pitch + key] != f32_to_bf16(e[key]);
          controls.w_normalized += got.w[row * w_pitch + key] != f32_to_bf16(e[key] / l);
        }
        for (int64_t d = 0; d < HD; ++d) {
          std::vector<float> parts(lj.size());
          double all = 0.0, all_mag = 0.0;
          for (size_t j = 0; j < lj.size(); ++j) {
            double acc = 0.0, mag = 0.0;
            for (int key = static_cast<int>(j) * kSegment; key < std::min<int>((static_cast<int>(j) + 1) * kSegment, count); ++key) {
              const double p = static_cast<double>(bf16_to_f32(got.w[row * w_pitch + key])) * bf16_to_f32(v[g * kv_group + (key * c.minor + h) * HD + d]);
              acc += p, mag += std::fabs(p);
            }
            parts[j] = got.a_seg[(row * sp + j) * HD + d];
            if (std::fabs(parts[j] - acc) > (kSegment / 16 + 2) * 6.0e-8 * mag + 1e-30) ++a_far;  // 8 steps of 16 products
            all += acc, all_mag += mag;
          }
          const float A = host_ascending(parts);
          const uint16_t have = got.out[g * q_group + (r * c.minor + h) * HD + d];
          o_differ += f32_to_bf16(A / l) != have;
          controls.o_pairwise += f32_to_bf16(host_pairwise(parts) / l) != have;
          controls.o_descending += f32_to_bf16(host_ascending(std::vector<float>(parts.rbegin(), parts.rend())) / l) != have;
          const double want = all / l, have_f = bf16_to_f32(have);
          const double bound = (count / 16 + 3) * 6.0e-8 * all_mag / l + std::fabs(want) / 128.0 + 1e-30;  // the accumulation, then one bf16 step
          if (std::fabs(have_f - want) > bound) ++out_far;
          ++elements;
        }
      }
  expect(t_far == 0, name + ": the scaled scores against the dot products in double, " + std::to_string(t_far) + " beyond the fp32 accumulation's bound (worst " +
                         std::to_string(t_worst / 6.0e-8) + " units of the products' magnitude)");
  expect(m_differ == 0 && w_differ == 0 && ls_differ == 0 && l_differ == 0,
         name + ": M, w, l_j and l from the kernel's scores by the stated arithmetic, bit for bit (" + std::to_string(m_differ) + " maxima, " +
             std::to_string(w_differ) + " weights, " + std::to_string(ls_differ) + " segment sums, " + std::to_string(l_differ) + " sums differ)");
  expect(o_differ == 0, name + ": out = bf16(the kernel's A_j added in ascending order / l), bit for bit (" + std::to_string(o_differ) + " of " +
                            std::to_string(elements) + " differ)");
  expect(a_far == 0 && out_far == 0, name + ": A_j against its segment's sum(w v) and out against sum(w v) / l in double, " + std::to_string(a_far) + " and " +
                                         std::to_string(out_far) + " beyond the bound");

  // with and without the weights' output; every launch choice
  const Result plain = run(c, q, k, v, Launch{});
  expect(plain.out == got.out, name + ": the output is the same bits without the w output");
  // q and k stored with their rotary pairs adjacent (HD 256): the model's column order read back
  const auto interleave = [&](const std::vector<uint16_t>& x) {
    std::vector<uint16_t> y(x.size());
    for (size_t row = 0; row < x.size() / HD; ++row)
      for (int64_t j = 0; j < HD / 2; ++j) {
        y[row * HD + 2 * j] = x[row * HD + j];
        y[row * HD + 2 * j + 1] = x[row * HD + HD / 2 + j];
      }
    return y;
  };
  const auto q_pairs = HD == 256 ? interleave(q) : q, k_pairs = HD == 256 ? interleave(k) : k;
  size_t choices_differ = 0, pairs_differ = 0;
  std::string choices, unavailable;
  for (const Launch how : {Launch{false, 1, 32}, Launch{false, 1, 64}, Launch{false, 2, 0}, Launch{false, 3, 0}, Launch{false, 8, 0}, Launch{false, 0, 32},
                           Launch{false, 0, 64}, Launch{false, 2, 64}, Launch{false, 5, 64}}) {
    if (!kernels::attention_stated_launch_available(HD, how.spread, how.block_rows, how.padded)) {  // clusters, or a block's shared memory
      unavailable += " " + std::to_string(how.spread) + "x" + std::to_string(how.block_rows);
      continue;
    }
    choices_differ += run(c, q, k, v, how).out != got.out;
    if (HD == 256) {
      Launch paired = how;
      paired.pairs = true;
      pairs_differ += run(c, q_pairs, k_pairs, v, paired).out != got.out;
    }
    choices += " " + std::to_string(how.spread) + "x" + std::to_string(how.block_rows);
  }
  expect(choices_differ == 0, name + ": the same bits for every launch choice (spread x block rows:" + choices + ")" +
                                (unavailable.empty() ? "" : "; not on this device:" + unavailable));
  if (HD == 256) expect(pairs_differ == 0, name + ": q and k stored as adjacent rotary pairs give the same bits, every launch choice");
  // what lies behind the valid keys does not matter
  auto k_dirty = k, v_dirty = v;
  for (int64_t g = 0; g < c.groups; ++g)
    for (int64_t key = c.counts[g]; key < c.keys; ++key)
      for (int64_t x = 0; x < c.minor * HD; ++x) {
        k_dirty[g * kv_group + key * c.minor * HD + x] = 0x7fc0;  // NaN
        v_dirty[g * kv_group + key * c.minor * HD + x] = 0x7f80;  // infinity
      }
  expect(run(c, q, k_dirty, v_dirty, Launch{}).out == got.out, name + ": NaN keys and infinite values behind the valid keys change nothing");
  if (HD == 256) {  // control: the pairs' order taken as the columns'
    const Result swapped = run(c, q_pairs, k_pairs, v, Launch{});
    for (size_t i = 0; i < swapped.out.size(); ++i) controls.pairs_order += swapped.out[i] != got.out[i];
  }
  // a row alone, a group alone
  {
    Case one = c;
    one.groups = 1, one.rows = 1;
    const int64_t g = c.groups - 1, r = c.rows / 2;
    one.counts = {c.counts[g]};
    std::vector<uint16_t> q1(q.begin() + g * q_group + r * c.minor * HD, q.begin() + g * q_group + (r + 1) * c.minor * HD);
    std::vector<uint16_t> k1(k.begin() + g * kv_group, k.begin() + (g + 1) * kv_group), v1(v.begin() + g * kv_group, v.begin() + (g + 1) * kv_group);
    expect(std::memcmp(run(one, q1, k1, v1, Launch{}).out.data(), &got.out[g * q_group + r * c.minor * HD], c.minor * HD * 2) == 0,
           name + ": a row alone (its group alone) is the same bits as in the batch");
    one.rows = c.rows;
    std::vector<uint16_t> qg(q.begin() + g * q_group, q.begin() + (g + 1) * q_group);
    expect(std::memcmp(run(one, qg, k1, v1, Launch{}).out.data(), &got.out[g * q_group], q_group * 2) == 0, name + ": a group alone is the same bits as in the batch");
  }
}

// The walk keeps its first walk's scores in a slot of its multiprocessor only when no two walk blocks can share one:
// a walk whose blocks could (the kernels of 64 columns: a small footprint) takes the products again, counted, the same
// bits; the walk of 256 columns keeps them (nothing counted). Two walks on two streams at once give the bits they give
// one after the other.
void walk_stash_checks() {
  {
    const Case c{2, 1, 200, 64, 600, {600, 333}};
    const auto q = normal_bf16(c.groups * c.rows * 64, 1.0f, 81), k = normal_bf16(c.groups * c.keys * 64, 1.0f, 82), v = normal_bf16(c.groups * c.keys * 64, 1.0f, 83);
    const Result staged = run(c, q, k, v, Launch{false, 0, 32, false, 64});
    const int64_t before = kernels::attention_stated_walk_recomputed();
    const Result walk = run(c, q, k, v, Launch{false, 1, 64, false, 64});
    const int64_t counted = kernels::attention_stated_walk_recomputed() - before;
    expect(walk.out == staged.out && counted == 1,
           "the walk of 64 columns (its blocks could share a multiprocessor) takes its products again: the same bits, " + std::to_string(counted) +
               " launch counted");
  }
  const Case c{8, 1, 400, 256, 866, {866, 801, 700, 650, 866, 512, 300, 129}};
  const size_t qn = c.groups * c.rows * 256, kn = c.groups * c.keys * 256;
  const auto qa = normal_bf16(qn, 1.0f, 91), ka = normal_bf16(kn, 1.0f, 92), va = normal_bf16(kn, 1.0f, 93);
  const auto qb = normal_bf16(qn, 1.0f, 94), kb = normal_bf16(kn, 1.0f, 95), vb = normal_bf16(kn, 1.0f, 96);
  // the walk of 64-row tiles, or where a block's shared memory is smaller the launch's own walk (32-row tiles)
  const Launch walk256 = kernels::attention_stated_launch_available(256, 1, 64) ? Launch{false, 1, 64} : Launch{};
  const int64_t before = kernels::attention_stated_walk_recomputed();
  const Result alone_a = run(c, qa, ka, va, walk256), alone_b = run(c, qb, kb, vb, walk256);
  expect(kernels::attention_stated_walk_recomputed() == before, "the walk of 256 columns is alone on its multiprocessor: it keeps its scores (nothing counted)");
  // both at once, each on its own stream
  const Dev<uint16_t> dqa(qa), dka(ka), dva(va), dqb(qb), dkb(kb), dvb(vb);
  const Dev<int32_t> dc(c.counts);
  Dev<uint16_t> oa(qn), ob(qn);
  void* const was = compute_stream();
  void* const sa = stream_create_nonblocking();
  void* const sb = stream_create_nonblocking();
  const float scale = 1.0f / 16.0f;
  const int64_t q_group = c.rows * 256, kv_group = c.keys * 256;
  for (int rep = 0; rep < 4; ++rep) {
    set_compute_stream(sa);
    kernels::attention_stated_bf16_view(dqa.ptr(), dka.ptr(), dva.ptr(), oa.ptr(), dc.ptr(), nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0, 0, scale, c.groups, 1,
                                        c.rows, 256, q_group, kv_group, false, walk256.spread, walk256.block_rows);
    set_compute_stream(sb);
    kernels::attention_stated_bf16_view(dqb.ptr(), dkb.ptr(), dvb.ptr(), ob.ptr(), dc.ptr(), nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0, 0, scale, c.groups, 1,
                                        c.rows, 256, q_group, kv_group, false, walk256.spread, walk256.block_rows);
  }
  set_compute_stream(was);
  cuda_synchronize();
  expect(oa.download() == alone_a.out && ob.download() == alone_b.out,
         "two walks on two streams at once give the bits they give one after the other (8 groups x 400 rows each, four times)");
  stream_destroy(sa);
  stream_destroy(sb);
}

}  // namespace

int main() {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  std::string why;
  if (!kernels::attention_stated_supported(&why)) {
    std::printf("STATED_ATTENTION SKIPPED: %s\n", why.c_str());
    return 0;
  }
  check(Case{1, 1, 400, 256, 866, {866}}, 1, "the action rows: 400 rows over 866 keys (7 segments)");
  check(Case{2, 1, 70, 256, 150, {97, 131}}, 11, "2 groups x 70 rows, 256 wide, 97 and 131 of 150 keys");
  check(Case{3, 1, 70, 256, 1100, {1, 1025, 600}}, 21, "counts 1, 1025 (9 segments: more than a cluster's blocks) and 600");
  check(Case{4, 1, 40, 256, 300, {31, 32, 33, 300}}, 31, "counts 31, 32, 33 and 300");
  check(Case{3, 1, 33, 256, 260, {128, 129, 255}}, 41, "one segment, one segment + 1, a segment short of two");
  check(Case{1, 1, 130, 256, 40, {31}}, 51, "130 rows, 31 keys");
  check(Case{2, 4, 40, 72, 300, {300, 17}}, 61, "4 interleaved heads of 72, 40 rows");
  // the walk of one block a tile (the launch's choice for large launches), its own view: scores kept between its two
  // walks (700 keys, 6 segments) and taken again (1025 keys, more segments than it keeps)
  check(Case{2, 1, 200, 256, 1100, {1025, 700}}, 71, "the walk: 200 rows over 1025 and 700 keys",
        kernels::attention_stated_launch_available(256, 1, 64) ? Launch{true, 1, 64} : Launch{true});
  walk_stash_checks();
  std::printf("controls over %zu rows (%zu with more than two segments): l as one chain over every chunk differs in %zu, with segments of 64 keys in %zu, "
              "the segments added pairwise in %zu, descending in %zu; bf16(e / l) differs in %zu weights; out from the A_j added pairwise differs in %zu "
              "elements, descending in %zu\n",
              controls.rows, controls.multi, controls.l_chain, controls.l_seg64, controls.l_pairwise, controls.l_descending, controls.w_normalized, controls.o_pairwise,
              controls.o_descending);
  expect(controls.l_chain > 0 && controls.l_seg64 > 0 && controls.l_pairwise > 0 && controls.l_descending > 0,
         "control: another structure of l (no segments, other segments, another order of the segments) is another sum");
  expect(controls.w_normalized > 0, "control: bf16(e / l) is another rounding point");
  expect(controls.o_pairwise > 0 && controls.o_descending > 0, "control: the segments' products added in another order give other output bits");
  expect(controls.pairs_order > 0, "control: q and k's rotary pairs taken in the stored order are another accumulation (" + std::to_string(controls.pairs_order) +
                                        " output elements differ)");
  std::printf("%s\n", failures == 0 ? "STATED_ATTENTION PASS" : "STATED_ATTENTION FAIL");
  return failures == 0 ? 0 : 1;
}
