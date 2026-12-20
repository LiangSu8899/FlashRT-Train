// The fused causal attention (kernels/causal_attention.cu) against an fp64 reference of the same function, next to
// the GEMM path's rounding points in fp64 (its probabilities and their adjoints rounded to bf16 where it rounds them).
//   test_causal_attention          the checks (the device's tiles; FRT_TRAIN_ATTENTION_TILES=small: the small ones)
//   test_causal_attention bench    ms of the forward and the backward of a share's shape (12 query heads on 2 key heads)
//                                  for 12196, 38283 and 65536 rows; bench Hq Hk T [T ...]: that shape at those rows
// Checks, for 1, 77 and 300 rows (row counts past the tiles' edges), 4 query heads on 2 key heads and 6 on 1:
//   values   out, lse, delta, d_q, d_k, d_v against fp64, rel-L2, printed with the GEMM path's distance beside them
//            (the bound, 2e-2, catches a wrong term or mask, which gives a distance near 1); lse in absolute terms
//   bits     the same call twice: every output the same bits
//   forms    the key/value backward's forms (kv_ahead 0, 1, 2) against the default's: d_k, d_v as bits
//   rows     the query backward of the rows in two parts (the second starting off the tiles' edges) == of all, as bits
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "core/cuda_buffer.h"
#include "kernels/kernels.h"

using namespace flashrt_train;

namespace {

constexpr int kD = 256;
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
float from_bf16(uint16_t b) {
  const uint32_t u = static_cast<uint32_t>(b) << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}
double round_bf16(double v) { return from_bf16(to_bf16(static_cast<float>(v))); }

template <typename T>
DeviceBuffer upload(const std::vector<T>& v) {
  DeviceBuffer d(std::max<size_t>(v.size(), 1) * sizeof(T));
  if (!v.empty()) copy_host_to_device(d.data(), v.data(), v.size() * sizeof(T));
  return d;
}
template <typename T>
std::vector<T> download(const DeviceBuffer& d, size_t n) {
  cuda_synchronize();
  std::vector<T> h(n);
  copy_device_to_host(h.data(), d.data(), n * sizeof(T));
  return h;
}

double rel_l2(const std::vector<double>& got, const std::vector<double>& want) {
  double num = 0.0, den = 0.0;
  for (size_t i = 0; i < got.size(); ++i) {
    num += (got[i] - want[i]) * (got[i] - want[i]);
    den += want[i] * want[i];
  }
  return den > 0.0 ? std::sqrt(num / den) : std::sqrt(num);
}

// The function in fp64 from the bf16 inputs; with `gemm_path` its rounding points: the probabilities rounded to bf16
// for P V and dV, the adjoint of the logits rounded to bf16 for dQ and dK, delta the sum of p dp.
struct Reference {
  std::vector<double> out, lse, delta, d_q, d_k, d_v;
};
Reference reference(const std::vector<uint16_t>& q, const std::vector<uint16_t>& k, const std::vector<uint16_t>& v, const std::vector<uint16_t>& d_o, int T, int Hq,
                    int Hk, double scale, bool gemm_path) {
  Reference r;
  r.out.assign(static_cast<size_t>(T) * Hq * kD, 0.0);
  r.lse.assign(static_cast<size_t>(Hq) * T, 0.0);
  r.delta.assign(static_cast<size_t>(Hq) * T, 0.0);
  r.d_q.assign(static_cast<size_t>(Hq) * T * kD, 0.0);
  r.d_k.assign(static_cast<size_t>(Hk) * T * kD, 0.0);
  r.d_v.assign(static_cast<size_t>(Hk) * T * kD, 0.0);
  const int group = Hq / Hk;
  std::vector<double> p(static_cast<size_t>(T)), dp(static_cast<size_t>(T));
  for (int h = 0; h < Hq; ++h) {
    const int kh = h / group;
    auto at = [&](const std::vector<uint16_t>& x, int head, int row, int e) { return static_cast<double>(from_bf16(x[(static_cast<size_t>(head) * T + row) * kD + e])); };
    for (int t = 0; t < T; ++t) {
      double m = -INFINITY;
      for (int j = 0; j <= t; ++j) {
        double s = 0.0;
        for (int e = 0; e < kD; ++e) s += at(q, h, t, e) * at(k, kh, j, e);
        p[static_cast<size_t>(j)] = s * scale;
        m = std::max(m, p[static_cast<size_t>(j)]);
      }
      double sum = 0.0;
      for (int j = 0; j <= t; ++j) sum += std::exp(p[static_cast<size_t>(j)] - m);
      for (int j = 0; j <= t; ++j) p[static_cast<size_t>(j)] = std::exp(p[static_cast<size_t>(j)] - m) / sum;
      r.lse[static_cast<size_t>(h) * T + t] = (m + std::log(sum)) / std::log(2.0);
      double delta = 0.0;
      for (int e = 0; e < kD; ++e) {
        double o = 0.0;
        for (int j = 0; j <= t; ++j) o += (gemm_path ? round_bf16(p[static_cast<size_t>(j)]) : p[static_cast<size_t>(j)]) * at(v, kh, j, e);
        r.out[(static_cast<size_t>(t) * Hq + h) * kD + e] = o;
        if (!gemm_path) delta += at(d_o, h, t, e) * o;
      }
      for (int j = 0; j <= t; ++j) {
        double s = 0.0;
        for (int e = 0; e < kD; ++e) s += at(d_o, h, t, e) * at(v, kh, j, e);
        dp[static_cast<size_t>(j)] = s;
        if (gemm_path) delta += p[static_cast<size_t>(j)] * s;
      }
      r.delta[static_cast<size_t>(h) * T + t] = delta;
      for (int j = 0; j <= t; ++j) {
        double ds = p[static_cast<size_t>(j)] * (dp[static_cast<size_t>(j)] - delta);
        double pj = p[static_cast<size_t>(j)];
        if (gemm_path) ds = round_bf16(ds), pj = round_bf16(pj);
        for (int e = 0; e < kD; ++e) {
          r.d_q[(static_cast<size_t>(h) * T + t) * kD + e] += scale * ds * at(k, kh, j, e);
          r.d_k[(static_cast<size_t>(kh) * T + j) * kD + e] += scale * ds * at(q, h, t, e);
          r.d_v[(static_cast<size_t>(kh) * T + j) * kD + e] += pj * at(d_o, h, t, e);
        }
      }
    }
  }
  return r;
}

struct Device {
  DeviceBuffer q, k, v, d_o, out, lse, delta, d_q, d_k, d_v;
  kernels::CausalAttention a;
};
Device make_device(const std::vector<uint16_t>& q, const std::vector<uint16_t>& k, const std::vector<uint16_t>& v, const std::vector<uint16_t>& d_o, int T, int Hq,
                   int Hk, float scale) {
  Device d;
  d.q = upload(q);
  d.k = upload(k);
  d.v = upload(v);
  d.d_o = upload(d_o);
  d.out = DeviceBuffer(static_cast<size_t>(T) * Hq * kD * 2);
  d.lse = DeviceBuffer(static_cast<size_t>(Hq) * T * 4);
  d.delta = DeviceBuffer(static_cast<size_t>(Hq) * T * 4);
  d.d_q = DeviceBuffer(static_cast<size_t>(Hq) * T * kD * 4);
  d.d_k = DeviceBuffer(static_cast<size_t>(Hk) * T * kD * 4);
  d.d_v = DeviceBuffer(static_cast<size_t>(Hk) * T * kD * 4);
  kernels::CausalAttention& a = d.a;
  a.q = static_cast<const uint16_t*>(d.q.data());
  a.k = static_cast<const uint16_t*>(d.k.data());
  a.v = static_cast<const uint16_t*>(d.v.data());
  a.d_o = static_cast<const uint16_t*>(d.d_o.data());
  a.rows = T;
  a.q_heads = Hq;
  a.kv_heads = Hk;
  a.scale = scale;
  a.out = static_cast<uint16_t*>(d.out.data());
  a.lse = static_cast<float*>(d.lse.data());
  a.delta = static_cast<float*>(d.delta.data());
  a.d_q = static_cast<float*>(d.d_q.data());
  a.d_k = static_cast<float*>(d.d_k.data());
  a.d_v = static_cast<float*>(d.d_v.data());
  return d;
}

std::vector<uint16_t> random_bf16(size_t n, std::mt19937& rng, float sigma) {
  std::normal_distribution<float> normal(0.0f, sigma);
  std::vector<uint16_t> x(n);
  for (auto& e : x) e = to_bf16(normal(rng));
  return x;
}

void check(int T, int Hq, int Hk, uint32_t seed) {
  std::mt19937 rng(seed);
  // queries and keys of the size a normed, rotated head has (|q| ~ sqrt(256)): logits of a few units after the scale
  const auto q = random_bf16(static_cast<size_t>(Hq) * T * kD, rng, 1.0f), k = random_bf16(static_cast<size_t>(Hk) * T * kD, rng, 1.0f);
  const auto v = random_bf16(static_cast<size_t>(Hk) * T * kD, rng, 1.0f), d_o = random_bf16(static_cast<size_t>(Hq) * T * kD, rng, 0.05f);
  const float scale = 1.0f / 16.0f;
  Device d = make_device(q, k, v, d_o, T, Hq, Hk, scale);
  kernels::causal_attention_forward_bf16(d.a);
  kernels::causal_attention_backward_bf16(d.a);
  const auto out_b = download<uint16_t>(d.out, static_cast<size_t>(T) * Hq * kD);
  const auto lse = download<float>(d.lse, static_cast<size_t>(Hq) * T), delta = download<float>(d.delta, static_cast<size_t>(Hq) * T);
  const auto dq = download<float>(d.d_q, static_cast<size_t>(Hq) * T * kD), dk = download<float>(d.d_k, static_cast<size_t>(Hk) * T * kD),
             dv = download<float>(d.d_v, static_cast<size_t>(Hk) * T * kD);
  const Reference ref = reference(q, k, v, d_o, T, Hq, Hk, scale, false), gemm = reference(q, k, v, d_o, T, Hq, Hk, scale, true);
  auto wide = [](const auto& x) { return std::vector<double>(x.begin(), x.end()); };
  std::vector<double> out(out_b.size());
  for (size_t i = 0; i < out.size(); ++i) out[i] = from_bf16(out_b[i]);
  double lse_err = 0.0;
  for (size_t i = 0; i < lse.size(); ++i) lse_err = std::max(lse_err, std::fabs(lse[i] - ref.lse[i]));
  struct Item {
    const char* name;
    std::vector<double> got;
    const std::vector<double>* want;
    const std::vector<double>* path;
  } items[] = {{"out", out, &ref.out, &gemm.out}, {"delta", wide(delta), &ref.delta, &gemm.delta}, {"d_q", wide(dq), &ref.d_q, &gemm.d_q},
               {"d_k", wide(dk), &ref.d_k, &gemm.d_k}, {"d_v", wide(dv), &ref.d_v, &gemm.d_v}};
  char text[600];
  int n = std::snprintf(text, sizeof text, "values: %d rows, %d query heads on %d: lse %.1e (abs);", T, Hq, Hk, lse_err);
  bool ok = lse_err < 1e-3;
  for (const Item& it : items) {
    const double ours = rel_l2(it.got, *it.want), path = rel_l2(*it.path, *it.want);
    n += std::snprintf(text + n, sizeof text - static_cast<size_t>(n), " %s %.2e (GEMM path %.2e)", it.name, ours, path);
    ok = ok && ours < 2e-2;
  }
  expect(ok, text);
  // the same call again: the same bits
  kernels::causal_attention_forward_bf16(d.a);
  kernels::causal_attention_backward_bf16(d.a);
  const bool same = download<uint16_t>(d.out, out_b.size()) == out_b && download<float>(d.lse, lse.size()) == lse && download<float>(d.delta, delta.size()) == delta &&
                    download<float>(d.d_q, dq.size()) == dq && download<float>(d.d_k, dk.size()) == dk && download<float>(d.d_v, dv.size()) == dv;
  expect(same, "bits: the same call twice, every output the same bits (" + std::to_string(T) + " rows)");
  // the outputs' digests (FNV-1a over their bits): a kernel's variants read side by side on the same inputs
  auto digest = [](const auto& x) {
    const auto* p = reinterpret_cast<const uint8_t*>(x.data());
    unsigned long long h = 1469598103934665603ull;
    for (size_t i = 0; i < x.size() * sizeof(x[0]); ++i) h = (h ^ p[i]) * 1099511628211ull;
    return h;
  };
  std::printf("      digests (%d rows, %d on %d): out %016llx lse %016llx delta %016llx d_q %016llx d_k %016llx d_v %016llx\n", T, Hq, Hk, digest(out_b), digest(lse),
              digest(delta), digest(dq), digest(dk), digest(dv));
  // the kernels' loop forms (fwd_unroll, kv_ahead, q_unroll) against the default's: the same bits
  const std::string shape = " (" + std::to_string(T) + " rows, " + std::to_string(Hq) + " on " + std::to_string(Hk) + ")";
  for (const int form : {4, 8, 16}) {
    DeviceBuffer out_f(static_cast<size_t>(T) * Hq * kD * 2), lse_f(static_cast<size_t>(Hq) * T * 4), delta_f(static_cast<size_t>(Hq) * T * 4);
    kernels::CausalAttention a = d.a;
    a.fwd_unroll = form;
    a.out = static_cast<uint16_t*>(out_f.data());
    a.lse = static_cast<float*>(lse_f.data());
    a.delta = static_cast<float*>(delta_f.data());
    kernels::causal_attention_forward_bf16(a);
    expect(download<uint16_t>(out_f, out_b.size()) == out_b && download<float>(lse_f, lse.size()) == lse && download<float>(delta_f, delta.size()) == delta,
           "forms: the forward unrolled by " + std::to_string(form) + shape + ", out, lse and delta the same bits as the default's");
  }
  for (const int form : {0, 1, 2}) {
    DeviceBuffer dk_f(static_cast<size_t>(Hk) * T * kD * 4), dv_f(static_cast<size_t>(Hk) * T * kD * 4);
    kernels::CausalAttention a = d.a;
    a.kv_ahead = form;
    a.d_k = static_cast<float*>(dk_f.data());
    a.d_v = static_cast<float*>(dv_f.data());
    kernels::causal_attention_backward_kv_bf16(a);
    expect(download<float>(dk_f, dk.size()) == dk && download<float>(dv_f, dv.size()) == dv,
           "forms: the key/value backward " + std::string(form == 0 ? "without the next block's loads ahead" : form == 1 ? "with them, unrolled by 4" : "with them, unrolled whole") +
               shape + ", d_k and d_v the same bits as the default's");
  }
  for (const int form : {2, 4, 16}) {
    DeviceBuffer dq_f(static_cast<size_t>(Hq) * T * kD * 4);
    kernels::CausalAttention a = d.a;
    a.q_unroll = form;
    a.d_q = static_cast<float*>(dq_f.data());
    kernels::causal_attention_backward_q_bf16(a);
    expect(download<float>(dq_f, dq.size()) == dq, "forms: the query backward unrolled by " + std::to_string(form) + shape + ", d_q the same bits as the default's");
  }
  if (T < 2) return;
  const int cut = T / 2 + 3;  // off every tile's edge
  size_t differ = 0;
  for (const int part : {0, 1}) {
    const int first = part == 0 ? 0 : cut, count = part == 0 ? cut : T - cut;
    DeviceBuffer dq_part(static_cast<size_t>(Hq) * count * kD * 4);
    kernels::CausalAttention a = d.a;
    a.q_first = first;
    a.q_count = count;
    a.d_q = static_cast<float*>(dq_part.data());
    kernels::causal_attention_backward_q_bf16(a);
    const auto got = download<float>(dq_part, static_cast<size_t>(Hq) * count * kD);
    for (int h = 0; h < Hq; ++h)
      for (int r = 0; r < count; ++r)
        differ += std::memcmp(&got[(static_cast<size_t>(h) * count + r) * kD], &dq[(static_cast<size_t>(h) * T + first + r) * kD], kD * 4) != 0;
  }
  expect(differ == 0, "rows: d_q of rows 0 .. " + std::to_string(cut - 1) + " and " + std::to_string(cut) + " .. " + std::to_string(T - 1) + " in two calls == in one (" +
                          std::to_string(differ) + " rows differ)");
}

void bench(int Hq, int Hk, const std::vector<int>& lengths) {
  for (const int T : lengths) {
    std::mt19937 rng(7);
    const auto q = random_bf16(static_cast<size_t>(Hq) * T * kD, rng, 1.0f), k = random_bf16(static_cast<size_t>(Hk) * T * kD, rng, 1.0f);
    const auto v = random_bf16(static_cast<size_t>(Hk) * T * kD, rng, 1.0f), d_o = random_bf16(static_cast<size_t>(Hq) * T * kD, rng, 0.05f);
    Device d = make_device(q, k, v, d_o, T, Hq, Hk, 1.0f / 16.0f);
    kernels::causal_attention_forward_bf16(d.a);
    kernels::causal_attention_backward_bf16(d.a);
    cuda_synchronize();
    void* e0 = event_timed_create();
    void* e1 = event_timed_create();
    void* e2 = event_timed_create();
    void* e3 = event_timed_create();
    // every form of each kernel, a round each in turn (ms, the mean of the rounds)
    struct Form {
      const char* name;
      int kernel;  // 0 the forward, 1 the key/value backward, 2 the query backward
      int fwd_unroll, kv_ahead, q_unroll;
      double ms;
    } forms[] = {{"forward unrolled by 4", 0, 4, 0, 2, 0.0},     {"by 8", 0, 8, 0, 2, 0.0},          {"by 16", 0, 16, 0, 2, 0.0},
                 {"keys without the loads ahead", 1, 4, 0, 2, 0.0}, {"ahead, by 4", 1, 4, 1, 2, 0.0}, {"ahead, whole", 1, 4, 2, 2, 0.0},
                 {"queries unrolled by 2", 2, 4, 0, 2, 0.0},    {"by 4", 2, 4, 0, 4, 0.0},          {"by 16", 2, 4, 0, 16, 0.0}};
    auto run = [&](const Form& f) {
      kernels::CausalAttention a = d.a;
      a.fwd_unroll = f.fwd_unroll;
      a.kv_ahead = f.kv_ahead;
      a.q_unroll = f.q_unroll;
      if (f.kernel == 0) kernels::causal_attention_forward_bf16(a);
      if (f.kernel == 1) kernels::causal_attention_backward_kv_bf16(a);
      if (f.kernel == 2) kernels::causal_attention_backward_q_bf16(a);
    };
    for (const Form& f : forms) run(f);  // (each form's first launch)
    cuda_synchronize();
    const int rounds = 3;
    for (int r = 0; r < rounds; ++r)
      for (Form& f : forms) {
        event_record(e0);
        run(f);
        event_record(e1);
        event_synchronize(e1);
        f.ms += event_elapsed_ms(e0, e1) / rounds;
      }
    const double pairs = static_cast<double>(T) * (T + 1) / 2.0 * Hq;  // the (row, key) pairs a head sees, every head
    const int products[3] = {2, 4, 3};
    std::printf("bench %d rows, %d query heads on %d (ms, TFLOP/s):", T, Hq, Hk);
    for (const Form& f : forms) std::printf("%s %s %.2f (%.0f)", f.kernel == 0 && f.fwd_unroll == 4 ? "" : ";", f.name, f.ms, pairs * products[f.kernel] * 2 * kD / f.ms / 1e9);
    std::printf("\n");
    event_destroy(e0);
    event_destroy(e1);
    event_destroy(e2);
    event_destroy(e3);
  }
}

}  // namespace

int main(int argc, char** argv) {
  if (argc > 1 && std::string(argv[1]) == "bench") {
    if (argc > 4) {
      std::vector<int> lengths;
      for (int i = 4; i < argc; ++i) lengths.push_back(std::atoi(argv[i]));
      bench(std::atoi(argv[2]), std::atoi(argv[3]), lengths);
    } else {
      bench(12, 2, {12196, 38283, 65536});
    }
    return 0;
  }
  for (const int T : {1, 77, 300}) check(T, 4, 2, 11 + static_cast<uint32_t>(T));
  check(300, 6, 1, 5);
  std::printf(failures ? "%d FAILED\n" : "all ok\n", failures);
  return failures ? 1 : 0;
}
