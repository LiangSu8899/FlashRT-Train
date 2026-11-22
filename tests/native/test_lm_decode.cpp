// Sampled generation with and without drafts (models/qwen3_5/decode), and the sampler under it.
//   test_lm_decode <checkpoint and reference dir> [layers=0] [profile=bf16|fp32_stream] [tokens=48]
// The sampler (no checkpoint needed for these):
//   noise     the device's Philox words == the host's, word for word
//   draws     tokens drawn at 40,000 positions from one row of logits follow its softmax (chi-square, printed as
//             z = (chi2 - df) / sqrt(2 df)); the same draws read against the softmax at another temperature must not
//   address   a row's draw depends on its (seed, position) only: the same rows in another order and batch
// Generation, from the reference sequence as a prompt, two streams with their own seeds:
//   drafts    the tokens and log-probabilities generated without drafts == those generated with drafts that are
//             all right, all wrong, and right with random corruptions, three per step, bit for bit; the tokens per
//             step of each are printed (4, 1 and in between)
// Control: another seed generates another sequence.
#include <algorithm>
#include <cmath>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "core/cuda_buffer.h"
#include "core/safetensors.h"
#include "kernels/kernels.h"
#include "models/qwen3_5/decode.h"

using namespace flashrt_train;

namespace {

int failures = 0;
void report(bool ok, const std::string& text) {
  std::printf("%s  %s\n", ok ? "ok  " : "FAIL", text.c_str());
  if (!ok) ++failures;
}

template <typename T>
DeviceBuffer upload(const std::vector<T>& host) {
  DeviceBuffer b(host.size() * sizeof(T));
  copy_host_to_device(b.data(), host.data(), host.size() * sizeof(T));
  return b;
}

std::vector<int64_t> ints(const SafetensorsFile& f, const std::string& name) {
  const SafetensorsEntry* e = f.find(name);
  if (!e || e->dtype != DType::I64) throw std::runtime_error("reference: no int64 tensor " + name);
  std::vector<int64_t> v(static_cast<size_t>(numel(e->shape)));
  std::memcpy(v.data(), f.data(*e), v.size() * 8);
  return v;
}

void sampler_checks() {
  // a sublayer's close in one launch against the kernels it stands for
  {
    const int64_t rows = 7, dim = 5120, n = rows * dim;
    std::vector<float> a(static_cast<size_t>(n)), b(a.size()), x(a.size()), w(static_cast<size_t>(dim));
    uint32_t state = 777u;
    auto next = [&](float scale) {
      state = state * 1664525u + 1013904223u;
      return (static_cast<float>(state >> 8) / 16777216.0f - 0.5f) * scale;
    };
    for (size_t i = 0; i < a.size(); ++i) {
      a[i] = next(3.0f);
      b[i] = next(3.0f);
      x[i] = next(i % 11 == 0 ? 400.0f : 20.0f);
    }
    for (float& v : w) v = bf16_to_f32(f32_to_bf16(next(0.5f)));
    DeviceBuffer da(a.size() * 4), db(a.size() * 4), dw(w.size() * 4), x1(a.size() * 4), x2(a.size() * 4), x3(a.size() * 4), mix(a.size() * 2), inv(rows * 4),
        o1(a.size() * 2), o2(a.size() * 2), o3(a.size() * 2);
    copy_host_to_device(da.data(), a.data(), a.size() * 4);
    copy_host_to_device(db.data(), b.data(), a.size() * 4);
    copy_host_to_device(dw.data(), w.data(), w.size() * 4);
    for (DeviceBuffer* d : {&x1, &x2, &x3}) copy_host_to_device(d->data(), x.data(), a.size() * 4);
    const float* pa = static_cast<const float*>(da.data());
    const float* pb = static_cast<const float*>(db.data());
    const float* pw = static_cast<const float*>(dw.data());
    kernels::sum_f32_to_bf16(pa, pb, static_cast<uint16_t*>(mix.data()), n);
    kernels::add_f32_bf16(static_cast<const float*>(x1.data()), static_cast<const uint16_t*>(mix.data()), static_cast<float*>(x1.data()), n);
    kernels::row_inv_rms_f32(static_cast<const float*>(x1.data()), static_cast<float*>(inv.data()), 1e-6f, rows, dim);
    kernels::rms_norm_from_inv_f32_to_bf16(static_cast<const float*>(x1.data()), static_cast<const float*>(inv.data()), pw, static_cast<uint16_t*>(o1.data()), rows, dim);
    kernels::add_norm_f32_stream(pa, pb, nullptr, static_cast<float*>(x2.data()), pw, static_cast<uint16_t*>(o2.data()), rows, dim, 1e-6f);
    kernels::add_norm_f32_stream(nullptr, nullptr, static_cast<const uint16_t*>(mix.data()), static_cast<float*>(x3.data()), pw, static_cast<uint16_t*>(o3.data()), rows,
                                 dim, 1e-6f);
    std::vector<float> s1(a.size()), s2(a.size()), s3(a.size());
    std::vector<uint16_t> n1(a.size()), n2(a.size()), n3(a.size());
    copy_device_to_host(s1.data(), x1.data(), a.size() * 4);
    copy_device_to_host(s2.data(), x2.data(), a.size() * 4);
    copy_device_to_host(s3.data(), x3.data(), a.size() * 4);
    copy_device_to_host(n1.data(), o1.data(), a.size() * 2);
    copy_device_to_host(n2.data(), o2.data(), a.size() * 2);
    copy_device_to_host(n3.data(), o3.data(), a.size() * 2);
    size_t d = 0;
    for (size_t i = 0; i < a.size(); ++i)
      d += (std::memcmp(&s1[i], &s2[i], 4) != 0) + (std::memcmp(&s1[i], &s3[i], 4) != 0) + (n1[i] != n2[i]) + (n1[i] != n3[i]);
    report(d == 0, "close: sum, residual add and norm in one launch == the four kernels, from partial results and from a given term (" + std::to_string(d) +
                       " of " + std::to_string(4 * a.size()) + " values differ)");
  }
  // the attention sublayer's rows in one launch against the kernels it stands for, and the gate read in place
  for (const int64_t rot : {int64_t{64}, int64_t{128}, int64_t{256}}) {
    const int64_t rows = 5, heads = 6, kv_heads = 2, hd = 256, q_row = heads * hd, kv_row = kv_heads * hd, pitch = 2 * q_row + 2 * kv_row, slots = 9;
    uint32_t state = 4242u + static_cast<uint32_t>(rot);
    auto next = [&](float scale) {
      state = state * 1664525u + 1013904223u;
      return (static_cast<float>(state >> 8) / 16777216.0f - 0.5f) * scale;
    };
    std::vector<uint16_t> stacked(static_cast<size_t>(rows * pitch)), qw(static_cast<size_t>(hd)), kw(qw.size()), attended(static_cast<size_t>(rows * q_row));
    for (size_t i = 0; i < stacked.size(); ++i) stacked[i] = f32_to_bf16(next(i % 13 == 0 ? 40.0f : 4.0f));
    for (auto& v : qw) v = f32_to_bf16(next(0.5f));
    for (auto& v : kw) v = f32_to_bf16(next(0.5f));
    for (auto& v : attended) v = f32_to_bf16(next(6.0f));
    std::vector<float> cos(static_cast<size_t>(rows * rot)), sin(cos.size());
    for (size_t i = 0; i < cos.size(); ++i) {
      cos[i] = next(2.0f);
      sin[i] = next(2.0f);
    }
    const std::vector<int32_t> at = {7, 0, 3, 8, 2};
    DeviceBuffer ds(stacked.size() * 2), dqw(qw.size() * 2), dkw(kw.size() * 2), dcos(cos.size() * 4), dsin(sin.size() * 4), dat(at.size() * 4),
        datt(attended.size() * 2);
    copy_host_to_device(ds.data(), stacked.data(), stacked.size() * 2);
    copy_host_to_device(dqw.data(), qw.data(), qw.size() * 2);
    copy_host_to_device(dkw.data(), kw.data(), kw.size() * 2);
    copy_host_to_device(dcos.data(), cos.data(), cos.size() * 4);
    copy_host_to_device(dsin.data(), sin.data(), sin.size() * 4);
    copy_host_to_device(dat.data(), at.data(), at.size() * 4);
    copy_host_to_device(datt.data(), attended.data(), attended.size() * 2);
    const size_t q_bytes = static_cast<size_t>(rows * q_row) * 2, kv_bytes = static_cast<size_t>(rows * kv_row) * 2, cache_bytes = static_cast<size_t>(slots * kv_row) * 2;
    // the kernels one after the other
    DeviceBuffer q1(q_bytes), g1(q_bytes), k1(kv_bytes), v1(kv_bytes), keys1(cache_bytes), values1(cache_bytes), inv_q(static_cast<size_t>(rows * heads) * 4),
        inv_k(static_cast<size_t>(rows * kv_heads) * 4), gated1(q_bytes);
    zero_device(keys1.data(), cache_bytes);
    zero_device(values1.data(), cache_bytes);
    {
      uint16_t* const pieces[4] = {static_cast<uint16_t*>(q1.data()), static_cast<uint16_t*>(g1.data()), static_cast<uint16_t*>(k1.data()),
                                   static_cast<uint16_t*>(v1.data())};
      const int64_t widths[4] = {q_row, q_row, kv_row, kv_row};
      kernels::split_columns_bf16(static_cast<const uint16_t*>(ds.data()), rows, pieces, widths);
      kernels::row_inv_rms(pieces[0], static_cast<float*>(inv_q.data()), 1e-6f, rows * heads, hd);
      kernels::rms_norm_from_inv_bf16(pieces[0], static_cast<const float*>(inv_q.data()), static_cast<const uint16_t*>(dqw.data()), pieces[0], rows * heads, hd);
      kernels::row_inv_rms(pieces[2], static_cast<float*>(inv_k.data()), 1e-6f, rows * kv_heads, hd);
      kernels::rms_norm_from_inv_bf16(pieces[2], static_cast<const float*>(inv_k.data()), static_cast<const uint16_t*>(dkw.data()), pieces[2], rows * kv_heads, hd);
      kernels::partial_rotary_f32_bf16(pieces[0], static_cast<const float*>(dcos.data()), static_cast<const float*>(dsin.data()), rows, heads, hd, rot);
      kernels::partial_rotary_f32_bf16(pieces[2], static_cast<const float*>(dcos.data()), static_cast<const float*>(dsin.data()), rows, kv_heads, hd, rot);
      kernels::scatter_rows_bf16(static_cast<uint16_t*>(keys1.data()), static_cast<const int32_t*>(dat.data()), pieces[2], rows, kv_row);
      kernels::scatter_rows_bf16(static_cast<uint16_t*>(values1.data()), static_cast<const int32_t*>(dat.data()), pieces[3], rows, kv_row);
      kernels::mul_sigmoid_bf16(static_cast<const uint16_t*>(datt.data()), pieces[1], static_cast<uint16_t*>(gated1.data()), rows * q_row);
    }
    // in one launch, the gate where it lies
    DeviceBuffer q2(q_bytes), keys2(cache_bytes), values2(cache_bytes), gated2(q_bytes);
    zero_device(keys2.data(), cache_bytes);
    zero_device(values2.data(), cache_bytes);
    kernels::AttentionRows r;
    r.stacked = static_cast<const uint16_t*>(ds.data());
    r.pitch = pitch;
    r.q_offset = 0;
    r.k_offset = 2 * q_row;
    r.v_offset = 2 * q_row + kv_row;
    r.rows = rows;
    r.heads = heads;
    r.kv_heads = kv_heads;
    r.head_dim = hd;
    r.rot = rot;
    r.q_weight = static_cast<const uint16_t*>(dqw.data());
    r.k_weight = static_cast<const uint16_t*>(dkw.data());
    r.cos = static_cast<const float*>(dcos.data());
    r.sin = static_cast<const float*>(dsin.data());
    r.eps = 1e-6f;
    r.q_out = static_cast<uint16_t*>(q2.data());
    r.keys = static_cast<uint16_t*>(keys2.data());
    r.values = static_cast<uint16_t*>(values2.data());
    r.cache_at = static_cast<const int32_t*>(dat.data());
    kernels::attention_rows_bf16(r);
    kernels::mul_sigmoid_rows_bf16(static_cast<const uint16_t*>(datt.data()), static_cast<const uint16_t*>(ds.data()) + q_row, pitch,
                                   static_cast<uint16_t*>(gated2.data()), rows, q_row);
    size_t differ = 0;
    const auto compare = [&](const DeviceBuffer& one, const DeviceBuffer& two, size_t bytes) {
      std::vector<uint16_t> h1(bytes / 2), h2(bytes / 2);
      copy_device_to_host(h1.data(), one.data(), bytes);
      copy_device_to_host(h2.data(), two.data(), bytes);
      for (size_t i = 0; i < h1.size(); ++i) differ += h1[i] != h2[i];
    };
    compare(q1, q2, q_bytes);
    compare(keys1, keys2, cache_bytes);
    compare(values1, values2, cache_bytes);
    compare(gated1, gated2, q_bytes);
    report(differ == 0, "attention rows: norm, rotation and cache write in one launch == the kernels one after the other, rotated width " + std::to_string(rot) + " (" +
                            std::to_string(differ) + " values differ)");
  }
  // the norm of bf16 rows in one launch against the kernels of its steps: the rows as given and as a sum, out in place,
  // in an array of its own and in a wider one
  {
    size_t differ = 0;
    bool taken = true;
    for (const auto& shape : {std::array<int64_t, 2>{6, 5120}, std::array<int64_t, 2>{96, 256}, std::array<int64_t, 2>{3, 64}, std::array<int64_t, 2>{2, 16384}}) {
      const int64_t rows = shape[0], dim = shape[1], n = rows * dim;
      uint32_t state = 99u + static_cast<uint32_t>(dim);
      auto next = [&](float scale) {
        state = state * 1664525u + 1013904223u;
        return (static_cast<float>(state >> 8) / 16777216.0f - 0.5f) * scale;
      };
      std::vector<uint16_t> a(static_cast<size_t>(n)), b(a.size()), w(static_cast<size_t>(dim));
      for (size_t i = 0; i < a.size(); ++i) {
        a[i] = f32_to_bf16(next(i % 11 == 0 ? 50.0f : 5.0f));
        b[i] = f32_to_bf16(next(i % 17 == 0 ? 0.01f : 5.0f));
      }
      for (auto& v : w) v = f32_to_bf16(next(0.6f));
      const DeviceBuffer da = upload(a), db = upload(b), dw = upload(w);
      const float eps = 1e-6f;
      const auto codes = [&](const DeviceBuffer& buffer, size_t count) {
        std::vector<uint16_t> host(count);
        copy_device_to_host(host.data(), buffer.data(), count * 2);
        return host;
      };
      const auto p16 = [](const DeviceBuffer& buffer) { return static_cast<uint16_t*>(buffer.data()); };
      const auto c16 = [](const DeviceBuffer& buffer) { return static_cast<const uint16_t*>(buffer.data()); };
      // the steps: [a + b], the rows' inv-rms, the norm, [the copy into the wider array]
      DeviceBuffer inv(static_cast<size_t>(rows) * 4), y1(static_cast<size_t>(n) * 2), n1(static_cast<size_t>(n) * 2), s1(static_cast<size_t>(n) * 2),
          wide1(static_cast<size_t>(n) * 4), wide2(static_cast<size_t>(n) * 4);
      zero_device(wide1.data(), wide1.nbytes());
      zero_device(wide2.data(), wide2.nbytes());
      kernels::row_inv_rms(c16(da), static_cast<float*>(inv.data()), eps, rows, dim);
      kernels::rms_norm_from_inv_bf16(c16(da), static_cast<const float*>(inv.data()), c16(dw), p16(n1), rows, dim);
      kernels::copy_rows(p16(wide1) + dim, dim * 4, n1.data(), dim * 2, dim * 2, rows);
      kernels::add_bf16(c16(da), c16(db), p16(y1), n);
      kernels::row_inv_rms(c16(y1), static_cast<float*>(inv.data()), eps, rows, dim);
      kernels::rms_norm_from_inv_bf16(c16(y1), static_cast<const float*>(inv.data()), c16(dw), p16(s1), rows, dim);
      // one launch each
      DeviceBuffer n2(static_cast<size_t>(n) * 2), y2(static_cast<size_t>(n) * 2), s2(static_cast<size_t>(n) * 2), place = upload(a), sum_place = upload(a),
          s3(static_cast<size_t>(n) * 2);
      taken = taken && kernels::rms_norm_rows_bf16(c16(da), nullptr, nullptr, c16(dw), p16(n2), eps, rows, dim);
      taken = taken && kernels::rms_norm_rows_bf16(c16(da), nullptr, nullptr, c16(dw), p16(wide2) + dim, eps, rows, dim, 2 * dim);
      taken = taken && kernels::rms_norm_rows_bf16(c16(place), nullptr, nullptr, c16(dw), p16(place), eps, rows, dim);
      taken = taken && kernels::rms_norm_rows_bf16(c16(da), c16(db), p16(y2), c16(dw), p16(s2), eps, rows, dim);
      taken = taken && kernels::rms_norm_rows_bf16(c16(sum_place), c16(db), p16(sum_place), c16(dw), p16(s3), eps, rows, dim);
      cuda_synchronize();
      const auto count = [&](const std::vector<uint16_t>& one, const std::vector<uint16_t>& two) {
        for (size_t i = 0; i < one.size(); ++i) differ += one[i] != two[i];
      };
      const size_t all = static_cast<size_t>(n);
      count(codes(n1, all), codes(n2, all));
      count(codes(wide1, 2 * all), codes(wide2, 2 * all));
      count(codes(n1, all), codes(place, all));
      count(codes(y1, all), codes(y2, all));
      count(codes(s1, all), codes(s2, all));
      count(codes(y1, all), codes(sum_place, all));
      count(codes(s1, all), codes(s3, all));
    }
    DeviceBuffer odd(40 * 2 * 2);
    zero_device(odd.data(), odd.nbytes());
    const bool refused = !kernels::rms_norm_rows_bf16(static_cast<const uint16_t*>(odd.data()), nullptr, nullptr, static_cast<const uint16_t*>(odd.data()),
                                                     static_cast<uint16_t*>(odd.data()), 1e-6f, 2, 40);
    report(taken && differ == 0 && refused, "norm rows: one launch == the sum, the rows' scale and the norm one after the other (" + std::to_string(differ) +
                                                " codes differ; rows of 40 elements left to them: " + (refused ? "yes" : "no") + ")");
  }
  // the k largest logits of a row and their tokens against a sort on the host: larger first, of equal ones the lower
  // token; fp32 and bf16 logits, rows of equal values among them, a share's first token added
  {
    size_t differ = 0, cases = 0;
    for (const auto& shape : {std::array<int64_t, 3>{5, 124028, 32}, std::array<int64_t, 3>{3, 60000, 5}, std::array<int64_t, 3>{2, 1000, 32},
                              std::array<int64_t, 3>{1, 40, 32}}) {
      const int64_t rows = shape[0], vocab = shape[1], k = shape[2], first = 1000;
      uint32_t state = 7u + static_cast<uint32_t>(vocab);
      std::vector<float> z(static_cast<size_t>(rows * vocab));
      for (size_t i = 0; i < z.size(); ++i) {
        state = state * 1664525u + 1013904223u;
        const float v = (static_cast<float>(state >> 8) / 16777216.0f - 0.5f) * 30.0f;
        z[i] = (i / static_cast<size_t>(vocab)) % 2 == 1 ? std::round(v) : v;  // every other row: many equal values
      }
      std::vector<uint16_t> zb(z.size());
      for (size_t i = 0; i < z.size(); ++i) zb[i] = f32_to_bf16(z[i]);
      for (int wide = 0; wide < 2; ++wide) {
        const DeviceBuffer dz = wide ? upload(z) : upload(zb);
        DeviceBuffer values(static_cast<size_t>(rows * k) * 4), index(static_cast<size_t>(rows * k) * 4),
            scratch(static_cast<size_t>(kernels::top_rows_scratch_bytes(rows, k)));
        if (wide) {
          kernels::top_rows_f32(static_cast<const float*>(dz.data()), static_cast<float*>(values.data()), static_cast<int32_t*>(index.data()), rows, vocab, first, k,
                                scratch.data());
        } else {
          kernels::top_rows_bf16(static_cast<const uint16_t*>(dz.data()), static_cast<float*>(values.data()), static_cast<int32_t*>(index.data()), rows, vocab, first, k,
                                 scratch.data());
        }
        cuda_synchronize();
        std::vector<float> got_values(static_cast<size_t>(rows * k));
        std::vector<int32_t> got_index(got_values.size());
        copy_device_to_host(got_values.data(), values.data(), got_values.size() * 4);
        copy_device_to_host(got_index.data(), index.data(), got_index.size() * 4);
        for (int64_t r = 0; r < rows; ++r) {
          std::vector<std::pair<float, int32_t>> want(static_cast<size_t>(vocab));
          for (int64_t i = 0; i < vocab; ++i)
            want[static_cast<size_t>(i)] = {wide ? z[static_cast<size_t>(r * vocab + i)] : bf16_to_f32(zb[static_cast<size_t>(r * vocab + i)]), static_cast<int32_t>(i)};
          std::sort(want.begin(), want.end(), [](const auto& a, const auto& b) { return a.first > b.first || (a.first == b.first && a.second < b.second); });
          for (int64_t j = 0; j < k; ++j) {
            const size_t at = static_cast<size_t>(r * k + j);
            if (j < vocab) {
              differ += got_index[at] != want[static_cast<size_t>(j)].second + first || std::memcmp(&got_values[at], &want[static_cast<size_t>(j)].first, 4) != 0;
            } else {
              differ += got_index[at] != -1;
            }
          }
        }
        ++cases;
      }
    }
    report(differ == 0, "top rows: the k largest logits of a row and their tokens == a sort on the host, " + std::to_string(cases) + " cases (" + std::to_string(differ) +
                            " entries differ)");
  }
  // the fused activation: silu then the product, each rounded, in one pass
  {
    const int64_t count = 200000;
    std::vector<uint16_t> a(static_cast<size_t>(count)), b(a.size());
    uint32_t state = 12345u;
    for (size_t i = 0; i < a.size(); ++i) {
      state = state * 1664525u + 1013904223u;
      a[i] = f32_to_bf16((static_cast<float>(state >> 8) / 16777216.0f - 0.5f) * (i % 7 == 0 ? 60.0f : 6.0f));
      state = state * 1664525u + 1013904223u;
      b[i] = f32_to_bf16((static_cast<float>(state >> 8) / 16777216.0f - 0.5f) * 8.0f);
    }
    DeviceBuffer da(a.size() * 2), db(a.size() * 2), two(a.size() * 2), one(a.size() * 2);
    copy_host_to_device(da.data(), a.data(), a.size() * 2);
    copy_host_to_device(db.data(), b.data(), a.size() * 2);
    kernels::silu_bf16(static_cast<const uint16_t*>(da.data()), static_cast<uint16_t*>(two.data()), count);
    kernels::mul_bf16(static_cast<const uint16_t*>(two.data()), static_cast<const uint16_t*>(db.data()), static_cast<uint16_t*>(two.data()), count);
    kernels::silu_mul_bf16(static_cast<const uint16_t*>(da.data()), static_cast<const uint16_t*>(db.data()), static_cast<uint16_t*>(one.data()), count);
    std::vector<uint16_t> x(a.size()), y(a.size());
    copy_device_to_host(x.data(), two.data(), x.size() * 2);
    copy_device_to_host(y.data(), one.data(), y.size() * 2);
    size_t d = 0;
    for (size_t i = 0; i < x.size(); ++i) d += x[i] != y[i];
    report(d == 0, "activation: silu and the product in one pass == the two kernels (" + std::to_string(d) + " of 200000 codes differ)");
  }
  // noise
  {
    const int64_t count = 5000;
    DeviceBuffer words(static_cast<size_t>(count) * 4);
    kernels::sample_noise_words(0x0123456789abcdefull, (1ll << 33) + 77, static_cast<uint32_t*>(words.data()), count);
    std::vector<uint32_t> got(static_cast<size_t>(count));
    copy_device_to_host(got.data(), words.data(), got.size() * 4);
    size_t d = 0;
    for (int64_t i = 0; i < count; ++i) d += got[static_cast<size_t>(i)] != kernels::sample_noise_word_host(0x0123456789abcdefull, (1ll << 33) + 77, i);
    report(d == 0, "noise: the device's Philox words == the host's (" + std::to_string(d) + " of 5000 differ)");
    // the uniform variate of a word is strictly inside (0, 1), at the ends of the range above all: one that reaches 1
    // gives an infinite Gumbel variate, and over a large vocabulary some token then wins a draw a time in a hundred
    bool inside = true;
    float low = 1.0f, high = 0.0f;
    for (uint32_t w : {0u, 1u, 255u, 256u, 511u, 512u, 0x7fffffffu, 0x80000000u, 0xfffffdffu, 0xfffffe00u, 0xffffff00u, 0xffffffffu}) {
      const float u = kernels::sample_noise_uniform_host(w);
      inside = inside && u > 0.0f && u < 1.0f && std::isfinite(-std::log(-std::log(u)));
      low = std::min(low, u);
      high = std::max(high, u);
    }
    char text[160];
    std::snprintf(text, sizeof text, "noise: a word's uniform variate is inside (0, 1) at the ends of the range (%.3g .. 1 - %.3g)", low, 1.0 - static_cast<double>(high));
    report(inside, text);
  }
  // draws from one row of logits at many positions
  const int vocab = 60, rows = 40000;
  std::mt19937 rng(5);
  std::normal_distribution<float> normal(0.0f, 2.0f);
  std::vector<float> z(vocab);
  for (float& v : z) v = normal(rng);
  std::vector<float> logits(static_cast<size_t>(rows) * vocab);
  for (int r = 0; r < rows; ++r) std::copy(z.begin(), z.end(), logits.begin() + static_cast<size_t>(r) * vocab);
  std::vector<uint64_t> seed(static_cast<size_t>(rows), 42);
  std::vector<int64_t> position(static_cast<size_t>(rows));
  for (int r = 0; r < rows; ++r) position[static_cast<size_t>(r)] = 1000 + r;
  const std::vector<float> one(static_cast<size_t>(rows), 1.0f);
  auto draw = [&](const std::vector<float>& l, const std::vector<uint64_t>& s, const std::vector<int64_t>& p) {
    const DeviceBuffer dl = upload(l), ds = upload(s), dp = upload(p), dt = upload(std::vector<float>(p.size(), 1.0f));
    DeviceBuffer out(p.size() * 8);
    kernels::sample_gumbel_rows_f32(static_cast<const float*>(dl.data()), static_cast<const uint64_t*>(ds.data()), static_cast<const int64_t*>(dp.data()),
                                    static_cast<const float*>(dt.data()), static_cast<int64_t*>(out.data()), static_cast<int64_t>(p.size()), vocab);
    std::vector<int64_t> host(p.size());
    copy_device_to_host(host.data(), out.data(), host.size() * 8);
    return host;
  };
  const std::vector<int64_t> tokens = draw(logits, seed, position);
  {  // a row's columns cut over several blocks (a call of few rows, with scratch): the same draws
    size_t differ = 0;
    for (int64_t n : {int64_t{1}, int64_t{4}, int64_t{24}, int64_t{40}, static_cast<int64_t>(rows)}) {
      n = std::min<int64_t>(n, rows);
      const std::vector<float> l(logits.begin(), logits.begin() + static_cast<size_t>(n) * vocab);
      const std::vector<uint64_t> s(seed.begin(), seed.begin() + n);
      const std::vector<int64_t> p(position.begin(), position.begin() + n);
      const DeviceBuffer dl = upload(l), ds = upload(s), dp = upload(p), dt = upload(std::vector<float>(p.size(), 1.0f));
      DeviceBuffer out(p.size() * 8), scratch(static_cast<size_t>(kernels::sample_scratch_bytes(n)));
      kernels::sample_gumbel_rows_f32(static_cast<const float*>(dl.data()), static_cast<const uint64_t*>(ds.data()), static_cast<const int64_t*>(dp.data()),
                                      static_cast<const float*>(dt.data()), static_cast<int64_t*>(out.data()), n, vocab, scratch.data());
      std::vector<int64_t> host(p.size());
      copy_device_to_host(host.data(), out.data(), host.size() * 8);
      for (int64_t r = 0; r < n; ++r) differ += host[static_cast<size_t>(r)] != tokens[static_cast<size_t>(r)];
    }
    // and over a vocabulary of many columns a thread
    const int wide = 70001, few = 5;
    std::vector<float> l(static_cast<size_t>(few) * wide);
    for (float& v : l) v = normal(rng);
    const std::vector<uint64_t> s(few, 7);
    const std::vector<int64_t> p = {3, 99, 1000, 77777, 5};
    const DeviceBuffer dl = upload(l), ds = upload(s), dp = upload(p), dt = upload(std::vector<float>(p.size(), 0.7f));
    DeviceBuffer plain(p.size() * 8), cut(p.size() * 8), scratch(static_cast<size_t>(kernels::sample_scratch_bytes(few)));
    kernels::sample_gumbel_rows_f32(static_cast<const float*>(dl.data()), static_cast<const uint64_t*>(ds.data()), static_cast<const int64_t*>(dp.data()),
                                    static_cast<const float*>(dt.data()), static_cast<int64_t*>(plain.data()), few, wide);
    kernels::sample_gumbel_rows_f32(static_cast<const float*>(dl.data()), static_cast<const uint64_t*>(ds.data()), static_cast<const int64_t*>(dp.data()),
                                    static_cast<const float*>(dt.data()), static_cast<int64_t*>(cut.data()), few, wide, scratch.data());
    std::vector<int64_t> a(p.size()), b(p.size());
    copy_device_to_host(a.data(), plain.data(), a.size() * 8);
    copy_device_to_host(b.data(), cut.data(), b.size() * 8);
    for (size_t r = 0; r < a.size(); ++r) differ += a[r] != b[r];
    report(differ == 0, "draws: a row's columns over several blocks == one block a row (" + std::to_string(differ) + " draws differ)");
  }
  {  // the winner of a row on the device against the host's: the largest value, the lowest column among equals
    const int64_t wide = 5003, n = 9;
    std::vector<uint16_t> l(static_cast<size_t>(n * wide));
    std::vector<int64_t> want(static_cast<size_t>(n)), list(static_cast<size_t>(wide));
    for (int64_t i = 0; i < wide; ++i) list[static_cast<size_t>(i)] = 3 * i + 1;
    uint32_t state = 77u;
    for (int64_t r = 0; r < n; ++r) {
      // a few distinct values, so the largest is held by many columns of many threads; rows 0 and 1: every column equal
      float top = -INFINITY;
      for (int64_t i = 0; i < wide; ++i) {
        state = state * 1664525u + 1013904223u;
        const float v = r < 2 ? 1.5f : static_cast<float>((state >> 16) % (r < 5 ? 3u : 400u)) * 0.25f - 2.0f;
        l[static_cast<size_t>(r * wide + i)] = f32_to_bf16(v);
        if (v > top) {
          top = v;
          want[static_cast<size_t>(r)] = i;
        }
      }
    }
    const DeviceBuffer dl = upload(l), dlist = upload(list);
    DeviceBuffer plain(static_cast<size_t>(n) * 8), listed(static_cast<size_t>(n) * 8);
    kernels::argmax_rows_bf16(static_cast<const uint16_t*>(dl.data()), static_cast<int64_t*>(plain.data()), n, wide);
    kernels::argmax_listed_bf16(static_cast<const uint16_t*>(dl.data()), static_cast<const int64_t*>(dlist.data()), static_cast<int64_t*>(listed.data()), n, wide);
    std::vector<int64_t> a(static_cast<size_t>(n)), b(static_cast<size_t>(n));
    copy_device_to_host(a.data(), plain.data(), a.size() * 8);
    copy_device_to_host(b.data(), listed.data(), b.size() * 8);
    size_t differ = 0;
    for (int64_t r = 0; r < n; ++r) differ += (a[static_cast<size_t>(r)] != want[static_cast<size_t>(r)]) + (b[static_cast<size_t>(r)] != 3 * want[static_cast<size_t>(r)] + 1);
    report(differ == 0, "winners: the largest logit's column, the lowest among equals, as the host finds it (" + std::to_string(differ) + " of " + std::to_string(2 * n) + " differ)");
  }
  auto z_score = [&](double temperature) {
    std::vector<double> p(vocab);
    double m = z[0], sum = 0.0;
    for (float v : z) m = std::max<double>(m, v);
    for (int i = 0; i < vocab; ++i) sum += p[i] = std::exp((z[i] - m) / temperature);
    std::vector<double> count(vocab, 0.0);
    for (int64_t t : tokens) count[static_cast<size_t>(t)] += 1.0;
    double chi2 = 0.0, pooled_o = 0.0, pooled_e = 0.0;
    int df = -1;
    for (int i = 0; i < vocab; ++i) {
      const double e = p[i] / sum * rows;
      if (e < 20.0) {
        pooled_o += count[i];
        pooled_e += e;
      } else {
        chi2 += (count[i] - e) * (count[i] - e) / e;
        ++df;
      }
    }
    if (pooled_e > 0.0) {
      chi2 += (pooled_o - pooled_e) * (pooled_o - pooled_e) / pooled_e;
      ++df;
    }
    return (chi2 - df) / std::sqrt(2.0 * df);
  };
  char text[200];
  const double fit = z_score(1.0), other = z_score(1.3);
  std::snprintf(text, sizeof text, "draws: 40,000 tokens against the row's softmax z = %.2f (|z| < 5); against the softmax at temperature 1.3 z = %.1f (must exceed 20)", fit, other);
  report(std::fabs(fit) < 5.0 && other > 20.0, text);
  // address: the rows reversed, in two batches
  {
    std::vector<int64_t> rp(position.rbegin(), position.rend());
    const size_t half = rp.size() / 2;
    std::vector<float> l1(logits.begin(), logits.begin() + half * vocab), l2(logits.begin() + half * vocab, logits.end());
    std::vector<int64_t> p1(rp.begin(), rp.begin() + half), p2(rp.begin() + half, rp.end());
    std::vector<uint64_t> s1(half, 42), s2(rp.size() - half, 42);
    std::vector<int64_t> again = draw(l1, s1, p1);
    const std::vector<int64_t> second = draw(l2, s2, p2);
    again.insert(again.end(), second.begin(), second.end());
    std::reverse(again.begin(), again.end());
    size_t d = 0;
    for (size_t i = 0; i < tokens.size(); ++i) d += again[i] != tokens[i];
    report(d == 0, "address: the same (seed, position) rows in another order and batch (" + std::to_string(d) + " draws differ)");
  }
}

struct Generated {
  std::vector<int64_t> tokens;
  std::vector<float> log_probs;
  int steps = 0;
  std::vector<int32_t> head_ids;
  std::vector<float> head_log_probs;
};

}  // namespace

int main(int argc, char** argv) {
  try {
    sampler_checks();
    if (argc < 2) {
      std::printf("no checkpoint given: the generation checks are skipped\n");
      std::printf(failures ? "%d FAILED\n" : "all ok\n", failures);
      return failures ? 1 : 0;
    }
    const std::string dir = argv[1];
    const int64_t layers = argc > 2 ? std::atoll(argv[2]) : 0;
    const std::string profile_name = argc > 3 ? argv[3] : "bf16";
    const int64_t want = argc > 4 ? std::atoll(argv[4]) : 48;
    const qwen3_5::Profile profile = profile_name == "fp32_stream" ? qwen3_5::Profile::fp32_stream : qwen3_5::Profile::bf16;
    SafetensorsFile ref(dir + "/reference_float32.safetensors");
    const std::vector<int64_t> ids = ints(ref, "input_ids"), pos4 = ints(ref, "position_ids");
    const int64_t n = static_cast<int64_t>(ids.size());
    qwen3_5::Rollout rollout(dir, 2, 1024, layers, profile);
    qwen3_5::Decoder decoder(rollout);
    const int64_t vocab = rollout.config().vocab;
    std::printf("profile %s, prompt %lld tokens, %lld generated per stream\n", profile_name.c_str(), static_cast<long long>(n), static_cast<long long>(want));

    // Two streams over the same prompt with their own seeds. mode: 0 no drafts; 1 drafts all right; 2 all wrong;
    // 3 right with a third of them replaced. `truth` is the sequence without drafts (what a right draft is).
    auto generate = [&](int mode, const std::vector<uint64_t>& seeds, const std::vector<std::vector<int64_t>>& truth) {
      std::vector<qwen3_5::Stream> streams(2);
      std::vector<int64_t> prompt_pos;
      for (int axis = 1; axis < 4; ++axis) prompt_pos.insert(prompt_pos.end(), pos4.begin() + axis * n, pos4.begin() + axis * n + n - 1);
      for (int s = 0; s < 2; ++s) {
        rollout.reset(s);
        rollout.append({{s, n - 1, ids.data(), prompt_pos.data()}});
        streams[static_cast<size_t>(s)] = {s, seeds[static_cast<size_t>(s)], ids[static_cast<size_t>(n - 1)], pos4[static_cast<size_t>(n + n - 1)], {}};
      }
      std::vector<Generated> out(2);
      std::mt19937 rng(17 + mode);
      while (static_cast<int64_t>(out[0].tokens.size()) < want || static_cast<int64_t>(out[1].tokens.size()) < want) {
        std::vector<std::vector<int64_t>> drafts(2);
        for (size_t s = 0; s < 2; ++s) {
          for (int j = 0; mode != 0 && j < 3; ++j) {
            const size_t at = out[s].tokens.size() + static_cast<size_t>(j);
            int64_t token = at < truth[s].size() ? truth[s][at] : 0;
            if (mode == 2 || (mode == 3 && rng() % 3 == 0)) token = (token + 1 + static_cast<int64_t>(rng() % static_cast<unsigned>(vocab - 1))) % vocab;
            drafts[s].push_back(token);
          }
        }
        const std::vector<qwen3_5::Emitted> e = decoder.step(streams, drafts);
        for (size_t s = 0; s < 2; ++s) {
          out[s].tokens.insert(out[s].tokens.end(), e[s].tokens.begin(), e[s].tokens.end());
          out[s].log_probs.insert(out[s].log_probs.end(), e[s].log_probs.begin(), e[s].log_probs.end());
          out[s].head_ids.insert(out[s].head_ids.end(), e[s].head_ids.begin(), e[s].head_ids.end());
          out[s].head_log_probs.insert(out[s].head_log_probs.end(), e[s].head_log_probs.begin(), e[s].head_log_probs.end());
          ++out[s].steps;
        }
      }
      return out;
    };
    const std::vector<uint64_t> seeds = {1234, 987654321};
    const std::vector<Generated> plain = generate(0, seeds, {});
    // the drafts of the other modes guess the plain sequence: generate it past `want` so that every draft has a truth
    std::vector<std::vector<int64_t>> truth = {plain[0].tokens, plain[1].tokens};
    const char* names[] = {"", "all right", "all wrong", "a third wrong"};
    for (int mode = 1; mode <= 3; ++mode) {
      const std::vector<Generated> got = generate(mode, seeds, truth);
      size_t d = 0, compared = 0;
      double per_step = 0.0;
      for (size_t s = 0; s < 2; ++s) {
        const size_t m = std::min<size_t>(static_cast<size_t>(want), std::min(got[s].tokens.size(), plain[s].tokens.size()));
        for (size_t i = 0; i < m; ++i) {
          d += got[s].tokens[i] != plain[s].tokens[i];
          d += std::memcmp(&got[s].log_probs[i], &plain[s].log_probs[i], 4) != 0;
        }
        compared += m;
        per_step += static_cast<double>(got[s].tokens.size()) / got[s].steps / 2.0;
      }
      char text[200];
      std::snprintf(text, sizeof text, "drafts %s: tokens and log-probabilities == without drafts (%zu of %zu differ); %.2f tokens per step", names[mode], d,
                    2 * compared, per_step);
      report(d == 0 && compared == static_cast<size_t>(2 * want), text);
    }
    {  // the sampler's heads: they change no draw, drafts change none of them, and a head is the row's largest
      const size_t k = 8;
      rollout.set_heads(static_cast<int64_t>(k));
      const std::vector<Generated> with = generate(0, seeds, {}), drafted = generate(3, seeds, truth);
      rollout.set_heads(0);
      size_t d = 0, order = 0, inside = 0, mass = 0, compared = 0;
      for (size_t s = 0; s < 2; ++s) {
        const size_t m = static_cast<size_t>(want);
        for (size_t i = 0; i < m; ++i) {
          d += with[s].tokens[i] != plain[s].tokens[i] || std::memcmp(&with[s].log_probs[i], &plain[s].log_probs[i], 4) != 0;
          d += drafted[s].tokens[i] != plain[s].tokens[i];
          double sum = 0.0;
          for (size_t j = 0; j < k; ++j) {
            const size_t at = i * k + j;
            d += with[s].head_ids[at] != drafted[s].head_ids[at] || std::memcmp(&with[s].head_log_probs[at], &drafted[s].head_log_probs[at], 4) != 0;
            if (j > 0) {
              const bool sorted = with[s].head_log_probs[at - 1] > with[s].head_log_probs[at] ||
                                  (with[s].head_log_probs[at - 1] == with[s].head_log_probs[at] && with[s].head_ids[at - 1] < with[s].head_ids[at]);
              order += !sorted;
            }
            // the drawn token, when it is among them, with the log-probability the draw recorded
            if (with[s].head_ids[at] == with[s].tokens[i]) inside += std::memcmp(&with[s].head_log_probs[at], &with[s].log_probs[i], 4) != 0;
            sum += std::exp(static_cast<double>(with[s].head_log_probs[at]));
          }
          mass += !(sum <= 1.0 + 1e-4) || !(with[s].head_log_probs[i * k] >= with[s].log_probs[i]);
          ++compared;
        }
      }
      char text[260];
      std::snprintf(text, sizeof text,
                    "heads: draws unchanged and heads the same with drafts (%zu differ), each sorted (%zu not), the drawn token's entry == its log-probability "
                    "(%zu not), a head's mass at most 1 and its first at least the drawn token's (%zu not), over %zu tokens",
                    d, order, inside, mass, compared);
      report(d + order + inside + mass == 0 && compared == static_cast<size_t>(2 * want), text);

      // a stream's sequence given back as rows and scored: the sampled tokens' log-probabilities and, at the recorded
      // heads' tokens, the heads' (log_probs_at), as bits
      const size_t m = static_cast<size_t>(want);
      std::vector<int64_t> seq(ids.begin(), ids.end()), seq_pos;
      seq.insert(seq.end(), with[0].tokens.begin(), with[0].tokens.begin() + static_cast<long>(m) - 1);
      const size_t rows = seq.size();
      for (int axis = 1; axis < 4; ++axis) {
        for (int64_t i = 0; i < n; ++i) seq_pos.push_back(pos4[static_cast<size_t>(axis * n + i)]);
        for (size_t i = 1; i < m; ++i) seq_pos.push_back(pos4[static_cast<size_t>(n + n - 1)] + static_cast<int64_t>(i));
      }
      std::vector<int64_t> targets(seq.begin() + 1, seq.end()), at(rows * k, -1);
      targets.push_back(with[0].tokens[m - 1]);
      for (size_t i = 0; i < m; ++i)
        for (size_t j = 0; j < k; ++j) at[(static_cast<size_t>(n) - 1 + i) * k + j] = with[0].head_ids[i * k + j];
      rollout.reset(0);
      rollout.append({{0, static_cast<int64_t>(rows), seq.data(), seq_pos.data()}});
      const std::vector<float> scored = rollout.log_probs(targets), heads = rollout.log_probs_at(at, static_cast<int64_t>(k));
      size_t token_diff = 0, head_diff = 0, empty = 0;
      for (size_t i = 0; i < m; ++i) {
        const size_t r = static_cast<size_t>(n) - 1 + i;
        token_diff += std::memcmp(&scored[r], &with[0].log_probs[i], 4) != 0;
        for (size_t j = 0; j < k; ++j) head_diff += std::memcmp(&heads[r * k + j], &with[0].head_log_probs[i * k + j], 4) != 0;
      }
      for (size_t r = 0; r + 1 < static_cast<size_t>(n); ++r)
        for (size_t j = 0; j < k; ++j) empty += !(std::isinf(heads[r * k + j]) && heads[r * k + j] < 0);
      std::snprintf(text, sizeof text,
                    "scored again: the sampled tokens' log-probabilities (%zu of %zu differ) and the heads' at their tokens (%zu of %zu differ) == recorded; "
                    "no token: -inf (%zu not)",
                    token_diff, m, head_diff, m * k, empty);
      report(token_diff + head_diff + empty == 0, text);
    }
    {
      const std::vector<Generated> other = generate(0, {seeds[1], seeds[0]}, {});
      size_t same = 0;
      for (int64_t i = 0; i < want; ++i) same += other[0].tokens[static_cast<size_t>(i)] == plain[0].tokens[static_cast<size_t>(i)];
      size_t swapped = 0;
      for (int64_t i = 0; i < want; ++i) swapped += other[0].tokens[static_cast<size_t>(i)] != plain[1].tokens[static_cast<size_t>(i)];
      char text[200];
      std::snprintf(text, sizeof text, "control, the seeds exchanged: stream 0 repeats %zu of %lld of its old tokens (must be few) and differs from the other stream's old sequence in %zu (must be 0)",
                    same, static_cast<long long>(want), swapped);
      report(same < static_cast<size_t>(want) / 2 && swapped == 0, text);
    }
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 2;
  }
  std::printf(failures ? "%d FAILED\n" : "all ok\n", failures);
  return failures ? 1 : 0;
}
