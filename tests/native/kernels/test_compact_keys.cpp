// A sample's keys compact for the stated attention (native/kernels/compact_keys.cu), against the host, bit for bit:
//   - the compact index of a mask (compact_keys_u8): masks whose valid columns lead, have a gap (an absent camera in
//     the middle), lack the first block, are scattered; a limit below the width;
//   - rows gathered by it (gather_rows_index): every valid row in order, the rows behind the count not written;
//   - the stated attention over the gathered keys (and the action rows copied behind them) against the attention over
//     keys compacted on the host: out, w and l the same bits;
//   - the probabilities placed back by rank (attention_probs_by_rank, the attention's own counts) against p = w / l on
//     the host at every column of the layout, fp32 and bf16.
// Controls that must differ: the identity layout's ranks, the rows in place, the attention without the gather, the
// leading layout's probabilities for a sample with gaps (and the same bits as attention_stated_probs where the valid
// columns lead), the probabilities by rank given the gathered keys' counts without the tail.
// Usage: test_compact_keys
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <utility>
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

struct Result {
  std::vector<uint16_t> out, w;
  std::vector<float> l;
};

// The keys of samples whose valid columns have gaps. P prefix columns a sample (their mask rows `pitch` bytes, valid
// below `limit`), S action rows behind them; `rows` query rows a sample.
void check_gaps() {
  const int64_t B = 4, P = 200, pitch = 256, S = 24, K_A = P + S, HD = 256, rows = 40;
  const int64_t K_P = 232;  // the step's key pitch: a multiple of 8 above K_A
  std::vector<uint8_t> mask(B * pitch, 0);
  std::mt19937_64 rng(77);
  for (int64_t c = 0; c < 150; ++c) mask[0 * pitch + c] = 1;                   // the valid columns lead (padded text behind)
  for (int64_t c = 0; c < P; ++c) mask[1 * pitch + c] = c < 64 || (c >= 128 && c < 180);  // a block absent in the middle
  for (int64_t c = 64; c < 190; ++c) mask[2 * pitch + c] = rng() % 9 != 0;     // the first block absent, holes in the rest
  for (int64_t c = 0; c < P; ++c) mask[3 * pitch + c] = rng() % 2;             // scattered
  for (int64_t b = 0; b < B; ++b)
    for (int64_t c = P; c < pitch; ++c) mask[b * pitch + c] = 1;               // past the limit: not columns of the prefix
  // the host's compact index
  std::vector<int32_t> index(B * P, -1), rank(B * P, -1), count(B, 0);
  for (int64_t b = 0; b < B; ++b)
    for (int64_t c = 0; c < P; ++c)
      if (mask[b * pitch + c]) {
        rank[b * P + c] = count[b];
        index[b * P + count[b]++] = static_cast<int32_t>(c);
      }
  const Dev<uint8_t> d_mask(mask);
  Dev<int32_t> d_index(B * P), d_rank(B * P), d_count(B);
  kernels::compact_keys_u8(d_mask.ptr(), pitch, P, d_index.ptr(), d_rank.ptr(), P, d_count.ptr(), B);
  const auto g_index = d_index.download(), g_rank = d_rank.download(), g_count = d_count.download();
  expect(g_index == index && g_rank == rank && g_count == count,
         "compact keys: index, rank and count of 4 masks (leading, a gap, the first block absent, scattered) equal the host's");
  {
    size_t identity_differs = 0;
    for (int64_t b = 0; b < B; ++b)
      for (int64_t c = 0; c < P; ++c) identity_differs += g_rank[b * P + c] != (c < g_count[b] ? c : -1);
    expect(identity_differs > 0, "control: the identity layout (the valid columns leading) is another rank for " + std::to_string(identity_differs) +
                                     " columns");
  }
  {  // a limit below the width: the columns behind it are not valid, and the index ends with -1
    const int64_t width = 224, limit = 180;
    Dev<int32_t> i2(B * width), r2(B * width), c2(B);
    kernels::compact_keys_u8(d_mask.ptr(), pitch, limit, i2.ptr(), r2.ptr(), width, c2.ptr(), B);
    const auto hi = i2.download(), hr = r2.download(), hc = c2.download();
    bool ok = true;
    for (int64_t b = 0; b < B; ++b) {
      int32_t n = 0;
      for (int64_t c = 0; c < width; ++c) {
        const bool valid = c < limit && mask[b * pitch + c];
        ok = ok && hr[b * width + c] == (valid ? n : -1);
        if (valid) ok = ok && hi[b * width + n++] == c;
      }
      ok = ok && hc[b] == n;
      for (int64_t j = n; j < width; ++j) ok = ok && hi[b * width + j] == -1;
    }
    expect(ok, "compact keys: a limit below the width (180 of 224 columns)");
  }

  // the keys and values in the step's layout: P prefix rows, then S action rows
  const auto k_full = normal_bf16(B * K_A * HD, 1.0f, 81), v_full = normal_bf16(B * K_A * HD, 1.0f, 82);
  const auto q = normal_bf16(B * rows * HD, 1.0f, 83);
  const Dev<uint16_t> dk(k_full), dv(v_full), dq(q);
  // gathered on the device: the valid prefix rows in order, the action rows right behind them
  const uint16_t kSentinel = 0x7fc1;
  Dev<uint16_t> kc(std::vector<uint16_t>(B * K_A * HD, kSentinel)), vc(std::vector<uint16_t>(B * K_A * HD, kSentinel));
  for (const auto& [dst, src] : {std::pair<const Dev<uint16_t>*, const Dev<uint16_t>*>{&kc, &dk}, {&vc, &dv}}) {
    kernels::gather_rows_index(dst->ptr(), K_A, src->ptr(), K_A, d_index.ptr(), P, d_count.ptr(), P, HD * 2, B);
  }
  {
    const auto got = kc.download();
    size_t wrong = 0, in_place_differs = 0, untouched = 0;
    for (int64_t b = 0; b < B; ++b)
      for (int64_t j = 0; j < K_A; ++j) {
        const uint16_t* row = &got[(b * K_A + j) * HD];
        if (j < count[b]) {
          wrong += std::memcmp(row, &k_full[(b * K_A + index[b * P + j]) * HD], HD * 2) != 0;
          in_place_differs += std::memcmp(row, &k_full[(b * K_A + j) * HD], HD * 2) != 0;
        } else {
          untouched += std::all_of(row, row + HD, [&](uint16_t x) { return x == kSentinel; });
        }
      }
    size_t behind = 0;
    for (int64_t b = 0; b < B; ++b) behind += K_A - count[b];
    expect(wrong == 0 && untouched == behind, "gather: every sample's valid rows in order (" + std::to_string(wrong) + " wrong), the rows behind not written");
    expect(in_place_differs > 0, "control: the rows in place are other rows for " + std::to_string(in_place_differs) + " of the valid ones");
  }
  std::vector<int32_t> count_s(B);
  for (int64_t b = 0; b < B; ++b) count_s[b] = count[b] + static_cast<int32_t>(S);
  const Dev<int32_t> d_count_s(count_s);
  for (const auto& [dst, src] : {std::pair<const Dev<uint16_t>*, const Dev<uint16_t>*>{&kc, &dk}, {&vc, &dv}}) {
    kernels::copy_rows_at(dst->ptr(), K_A, src->ptr() + P * HD, K_A, d_count.ptr(), S, HD * 2, B);
  }
  // compacted on the host
  std::vector<uint16_t> kh(B * K_A * HD, 0), vh(B * K_A * HD, 0);
  for (int64_t b = 0; b < B; ++b)
    for (int64_t j = 0; j < count_s[b]; ++j) {
      const int64_t from = j < count[b] ? index[b * P + j] : P + (j - count[b]);
      std::memcpy(&kh[(b * K_A + j) * HD], &k_full[(b * K_A + from) * HD], HD * 2);
      std::memcpy(&vh[(b * K_A + j) * HD], &v_full[(b * K_A + from) * HD], HD * 2);
    }
  const Dev<uint16_t> dkh(kh), dvh(vh);
  std::string why;
  if (!kernels::attention_stated_supported(&why)) {  // the gathers above are every target's; the attention below is the stated one
    std::printf("[SKIP] the attention over the gathered keys and its probabilities: %s\n", why.c_str());
    return;
  }
  const float scale = 1.0f / std::sqrt(static_cast<float>(HD));
  const auto attend = [&](const Dev<uint16_t>& k, const Dev<uint16_t>& v, const Dev<int32_t>& n, Result* r) {
    Dev<uint16_t> out(B * rows * HD), w(B * rows * K_P);
    Dev<float> l(B * rows);
    kernels::zero_bytes(w.ptr(), static_cast<int64_t>(w.count * 2));
    kernels::attention_stated_bf16(dq.ptr(), k.ptr(), v.ptr(), out.ptr(), n.ptr(), w.ptr(), l.ptr(), nullptr, K_P, scale, B, 1, rows, HD, rows * HD,
                                   K_A * HD);
    r->out = out.download(), r->w = w.download(), r->l = l.download();
  };
  Result gathered, host, in_place;
  attend(kc, vc, d_count_s, &gathered);
  attend(dkh, dvh, d_count_s, &host);
  attend(dk, dv, d_count_s, &in_place);  // the step's layout read as if its valid keys led
  expect(gathered.out == host.out && gathered.w == host.w && gathered.l == host.l,
         "attention over the gathered keys: out, w and l the bits of the attention over the keys compacted on the host");
  {
    size_t differs = 0;
    for (size_t i = 0; i < host.out.size(); ++i) differs += in_place.out[i] != host.out[i];
    expect(differs > 0, "control: the attention without the gather is other bits in " + std::to_string(differs) + " output elements");
  }
  // the probabilities in the step's layout: prefix column c the compact key rank[c], the action rows from column P on
  const int64_t P32 = K_P;
  const auto probs = [&](const int32_t* ranks, std::vector<float>* p32, std::vector<uint16_t>* p16, const Dev<int32_t>& counts) {
    const Dev<uint16_t> w(gathered.w);
    const Dev<float> l(gathered.l);
    Dev<float> dp32(B * rows * P32);
    Dev<uint16_t> dp16(B * rows * K_P);
    if (ranks) {  // the attention's counts: the gathered keys and the S behind them
      kernels::attention_probs_by_rank(w.ptr(), l.ptr(), counts.ptr(), ranks, dp32.ptr(), dp16.ptr(), B, rows, K_P, P32, K_P, S, P, rows, 0);
    } else {
      kernels::attention_stated_probs(w.ptr(), l.ptr(), counts.ptr(), dp32.ptr(), dp16.ptr(), B, rows, K_P, P32, K_P, S, P, rows, 0);
    }
    *p32 = dp32.download(), *p16 = dp16.download();
  };
  std::vector<float> p32, p32_plain, p32_prefix_count;
  std::vector<uint16_t> p16, p16_plain, p16_prefix_count;
  probs(d_rank.ptr(), &p32, &p16, d_count_s);
  probs(nullptr, &p32_plain, &p16_plain, d_count);         // attention_stated_probs: the count of the keys the tail follows
  probs(d_rank.ptr(), &p32_prefix_count, &p16_prefix_count, d_count);  // control: the counts without the tail
  size_t wrong = 0, plain_wrong = 0, plain_differs_leading = 0, prefix_count_differs = 0;
  for (int64_t b = 0; b < B; ++b)
    for (int64_t r = 0; r < rows; ++r)
      for (int64_t c = 0; c < P32; ++c) {
        int64_t key = -1;
        if (c < P) key = rank[b * P + c];
        else if (c < P + S) key = count[b] + (c - P);
        const size_t row = static_cast<size_t>(b * rows + r);
        const float want = key >= 0 ? bf16_to_f32(gathered.w[row * K_P + key]) / gathered.l[row] : 0.0f;
        const size_t at = row * P32 + c;
        wrong += std::memcmp(&p32[at], &want, 4) != 0 || p16[row * K_P + c] != f32_to_bf16(want);
        prefix_count_differs += std::memcmp(&p32_prefix_count[at], &want, 4) != 0;
        const bool differs = std::memcmp(&p32_plain[at], &want, 4) != 0;
        if (b == 0) plain_differs_leading += differs;
        else plain_wrong += differs;
      }
  expect(wrong == 0, "probabilities with the ranks: p = w / l at every column of the step's layout, fp32 and bf16, bit for bit (" + std::to_string(wrong) +
                         " differ)");
  expect(plain_differs_leading == 0, "attention_stated_probs (the leading layout) gives these bits where the valid columns lead");
  expect(plain_wrong > 0, "control: the leading layout for a sample with gaps is another layout in " + std::to_string(plain_wrong) + " columns");
  expect(prefix_count_differs > 0, "control: counts without the tail keys put other keys at the tail's columns in " +
                                       std::to_string(prefix_count_differs) + " columns");
}

}  // namespace

int main() {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  check_gaps();
  std::printf("%s\n", failures == 0 ? "COMPACT_KEYS PASS" : "COMPACT_KEYS FAIL");
  return failures == 0 ? 0 : 1;
}
