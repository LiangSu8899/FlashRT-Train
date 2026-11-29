// Kernels that write a layout's rows where they are read instead of through a copy, against the path they stand for,
// bit for bit:
//   rope_rows_bf16: each source's rows roped straight into the joint [batch, J] layout == the rows copied into it, then
//     rope_bf16;
//   rope_backward_rows_bf16: each segment's rows of the joint layout's gradient straight into its own tensor ==
//     rope_backward_bf16 over the layout, then the rows copied out.
// Each comparison has a control that must differ (a source read one token off).
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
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
std::mt19937 rng(41);

std::vector<uint16_t> random_bf16(size_t n, float scale) {
  std::normal_distribution<float> normal(0.0f, scale);
  std::vector<uint16_t> out(n);
  for (auto& v : out) v = f32_to_bf16(normal(rng));
  return out;
}

struct Dev {
  DeviceBuffer buf;
  explicit Dev(size_t bytes) : buf(std::max<size_t>(bytes, 16)) {}
  template <typename T>
  T* as() { return static_cast<T*>(buf.data()); }
};

template <typename T>
Dev upload(const std::vector<T>& host) {
  Dev d(host.size() * sizeof(T));
  copy_host_to_device(d.buf.data(), host.data(), host.size() * sizeof(T));
  return d;
}

std::vector<uint16_t> download(Dev& d, size_t count) {
  std::vector<uint16_t> host(count);
  copy_device_to_host(host.data(), d.buf.data(), count * 2);
  return host;
}

void compare(const std::string& what, const std::vector<uint16_t>& got, const std::vector<uint16_t>& ref, bool must_differ) {
  size_t n = 0;
  for (size_t i = 0; i < got.size(); ++i) n += got[i] != ref[i];
  const bool ok = must_differ ? n > 0 : n == 0;
  std::printf("[%s] %-70s %zu of %zu differ\n", ok ? "PASS" : "FAIL", ((must_differ ? "control: " : "") + what).c_str(), n, got.size());
  if (!ok) ++failures;
}

// dst[b, dst_first + t] = src[b, src_first + t] for t < count, `width` elements a token
void copy_tokens(void* dst, int64_t dst_len, int64_t dst_first, const void* src, int64_t src_len, int64_t src_first, int64_t count, int64_t width,
                 int64_t batch) {
  kernels::copy_rows(static_cast<char*>(dst) + dst_first * width * 2, dst_len * width * 2, static_cast<const char*>(src) + src_first * width * 2,
                     src_len * width * 2, count * width * 2, batch);
}

// The joint layout of the step: a prefix of P tokens and `blocks` blocks of S tokens.
void test_rope_rows(int64_t B, int64_t P, int64_t S, int64_t blocks, int64_t heads) {
  const int64_t HD = 256, J = P + blocks * S, W = heads * HD;
  const auto cos = random_bf16(B * J * HD, 0.7f), sin = random_bf16(B * J * HD, 0.7f);
  std::vector<std::vector<uint16_t>> src;
  src.push_back(random_bf16(B * P * W, 1.0f));
  for (int64_t k = 0; k < blocks; ++k) src.push_back(random_bf16(B * S * W, 1.0f));
  Dev dc = upload(cos), ds = upload(sin), all(B * J * W * 2), ref(B * J * W * 2), got(B * J * W * 2), ctl(B * J * W * 2);
  std::vector<Dev> dsrc;
  for (const auto& v : src) dsrc.push_back(upload(v));
  // the copy path
  copy_tokens(all.as<uint16_t>(), J, 0, dsrc[0].as<uint16_t>(), P, 0, P, W, B);
  for (int64_t k = 0; k < blocks; ++k) copy_tokens(all.as<uint16_t>(), J, P + k * S, dsrc[1 + k].as<uint16_t>(), S, 0, S, W, B);
  kernels::rope_bf16(all.as<uint16_t>(), dc.as<uint16_t>(), ds.as<uint16_t>(), ref.as<uint16_t>(), B, J, heads, HD);
  // rows straight into the layout; the control reads the prefix one token on
  bool launched = kernels::rope_rows_bf16(dsrc[0].as<uint16_t>(), P, 0, dc.as<uint16_t>(), ds.as<uint16_t>(), got.as<uint16_t>(), J, 0, B, P, heads, HD);
  for (int64_t k = 0; k < blocks; ++k) {
    launched &= kernels::rope_rows_bf16(dsrc[1 + k].as<uint16_t>(), S, 0, dc.as<uint16_t>(), ds.as<uint16_t>(), got.as<uint16_t>(), J, P + k * S, B, S, heads,
                                        HD);
  }
  copy_tokens(ctl.as<uint16_t>(), J, 0, got.as<uint16_t>(), J, 0, J, W, B);
  launched &= kernels::rope_rows_bf16(dsrc[0].as<uint16_t>(), P, 1, dc.as<uint16_t>(), ds.as<uint16_t>(), ctl.as<uint16_t>(), J, 0, B, P - 1, heads, HD);
  char form[96];
  std::snprintf(form, sizeof form, "B=%lld P=%lld S=%lld blocks=%lld heads=%lld", (long long)B, (long long)P, (long long)S, (long long)blocks, (long long)heads);
  if (!launched) {
    std::printf("[FAIL] rope_rows_bf16 %s: not launched\n", form);
    ++failures;
    return;
  }
  compare(std::string("rope rows into the layout ") + form, download(got, B * J * W), download(ref, B * J * W), false);
  compare(std::string("rope rows, the prefix read one token on ") + form, download(ctl, B * J * W), download(ref, B * J * W), true);

  // backward: the layout's gradient, then each segment's rows
  const auto grad = random_bf16(B * J * W, 0.1f);
  Dev dg = upload(grad), gall(B * J * W * 2);
  kernels::rope_backward_bf16(dg.as<uint16_t>(), dc.as<uint16_t>(), ds.as<uint16_t>(), gall.as<uint16_t>(), B, J, heads, HD);
  for (int64_t k = 0; k <= blocks; ++k) {
    const int64_t first = k == 0 ? 0 : P + (k - 1) * S, len = k == 0 ? P : S;
    Dev seg_ref(B * len * W * 2), seg(B * len * W * 2), seg_ctl(B * len * W * 2);
    copy_tokens(seg_ref.as<uint16_t>(), len, 0, gall.as<uint16_t>(), J, first, len, W, B);
    bool ok = kernels::rope_backward_rows_bf16(dg.as<uint16_t>(), J, first, dc.as<uint16_t>(), ds.as<uint16_t>(), seg.as<uint16_t>(), len, 0, B, len, heads, HD);
    ok &= kernels::rope_backward_rows_bf16(dg.as<uint16_t>(), J, first + 1, dc.as<uint16_t>(), ds.as<uint16_t>(), seg_ctl.as<uint16_t>(), len, 0, B,
                                           len - 1, heads, HD);
    const std::string what = std::string(k == 0 ? "prefix" : "block") + " rows of the gradient " + form;
    if (!ok) {
      std::printf("[FAIL] rope_backward_rows_bf16 %s: not launched\n", what.c_str());
      ++failures;
      continue;
    }
    compare("rope backward, " + what, download(seg, B * len * W), download(seg_ref, B * len * W), false);
    auto c = download(seg_ctl, B * len * W);
    compare("rope backward one token on, " + what, c, download(seg_ref, B * len * W), true);
  }
}

}  // namespace

int main() {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  test_rope_rows(2, 968, 50, 1, 8);   // q: the step's layout, one block
  test_rope_rows(2, 968, 50, 1, 1);   // k
  test_rope_rows(3, 776, 50, 2, 8);   // two blocks
  test_rope_rows(1, 40, 10, 2, 1);
  std::printf("direct rows %s (%d failures)\n", failures == 0 ? "OK" : "FAILED", failures);
  return failures == 0 ? 0 : 1;
}
