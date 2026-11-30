// The softmax attention of stated arithmetic (kernels/shared_arith/attention.cuh) behind the engine's launch
// conventions, and what the step needs around it: the probabilities in the step's key layout from the kernel's
// weights, and rows copied to per-sample positions (a sample's keys kept compact).
#include "kernels/common.cuh"

#include "kernels/shared_arith/attention.cuh"

namespace flashrt_train::kernels {

namespace {

// p = w / l (the quotient rounded to nearest) of every query row, laid out over the step's key columns: a compact key
// index below the sample's `count` is its own column; the `tail` keys behind it are the columns tail_col .. (a
// sample's action rows behind its valid prefix keys); every other column is zero. p32 gets the fp32 quotient, probs
// (optional) its bf16 rounding; a sample's rows land at rows dst_row0 .. of its dst_rows in both.
__global__ void k_stated_probs(const uint16_t* w, const float* l, const int32_t* counts, float* p32, uint16_t* probs, int64_t rows, int64_t w_pitch,
                               int64_t p32_pitch, int64_t k_pitch, int64_t tail, int64_t tail_col, int64_t dst_rows, int64_t dst_row0, int64_t n) {
  const int64_t i = FRT_INDEX();
  if (i >= n) return;
  const int64_t col = i % p32_pitch, r = i / p32_pitch, b = r / rows;
  const int64_t dst = b * dst_rows + dst_row0 + r % rows;  // the row in the destination tensors
  const int64_t count = counts[b];
  int64_t key = -1;
  if (col < count) {
    key = col;
  } else if (col >= tail_col && col < tail_col + tail) {
    key = count + (col - tail_col);
  }
  float p = 0.0f;
  if (key >= 0 && key < w_pitch) p = shared_arith::div_rn(bf16_load(w[r * w_pitch + key]), l[r]);
  p32[dst * p32_pitch + col] = p;
  if (probs && col < k_pitch) probs[dst * k_pitch + col] = shared_arith::bf16_round(p);
}

// dst[b, at[b] + t, :] = src[b, t, :] for t < len: rows of `width` bytes (a multiple of 16) to a per-sample position.
__global__ void k_copy_rows_at(char* dst, int64_t dst_len, const char* src, int64_t src_len, const int32_t* at, int64_t len, int64_t width, int64_t n) {
  const int64_t i = FRT_INDEX();
  if (i >= n) return;
  const int64_t pieces = width / 16, piece = i % pieces, t = (i / pieces) % len, b = i / (pieces * len);
  const uint4 v = *reinterpret_cast<const uint4*>(src + (b * src_len + t) * width + piece * 16);
  *reinterpret_cast<uint4*>(dst + (b * dst_len + at[b] + t) * width + piece * 16) = v;
}

// out[b] = the number of leading nonzero bytes among the first `limit` of row b.
__global__ void k_leading_count(const uint8_t* rows, int64_t pitch, int64_t limit, int32_t* out, int64_t n) {
  const int64_t b = FRT_INDEX();
  if (b >= n) return;
  int32_t count = 0;
  while (count < limit && rows[b * pitch + count]) ++count;
  out[b] = count;
}

__global__ void k_add_to_counts(const int32_t* in, int32_t* out, int32_t add, int64_t n) {
  const int64_t i = FRT_INDEX();
  if (i < n) out[i] = in[i] + add;
}

}  // namespace

namespace {

// Whether this device runs the stated attention's kernels: the launch's own choice at a head of 256 (a block a tile of
// 32 rows where there are no thread block clusters) takes its shared memory a block. Asked once a device.
bool stated_supported_on(int device, std::string* why) {
  int current = 0;
  cudaGetDevice(&current);
  if (current != device) cudaSetDevice(device);
  const bool ok = shared_arith::attention_launch_available<256>(0, 0);
  if (current != device) cudaSetDevice(current);
  if (!ok && why) {
    int major = 0, minor = 0, optin = 0;
    cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device);
    cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device);
    cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, device);
    const size_t need = shared_arith::attention_detail::WalkPlan<256, shared_arith::kSegmentKeys, 2, 4, 1>::kBytes;
    *why = "the stated attention needs " + std::to_string(need / 1024) + " KiB of shared memory a block (" +
           std::to_string(shared_arith::kSegmentKeys) + " keys and values of 256 columns and 32 rows); this device (compute capability " +
           std::to_string(major) + "." + std::to_string(minor) + ") has " + std::to_string(optin / 1024) + " KiB";
  }
  return ok;
}

void launch_stated(shared_arith::AttentionArgs& a, const uint16_t* q, const uint16_t* k, const uint16_t* v, uint16_t* out, const int32_t* counts,
                   float scale, int64_t groups, int64_t minor, int64_t rows, int64_t head_dim, int64_t q_group, int64_t kv_group, bool pairs,
                   const char* name, int padded_head_dim = 0) {
  {
    static signed char known[64] = {};  // 0 not asked, 1 runs here, -1 does not
    int device = 0;
    if (cudaGetDevice(&device) != cudaSuccess || device < 0 || device >= 64) device = 0;
    if (known[device] == 0) known[device] = stated_supported_on(device, nullptr) ? 1 : -1;
    if (known[device] < 0) {
      std::string why;
      stated_supported_on(device, &why);
      throw std::runtime_error(std::string(name) + ": " + why + " (FRT_TRAIN_JOINT_ATTENTION=products is the library's attention)");
    }
  }
  a.pairs = pairs ? 1 : 0;
  a.q = q, a.k = k, a.v = v, a.out = out, a.counts = counts;
  a.q_group = q_group, a.kv_group = kv_group;
  a.groups = static_cast<int>(groups), a.minor = static_cast<int>(minor), a.rows = static_cast<int>(rows), a.head_dim = static_cast<int>(head_dim);
  a.c = shared_arith::scale_log2e(scale);
  const ::flashrt_train::profile::Scope scope("op:", a.w_out ? "attention_stated_w" : "attention_stated", groups * minor * rows);
  const cudaStream_t stream = static_cast<cudaStream_t>(::flashrt_train::compute_stream());
  cudaError_t err = cudaErrorInvalidValue;
  if (padded_head_dim == 64) {
    if (head_dim <= 64) err = shared_arith::attention<64>(a, stream);
  } else if (head_dim > 80 && head_dim <= 256) {
    err = shared_arith::attention<256>(a, stream);
  } else if (head_dim <= 80) {
    err = shared_arith::attention<80>(a, stream);
  }
  if (err != cudaSuccess) throw std::runtime_error(std::string(name) + ": " + cudaGetErrorName(err));
}

}  // namespace

void attention_stated_bf16(const uint16_t* q, const uint16_t* k, const uint16_t* v, uint16_t* out, const int32_t* counts, uint16_t* w_out,
                           float* l_out, float* t_out, int64_t w_pitch, float scale, int64_t groups, int64_t minor, int64_t rows, int64_t head_dim,
                           int64_t q_group, int64_t kv_group, bool pairs) {
  if (groups <= 0 || rows <= 0) return;
  shared_arith::AttentionArgs a;
  a.w_out = w_out, a.l_out = l_out, a.t_out = t_out;
  a.w_pitch = static_cast<int>(w_pitch);
  launch_stated(a, q, k, v, out, counts, scale, groups, minor, rows, head_dim, q_group, kv_group, pairs, "attention_stated_bf16");
}

void attention_stated_bf16_view(const uint16_t* q, const uint16_t* k, const uint16_t* v, uint16_t* out, const int32_t* counts, uint16_t* w_out,
                                float* l_out, float* t_out, float* m_out, float* l_seg, float* a_seg, int64_t w_pitch, int64_t seg_pitch, float scale,
                                int64_t groups, int64_t minor, int64_t rows, int64_t head_dim, int64_t q_group, int64_t kv_group, bool pairs, int spread,
                                int block_rows, int padded_head_dim) {
  if (groups <= 0 || rows <= 0) return;
  shared_arith::AttentionArgs a;
  a.w_out = w_out, a.l_out = l_out, a.t_out = t_out, a.m_out = m_out, a.ls_out = l_seg, a.a_out = a_seg;
  a.w_pitch = static_cast<int>(w_pitch), a.seg_pitch = static_cast<int>(seg_pitch);
  a.spread = spread, a.block_rows = block_rows;
  launch_stated(a, q, k, v, out, counts, scale, groups, minor, rows, head_dim, q_group, kv_group, pairs, "attention_stated_bf16_view", padded_head_dim);
}

bool attention_stated_supported(std::string* why) {
  int device = 0;
  if (cudaGetDevice(&device) != cudaSuccess) {
    if (why) *why = "no CUDA device";
    return false;
  }
  return stated_supported_on(device, why);
}

bool attention_stated_launch_available(int64_t head_dim, int spread, int block_rows, int padded_head_dim) {
  // the kernels launch_stated takes for these columns
  if (padded_head_dim == 64) return head_dim <= 64 && shared_arith::attention_launch_available<64>(spread, block_rows);
  if (head_dim > 80) return head_dim <= 256 && shared_arith::attention_launch_available<256>(spread, block_rows);
  return shared_arith::attention_launch_available<80>(spread, block_rows);
}

int64_t attention_stated_walk_recomputed() { return shared_arith::attention_walk_recomputed_launches(); }

void attention_stated_probs(const uint16_t* w, const float* l, const int32_t* counts, float* p32, uint16_t* probs, int64_t batch, int64_t rows,
                            int64_t w_pitch, int64_t p32_pitch, int64_t k_pitch, int64_t tail, int64_t tail_col, int64_t dst_rows, int64_t dst_row0) {
  FRT_LAUNCH(k_stated_probs, batch * rows * p32_pitch, w, l, counts, p32, probs, rows, w_pitch, p32_pitch, k_pitch, tail, tail_col, dst_rows, dst_row0);
}

void copy_rows_at(void* dst, int64_t dst_len, const void* src, int64_t src_len, const int32_t* at, int64_t len, int64_t width, int64_t batch) {
  if (width % 16 != 0) throw std::runtime_error("copy_rows_at: the row width must be a multiple of 16 bytes");
  FRT_LAUNCH(k_copy_rows_at, batch * len * (width / 16), static_cast<char*>(dst), dst_len, static_cast<const char*>(src), src_len, at, len, width);
}

void add_to_counts(const int32_t* in, int32_t* out, int32_t add, int64_t n) { FRT_LAUNCH(k_add_to_counts, n, in, out, add); }

void leading_count_u8(const uint8_t* rows, int64_t pitch, int64_t limit, int32_t* out, int64_t batch) {
  FRT_LAUNCH(k_leading_count, batch, rows, pitch, limit, out);
}

}  // namespace flashrt_train::kernels
