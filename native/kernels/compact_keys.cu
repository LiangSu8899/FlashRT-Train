// A sample's keys compact for the stated attention (kernels/shared_arith/attention.cuh reads a sample's first `count`
// keys): its valid key columns as an index from its mask, its rows gathered by that index, and the attention's
// probabilities placed back in the layout the keys came from.
#include "kernels/common.cuh"

#include "kernels/shared_arith/ops.cuh"

namespace flashrt_train::kernels {

namespace {

// One warp a sample, 32 columns a step: a column's position among the valid ones is the number of valid columns before
// it (the step's ballot below its lane, plus the steps before). n is a whole number of warps: a warp leaves or stays as
// one.
__global__ void k_compact_keys(const uint8_t* mask, int64_t pitch, int64_t limit, int32_t* index, int32_t* rank, int64_t width, int32_t* count, int64_t n) {
  const int64_t i = FRT_INDEX();
  if (i >= n) return;
  const int64_t b = i / 32;
  const int lane = static_cast<int>(i % 32);
  const uint8_t* row = mask + b * pitch;
  int32_t* idx = index + b * width;
  int32_t* rk = rank + b * width;
  int32_t before = 0;
  for (int64_t c0 = 0; c0 < width; c0 += 32) {
    const int64_t c = c0 + lane;
    const bool valid = c < limit && c < width && row[c] != 0;
    const unsigned ballot = __ballot_sync(0xffffffffu, valid);
    const int32_t at = before + __popc(ballot & ((1u << lane) - 1u));
    if (c < width) rk[c] = valid ? at : -1;
    if (valid) idx[at] = static_cast<int32_t>(c);
    before += __popc(ballot);
  }
  for (int64_t j = before + lane; j < width; j += 32) idx[j] = -1;
  if (lane == 0) count[b] = before;
}

__global__ void k_gather_rows_index(char* dst, int64_t dst_len, const char* src, int64_t src_len, const int32_t* index, int64_t index_pitch,
                                    const int32_t* counts, int64_t len, int64_t width, int64_t n) {
  const int64_t i = FRT_INDEX();
  if (i >= n) return;
  const int64_t pieces = width / 16, piece = i % pieces, j = (i / pieces) % len, b = i / (pieces * len);
  if (j >= counts[b]) return;
  const int64_t from = index[b * index_pitch + j];
  const uint4 v = *reinterpret_cast<const uint4*>(src + (b * src_len + from) * width + piece * 16);
  *reinterpret_cast<uint4*>(dst + (b * dst_len + j) * width + piece * 16) = v;
}

// Four columns a thread: the rank of each among the attention's keys, p = w / l (rounded to nearest), stored four at
// a time where the pitches allow (each element's arithmetic is the element's alone).
__global__ void k_probs_by_rank(const uint16_t* w, const float* l, const int32_t* counts, const int32_t* rank, float* p32, uint16_t* probs, int64_t rows,
                                int64_t w_pitch, int64_t p32_pitch, int64_t k_pitch, int64_t tail, int64_t tail_col, int64_t dst_rows, int64_t dst_row0,
                                int64_t quads, int64_t n) {
  const int64_t i = FRT_INDEX();
  if (i >= n) return;
  const int64_t r = i / quads, col0 = (i - r * quads) * 4, b = r / rows;
  const int64_t dst = b * dst_rows + dst_row0 + (r - b * rows);  // the row in the destination tensors
  const float lr = l[r];
  const int64_t last = counts[b] - tail;  // the key of column tail_col
  const uint16_t* wr = w + r * w_pitch;
  float p[4];
#pragma unroll
  for (int c = 0; c < 4; ++c) {
    const int64_t col = col0 + c;
    int64_t key = -1;
    if (col < tail_col) {
      key = rank[b * tail_col + col];
    } else if (col < tail_col + tail) {
      key = last + (col - tail_col);  // the last `tail` of the attention's keys
    }
    p[c] = key >= 0 && key < w_pitch && col < p32_pitch ? shared_arith::div_rn(bf16_load(wr[key]), lr) : 0.0f;
  }
  float* const pd = p32 + dst * p32_pitch + col0;
  if (p32_pitch % 4 == 0) {
    *reinterpret_cast<float4*>(pd) = make_float4(p[0], p[1], p[2], p[3]);
  } else {
#pragma unroll
    for (int c = 0; c < 4; ++c)
      if (col0 + c < p32_pitch) pd[c] = p[c];
  }
  if (!probs) return;
  uint16_t* const bd = probs + dst * k_pitch + col0;
  if (k_pitch % 4 == 0 && col0 + 3 < k_pitch) {
    *reinterpret_cast<uint2*>(bd) = make_uint2(static_cast<uint32_t>(shared_arith::bf16_round(p[0])) | (static_cast<uint32_t>(shared_arith::bf16_round(p[1])) << 16),
                                               static_cast<uint32_t>(shared_arith::bf16_round(p[2])) | (static_cast<uint32_t>(shared_arith::bf16_round(p[3])) << 16));
  } else {
#pragma unroll
    for (int c = 0; c < 4; ++c)
      if (col0 + c < k_pitch) bd[c] = shared_arith::bf16_round(p[c]);
  }
}

}  // namespace

void compact_keys_u8(const uint8_t* mask, int64_t pitch, int64_t limit, int32_t* index, int32_t* rank, int64_t width, int32_t* count, int64_t batch) {
  if (limit > width) throw std::runtime_error("compact_keys_u8: the limit must not exceed the width");
  FRT_LAUNCH(k_compact_keys, batch * 32, mask, pitch, limit, index, rank, width, count);
}

void gather_rows_index(void* dst, int64_t dst_len, const void* src, int64_t src_len, const int32_t* index, int64_t index_pitch, const int32_t* counts,
                       int64_t len, int64_t width, int64_t batch) {
  if (width % 16 != 0) throw std::runtime_error("gather_rows_index: the row width must be a multiple of 16 bytes");
  FRT_LAUNCH(k_gather_rows_index, batch * len * (width / 16), static_cast<char*>(dst), dst_len, static_cast<const char*>(src), src_len, index, index_pitch,
             counts, len, width);
}

void attention_probs_by_rank(const uint16_t* w, const float* l, const int32_t* counts, const int32_t* rank, float* p32, uint16_t* probs, int64_t batch,
                             int64_t rows, int64_t w_pitch, int64_t p32_pitch, int64_t k_pitch, int64_t tail, int64_t tail_col, int64_t dst_rows,
                             int64_t dst_row0) {
  if (k_pitch > p32_pitch) throw std::runtime_error("attention_probs_by_rank: the bf16 pitch must not exceed the fp32 one");
  const int64_t quads = (p32_pitch + 3) / 4;
  FRT_LAUNCH(k_probs_by_rank, batch * rows * quads, w, l, counts, rank, p32, probs, rows, w_pitch, p32_pitch, k_pitch, tail, tail_col, dst_rows, dst_row0,
             quads);
}

}  // namespace flashrt_train::kernels
