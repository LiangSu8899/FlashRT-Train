// C entry of the paged attention kernel for the engine hook (ctypes): a plain struct in, 0 or an error text out.
#include <cstdint>
#include <cstdio>
#include <exception>

#include "kernels/kernels.h"

extern "C" {

struct FrtPagedAttention {
  const void* q;
  void* out;
  const void* k;
  const void* v;
  int64_t block_stride, head_stride, slot_stride;
  const void* block_table;
  const void* q_begin;
  const void* seq_len;
  int64_t sequences, table_width, block_size, q_heads, kv_heads, head_dim, max_q, max_total_keys, chunk;
  float scale;
  void* scratch;
  int64_t scratch_bytes;
  void* stream;
};

int64_t frt_paged_attention_scratch_bytes(int64_t sequences, int64_t kv_heads, int64_t group, int64_t max_q, int64_t max_total_keys, int64_t chunk) {
  return flashrt_train::kernels::paged_attention_scratch_bytes(sequences, kv_heads, group, max_q, max_total_keys, chunk);
}

int frt_paged_attention_bf16(const FrtPagedAttention* c, char* error, int error_len) {
  try {
    flashrt_train::kernels::PagedAttention p;
    p.q = static_cast<const uint16_t*>(c->q);
    p.out = static_cast<uint16_t*>(c->out);
    p.k = static_cast<const uint16_t*>(c->k);
    p.v = static_cast<const uint16_t*>(c->v);
    p.block_stride = c->block_stride;
    p.head_stride = c->head_stride;
    p.slot_stride = c->slot_stride;
    p.block_table = static_cast<const int32_t*>(c->block_table);
    p.q_begin = static_cast<const int32_t*>(c->q_begin);
    p.seq_len = static_cast<const int32_t*>(c->seq_len);
    p.sequences = c->sequences;
    p.table_width = c->table_width;
    p.block_size = c->block_size;
    p.q_heads = c->q_heads;
    p.kv_heads = c->kv_heads;
    p.head_dim = c->head_dim;
    p.max_q = c->max_q;
    p.max_total_keys = c->max_total_keys;
    p.chunk = c->chunk;
    p.scale = c->scale;
    p.scratch = c->scratch;
    p.scratch_bytes = c->scratch_bytes;
    p.stream = c->stream;
    flashrt_train::kernels::paged_attention_bf16(p);
    return 0;
  } catch (const std::exception& e) {
    if (error && error_len > 0) std::snprintf(error, static_cast<size_t>(error_len), "%s", e.what());
    return 1;
  }
}

}  // extern "C"
