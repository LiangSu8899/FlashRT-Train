#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "core/arena.h"
#include "core/blas.h"
#include "core/cuda_buffer.h"
#include "core/tensor.h"
#include "models/qwen3_5/config.h"

// The decoder as a function of rows. A session is a context that only grows; a call appends rows (token ids with
// their positions) to some sessions and gives the logits of those rows. One program serves a turn's prefill, a decode
// step and a verify step: what a row gets depends on its session's rows up to it and on nothing else, not on how the
// rows were cut into calls nor on the other sessions of the call. That holds because every piece does: the
// projections run under width-invariant GEMM algorithms, the row-wise kernels see one row, the Gated DeltaNet runs
// token by token from the session's state (kernels/gated_delta.cu), and the attention reads the session's keys and
// values below each row's own limit (kernels/paged_attention.cu).
namespace flashrt_train::qwen3_5 {

// A session's rows of one call: `count` tokens after what the session holds, with their rotary positions along the
// three axes, pos [3][count] = (t, h, w) (a text token has the same index on all three).
struct SessionRows {
  int32_t session = 0;
  int64_t count = 0;
  const int64_t* ids = nullptr;
  const int64_t* pos = nullptr;
  // Rows whose embedding is given instead of looked up (an image's features at its placeholder tokens): embed_at
  // [count] is a row's index into embeds [.., hidden] (host memory), or -1. Both null: every row is looked up. The
  // given rows are in the stream's dtype: bf16 under Profile::bf16, fp32 under Profile::fp32_stream (a host with an
  // fp32 stream merges its vision features unrounded).
  const void* embeds = nullptr;
  const int32_t* embed_at = nullptr;
};

// Where the forward rounds, as a host does:
//   bf16         every tensor in bf16 (the family's stock implementation with a bf16 model).
//   fp32_stream  the residual stream in fp32: the embedding widened, every layer's output added in fp32, the layer
//                norms and the final norm reading the fp32 stream and rounding once; the rotary tables in fp32 and
//                the rotated queries and keys rounded once; logits in fp32 (bf16 operands, the accumulator kept).
//                Every parameter holds a bf16 value (the host keeps its whole model in bf16). The projections, the
//                token mixers and the MLP are the bf16 ones.
enum class Profile { bf16, fp32_stream };

struct Param {
  DeviceBuffer data;
  std::vector<int64_t> shape;
  DType dtype = DType::BF16;
};

class Rollout {
 public:
  // dir: config.json and model*.safetensors in the family's layout (model.language_model.*, lm_head.weight).
  // layers > 0 keeps the first `layers` decoder layers (a reference dump of a truncated model).
  Rollout(const std::string& dir, int64_t max_sessions, int64_t max_len, int64_t layers = 0, Profile profile = Profile::bf16);

  Profile profile() const { return profile_; }

  const Config& config() const { return config_; }
  int64_t length(int32_t session) const { return lengths_.at(static_cast<size_t>(session)); }
  void reset(int32_t session);

  // Appends the rows. logits() [rows, vocab] (bf16, or fp32 under fp32_stream: logits_dtype()) and final()
  // [rows, hidden] bf16, in the order given, stay valid until the next call.
  void append(const std::vector<SessionRows>& rows);
  int64_t rows() const { return rows_; }
  const void* logits() const { return logits_; }
  DType logits_dtype() const { return profile_ == Profile::fp32_stream ? DType::F32 : DType::BF16; }
  const uint16_t* final() const { return final_; }
  // log p(targets[row] | the row's context) of the last call's rows, from its logits: fp32, on the host.
  std::vector<float> log_probs(const std::vector<int64_t>& targets);

  // Called with every boundary of the forward ("embed", "mix_<i>", "layer_<i>", "final", "logits") when set; the
  // boundary is bf16 or fp32 as the profile holds it.
  std::function<void(const std::string& name, const void* data, DType dtype, int64_t rows, int64_t dim)> tap;

  Blas& blas() { return blas_; }

 private:
  const Param& param(const std::string& name) const;
  const uint16_t* w(const std::string& name) const { return static_cast<const uint16_t*>(param(name).data.data()); }
  void load(const std::string& dir);
  uint16_t* alloc(int64_t rows, int64_t dim) { return static_cast<uint16_t*>(arena_.alloc(static_cast<size_t>(rows * dim) * 2)); }
  uint16_t* linear(const uint16_t* x, const std::string& weight, int64_t rows);
  void attention_layer(int64_t layer, const uint16_t* h, uint16_t* out);
  void delta_layer(int64_t layer, const uint16_t* h, uint16_t* out);

  Config config_;
  Profile profile_;
  int64_t max_sessions_, max_len_, block_size_ = 256, table_width_;
  Blas blas_;
  Arena arena_;
  std::unordered_map<std::string, Param> params_;
  std::vector<int64_t> lengths_;

  // per layer: keys and values [max_sessions * max_len, kv_heads, head_dim] bf16 (full attention), or the carried
  // convolution inputs [max_sessions, channels, width - 1] bf16 and the state [max_sessions, value_heads, 128, 128]
  // fp32 (Gated DeltaNet)
  std::vector<DeviceBuffer> keys_, values_, carried_, state_;
  DeviceBuffer scratch_;

  // the call in progress
  int64_t rows_ = 0, sessions_ = 0, pieces_ = 0, piece_tokens_ = 0, total_keys_ = 0;
  std::vector<int32_t> row_begin_host_, slot_host_;
  DeviceBuffer slot_, row_session_, row_begin_, commit_, block_table_, q_begin_, seq_len_, cos_, sin_, ids_;
  void* logits_ = nullptr;
  uint16_t* final_ = nullptr;
};

}  // namespace flashrt_train::qwen3_5
