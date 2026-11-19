#pragma once

#include <array>
#include <chrono>
#include <map>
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
  // Rows after the first `commit` are speculative (-1: all rows are committed): they are computed like any row, on
  // top of the committed ones, but the session does not keep them. The session's length advances by `commit`, the
  // Gated DeltaNet state is the one after the committed rows, and the next call's rows overwrite their keys and
  // values. A speculative row that turns out right is given again as a committed row of a later call (same bits).
  int64_t commit = -1;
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

// A row the draft head reads: the final state of row `row` of the last call, fused with the token after it.
struct DraftRow {
  int32_t session = 0;
  int64_t row = 0;
  int64_t token = 0;
  uint64_t seed = 0;     // sampled drafts: the stream's seed and the position of the first draft, the address of
  int64_t position = 0;  // the draw it guesses (the next drafts are at the positions after it)
};

class Rollout {
 public:
  static constexpr int64_t kReferenceRows = 64;  // the row count whose GEMM algorithms every call runs
  // dir: config.json and model*.safetensors in the family's layout (model.language_model.*, lm_head.weight).
  // layers > 0 keeps the first `layers` decoder layers (a reference dump of a truncated model).
  Rollout(const std::string& dir, int64_t max_sessions, int64_t max_len, int64_t layers = 0, Profile profile = Profile::bf16);

  Profile profile() const { return profile_; }

  const Config& config() const { return config_; }
  int64_t length(int32_t session) const { return lengths_.at(static_cast<size_t>(session)); }
  void reset(int32_t session);
  // `to` becomes a copy of `from`: the same context, state and draft-head cache, from which the two continue apart
  // (several continuations of one prefix; a look ahead that is thrown away).
  void fork(int32_t from, int32_t to);

  // Appends the rows. logits() [rows, vocab] (bf16, or fp32 under fp32_stream: logits_dtype()) and final()
  // [rows, hidden] bf16, in the order given, stay valid until the next call.
  void append(const std::vector<SessionRows>& rows);
  int64_t rows() const { return rows_; }
  const void* logits() const { return logits_; }
  DType logits_dtype() const { return profile_ == Profile::fp32_stream ? DType::F32 : DType::BF16; }
  const uint16_t* final() const { return final_; }
  // log p(targets[row] | the row's context) of the last call's rows, from its logits: fp32, on the host.
  std::vector<float> log_probs(const std::vector<int64_t>& targets);
  // A draw per row of the last call from softmax(logits / temperature), the noise addressed by (seeds[row],
  // positions[row]) (kernels::sample_gumbel_rows): the token that follows the row.
  std::vector<int64_t> sample(const std::vector<uint64_t>& seeds, const std::vector<int64_t>& positions, float temperature = 1.0f);

  // The draft head (the family's multi-token predictor; mtp*.safetensors next to the checkpoint): one full-attention
  // layer over fused inputs fc[norm(embedding of the next token), norm(final state)], with its own keys and values
  // per session. append() keeps them for every committed row whose next token it has seen. draft() adds those of
  // `context` (rows of the last call with the token after each, e.g. drafts that were just found right), then
  // proposes `count` tokens after each row of `queries`: the first from the row's state and token, the next from
  // the head's own state and its last draft. sampled: a draft is the argmax of its logits plus the noise addressed
  // by (seed, position), the noise of the draw it guesses (kernels::sample_gumbel_rows); otherwise the plain argmax.
  // A draft is a guess: nothing it does changes what a session holds or what is generated.
  bool has_draft_head() const { return has_draft_; }
  // The draft head proposes from these tokens only (ascending ids; empty: the whole vocabulary): its output projection
  // reads the list's rows of lm_head instead of all of them. A draft is a guess that the verify step checks against
  // the draw, so the list changes how often drafts are right and never what is generated.
  void set_draft_list(const std::vector<int64_t>& ids);
  int64_t draft_list_size() const { return draft_list_count_; }
  std::vector<std::vector<int64_t>> draft(const std::vector<DraftRow>& context, const std::vector<DraftRow>& queries, int64_t count, bool sampled,
                                          float temperature = 1.0f);
  // With keep_draft_states set, draft() leaves the head's output of every step here: [step][queries * hidden].
  bool keep_draft_states = false;
  std::vector<std::vector<float>> draft_states;

  // Called with every boundary of the forward ("embed", "mix_<i>", "layer_<i>", "final", "logits") when set; the
  // boundary is bf16 or fp32 as the profile holds it.
  std::function<void(const std::string& name, const void* data, DType dtype, int64_t rows, int64_t dim)> tap;

  Blas& blas() { return blas_; }

  // Where a call's time goes, when time_phases is set: every phase is followed by a synchronization and its wall time
  // added under its name (the synchronizations cost time of their own: the shares are the reading, not the total).
  bool time_phases = false;
  std::map<std::string, double> profile_seconds;
  void lap(const char* name);

 private:
  const Param& param(const std::string& name) const;
  const uint16_t* w(const std::string& name) const { return static_cast<const uint16_t*>(param(name).data.data()); }
  void load(const std::string& dir);
  uint16_t* alloc(int64_t rows, int64_t dim) { return static_cast<uint16_t*>(arena_.alloc(static_cast<size_t>(rows * dim) * 2)); }
  uint16_t* linear(const uint16_t* x, const std::string& weight, int64_t rows);
  void attention_layer(int64_t layer, const uint16_t* h, uint16_t* out);
  void attend(const uint16_t* q, const uint16_t* keys, const uint16_t* values, const int32_t* block_table, const int32_t* q_begin, const int32_t* seq_len,
              int64_t sequences, int64_t max_q, int64_t total_keys, uint16_t* out);
  using Pos = std::array<int64_t, 3>;
  struct DraftItem {
    int32_t session;
    int64_t slot;  // the sequence index whose keys and values the item is
    Pos pos;       // the rotary position of that row
  };
  void rotary_tables(const std::vector<Pos>& pos, std::vector<uint16_t>* cos16, std::vector<uint16_t>* sin16, std::vector<float>* cos32,
                     std::vector<float>* sin32) const;
  void draft_fuse(const uint16_t* embedding, const uint16_t* state, const std::vector<DraftItem>& items, uint16_t** fused, uint16_t** normed);
  void draft_fill_call(const std::vector<SessionRows>& rows, const std::vector<int64_t>& before);
  uint16_t* draft_alloc(int64_t rows, int64_t dim) { return static_cast<uint16_t*>(draft_arena_.alloc(static_cast<size_t>(rows * dim) * 2)); }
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

  // the draft head: its keys and values per session, laid out as an attention layer's; the final state and the
  // rotary position of every session's last committed row (what the next row's token is fused with)
  bool has_draft_ = false;
  Arena draft_arena_;
  DeviceBuffer draft_keys_, draft_values_, last_final_;
  DeviceBuffer draft_list_ids_, draft_list_head_;  // the list's token ids [count] and its rows of lm_head [count, hidden]
  int64_t draft_list_count_ = 0;
  std::vector<Pos> last_pos_;

  // the call in progress
  int64_t rows_ = 0, sessions_ = 0, pieces_ = 0, piece_tokens_ = 0, total_keys_ = 0;
  std::vector<int32_t> row_begin_host_, slot_host_;
  DeviceBuffer slot_, row_session_, row_begin_, commit_, block_table_, q_begin_, seq_len_, cos_, sin_, ids_;
  std::chrono::steady_clock::time_point lap_start_ = std::chrono::steady_clock::now();
  void* logits_ = nullptr;
  uint16_t* embed_ = nullptr;             // the rows' input embeddings, bf16 (given rows rounded)
  std::vector<int64_t> row_seq_host_;     // a row's index in its session
  std::vector<Pos> row_pos_host_;
  std::vector<int32_t> row_slot_host_;    // a row's session
  uint16_t* final_ = nullptr;
};

}  // namespace flashrt_train::qwen3_5
