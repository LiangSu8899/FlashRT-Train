#pragma once

#include <array>
#include <chrono>
#include <map>
#include <cstdint>
#include <functional>
#include <memory>
#include <tuple>
#include <string>
#include <unordered_map>
#include <vector>

#include "core/arena.h"
#include "core/blas.h"
#include "core/call_buffers.h"
#include "core/cuda_buffer.h"
#include "core/tensor.h"
#include "kernels/kernels.h"
#include "models/qwen3_5/bundle.h"
#include "models/qwen3_5/config.h"

// The decoder as a function of rows. A session is a context that only grows; a call appends rows (token ids with
// their positions) to some sessions and gives the logits of those rows. One program serves a turn's prefill, a decode
// step and a verify step: what a row gets depends on its session's rows up to it and on nothing else, not on how the
// rows were cut into calls nor on the other sessions of the call. That holds because every piece does: the
// projections run under width-invariant GEMM algorithms, the row-wise kernels see one row, the Gated DeltaNet runs
// token by token from the session's state (kernels/gated_delta.cu), and the attention reads the session's keys and
// values below each row's own limit (kernels/paged_attention.cu).
//
// Over more than one device. A decode step reads every weight once for a few rows: its time is the weights' bytes
// over the device's read rate, whatever the row count. A model given `devices` is cut in that many shares, one per
// device, so that a step reads each device's share at once: a Gated DeltaNet layer and an attention layer by heads
// (a head's projections, state and cache live on its device), the MLP by its intermediate channels, lm_head by tokens.
// A share computes everything of its heads or channels from the layer's input, which every share holds, up to its
// part of the layer's output projection: the product over its own slice of the inner dimension, kept in fp32. The
// shares exchange those partial results, and each adds them in share order and rounds once. That is the only
// crossing per sublayer, and the only change of arithmetic: an output projection's accumulation is cut in two.
// The cut is the arithmetic, the devices are not: the same device named twice runs the two shares one after the
// other and gives the bits two devices give (tests/native/lm/test_lm_shares). One device named once is the uncut model.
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

// Where a parameter's values come from in the checkpoint: rows [source_row, source_row + rows) and columns
// [source_col, source_col + cols) of the checkpoint's tensor `source` (its first dimension the rows, the rest of a
// row's elements the columns), at the parameter's rows [row, row + rows), all of their columns. A parameter is a
// list of them: a share's slice (by heads or channels), the query and gate halves of q_proj's interleaved rows, the
// projections of a layer stacked into one matrix.
struct Piece {
  std::string source;
  int64_t source_row = 0, source_col = 0, rows = 0, cols = 0, row = 0;
};

struct Param {
  DeviceBuffer data;
  std::vector<int64_t> shape;
  DType dtype = DType::BF16;
  // The checkpoint's values the parameter holds (none: a copy derived from another parameter, e.g. a norm's weight
  // widened for the fp32 stream). whole: the share holds all of them (every share that holds the parameter holds a
  // copy), not its slice of them.
  std::vector<Piece> pieces;
  bool whole = false;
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
  static constexpr int kMaxShares = kernels::kMaxShares;  // the most shares a model is cut in
  static constexpr int64_t kReferenceRows = bundle::kReferenceRows;  // the row count whose GEMM algorithms every call runs
  static constexpr int64_t kAttentionChunk = bundle::kAttentionChunk;  // keys per partial result of the attention: part of its arithmetic
  // dir: config.json and model*.safetensors in the family's layout (model.language_model.*, lm_head.weight).
  // layers > 0 keeps the first `layers` decoder layers (a reference dump of a truncated model).
  // devices: one share of the model per entry (empty: FRT_TRAIN_LM_DEVICES when set, else the whole model on the
  // current device). One, two or four shares (up to kMaxShares, each head count dividing by it); more than two
  // shares are on as many distinct devices with peer access between them all, or all on one device.
  // max_len: the rows a session can hold. pool_rows: the rows all sessions hold together, the size of the attention
  // caches; 0: max_sessions * max_len (every session can be full at once), or FRT_TRAIN_LM_POOL_ROWS when set. The
  // caches are a pool of blocks of 256 rows: a session takes blocks as it grows and returns them on reset(), so
  // sessions of very different lengths share the memory. A call that needs a block when none is free fails.
  Rollout(const std::string& dir, int64_t max_sessions, int64_t max_len, int64_t layers = 0, Profile profile = Profile::bf16,
          const std::vector<int>& devices = {}, int64_t pool_rows = 0);
  int64_t free_rows() const { return static_cast<int64_t>(free_blocks_.size()) * block_size_; }
  int64_t pool_rows() const { return pool_blocks_ * block_size_; }
  // The attention caches made again for `rows` rows over all sessions (every session must be empty): an update that
  // takes one session for a long trajectory gives the rollout's caches back for the time it runs. The calls' graphs
  // name the caches' memory: they are dropped and captured again as calls come. The calls' arenas and the attention's
  // scratch are made small again too (the next calls grow them to their own sizes).
  void resize_pool(int64_t rows);
  // Every parameter from `from`, a decoder of the same checkpoint, profile and cut on devices of its own (a share's
  // from the same share's, over the link), then what holds copies of them (the draft list's rows of lm_head): the
  // weights another decoder's optimizer step wrote, given to this one (a decoder that samples while another trains).
  // The parameters keep their addresses, so the calls' graphs stay. Complete on return; neither decoder in a call.
  void copy_weights_from(Rollout& from);
  ~Rollout();
  int64_t shares() const { return static_cast<int64_t>(parts_.size()); }

  Profile profile() const { return profile_; }

  const Config& config() const { return config_; }
  int64_t length(int32_t session) const { return lengths_.at(static_cast<size_t>(session)); }
  void reset(int32_t session);
  // `to` becomes a copy of `from`: the same context, state and draft-head cache, from which the two continue apart
  // (several continuations of one prefix; a look ahead that is thrown away).
  void fork(int32_t from, int32_t to);

  // Appends the rows. logits() [rows, vocab] (bf16, or fp32 under fp32_stream: logits_dtype()) and final()
  // [rows, hidden] bf16, in the order given, stay valid until the next call. logits() is the uncut model's (one
  // share); logits_bytes() copies them to the host whatever the shares, [rows, vocab] in logits_dtype().
  // `draws`: the draws the caller will ask of the rows (sample() with these arguments, then log_probs() of what it
  // returns). Given here they are queued behind the call's own work, and the two reads wait for nothing more; what
  // they return is the same.
  struct Draws {
    const std::vector<uint64_t>* seeds = nullptr;
    const std::vector<int64_t>* positions = nullptr;
    float temperature = 1.0f;
  };
  void append(const std::vector<SessionRows>& rows, const Draws* draws = nullptr);
  // The first `rows` speculative rows of the session's last call are kept: the session is as if they had been
  // committed, and they are not given again. Their keys and values are in the caches already; the Gated DeltaNet
  // layers staged what each row did to their state and their carried inputs, and the session's next call applies it
  // (kernels::CausalConv), to the bits a call with those rows committed leaves. At most kStageRows of a call's
  // speculative rows can be kept, once per call. The draft head's keys and values of kept rows are the caller's to
  // add (draft()'s context).
  static constexpr int64_t kStageRows = 4;
  void accept(int32_t session, int64_t rows);
  int64_t rows() const { return rows_; }
  const void* logits() const;
  std::vector<uint8_t> logits_bytes();
  DType logits_dtype() const { return profile_ == Profile::fp32_stream ? DType::F32 : DType::BF16; }
  const uint16_t* final() const { return parts_[0]->final; }
  // log p(targets[row] | the row's context) of the last call's rows, from its logits: fp32, on the host.
  std::vector<float> log_probs(const std::vector<int64_t>& targets);
  // The same at per_row tokens a row (ids [rows, per_row]; -1: none, its entry -inf): what an update that centers
  // its scores reads at the sampler's head. A token's log-probability is the bits log_probs and a draw's head give.
  std::vector<float> log_probs_at(const std::vector<int64_t>& ids, int64_t per_row);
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
  const std::string& model_dir() const { return model_dir_; }
  int64_t draft_list_size() const { return draft_list_count_; }
  // The draft head's attention looks at the last `rows` keys of a session (rounded up to the attention's chunk; 0:
  // all of them): on a long context the head's reads then stop growing with it. Like the list, a guess's business:
  // it changes how often drafts are right and never what is generated. Default: FRT_TRAIN_LM_DRAFT_WINDOW, else 0.
  void set_draft_window(int64_t rows);
  // The sampler's head: with k > 0 the draws of a call also keep, per row, the k most probable tokens of the
  // distribution the row's token was drawn from and their log-probabilities, read with head_ids() /
  // head_log_probs() ([rows, k]) after sample(). 0: none. The order is the logits': a larger logit first, of equal
  // ones the lower token. The log-probabilities never increase along a head; two different logits can round to
  // one log-probability, and those two stay in their logits' order.
  void set_heads(int64_t k);
  int64_t heads() const { return heads_; }
  const std::vector<int32_t>& head_ids() const { return drawn_.head_ids; }
  const std::vector<float>& head_log_probs() const { return drawn_.head_log_probs; }
  int64_t draft_window() const { return draft_window_; }
  std::vector<std::vector<int64_t>> draft(const std::vector<DraftRow>& context, const std::vector<DraftRow>& queries, int64_t count, bool sampled,
                                          float temperature = 1.0f);
  // With keep_draft_states set, draft() leaves the head's output of every step here: [step][queries * hidden].
  bool keep_draft_states = false;
  std::vector<std::vector<float>> draft_states;

  // Called with every boundary of the forward ("embed", "mix_<i>", "layer_<i>", "final", "logits") when set; the
  // boundary is bf16 or fp32 as the profile holds it.
  std::function<void(const std::string& name, const void* data, DType dtype, int64_t rows, int64_t dim)> tap;
  // A diagnosis (fp32_stream): called with every share's fp32 stream [rows, hidden] after each layer, on the share's
  // device, when set; it may overwrite it (the stream an exact reference had there).
  std::function<void(int64_t share, int64_t layer, float* stream, int64_t rows)> stream_inject;

  // A span of the forward, for an update that computes some layers of a trajectory again from the stream it kept
  // (fp32_stream only). With span_stream set, a call takes the stream before layer span_first as given (fp32 rows
  // [rows, hidden] of the call, on the first share's device) in place of the rows' embeddings, and runs the layers
  // span_first .. span_last - 1 only: no final norm, no head, no draft head, so there are no logits to read
  // afterwards. The session's bookkeeping is a whole call's (its caches and states of the span's layers are written
  // as a whole call writes them). A row's result is the same bits as the whole forward's: the layers read nothing
  // but the stream and the session's state of their own layers. With span_mixer_last (and a tap, which reads the
  // span) the last layer is computed through its mixer half only: its "mix_" boundary is tapped, its MLP half not
  // computed and no "layer_" boundary of it tapped (an update that keeps the next layer's input does not read it).
  // With span_given_mix (and a tap) the first layer's mixer output is given, the call's rows [rows, hidden] bf16 on
  // the first share's device: its input norm and mixer are not computed, the shares' exchange of that half is made
  // as a whole call makes it (its count and alternation, its sum not read), and the rest of the layer reads the
  // given rows as its mixer's output (the forward's: the stream after the layer is the forward's bits).
  const float* span_stream = nullptr;
  const uint16_t* span_given_mix = nullptr;
  int64_t span_first = 0, span_last = 0;
  bool span_mixer_last = false;
  // A span's calls without the host waiting for the devices (two devices with peer access, or one): a call's small
  // arrays go up through one of two sets of buffers in turn (a set is taken again once the call before last that
  // used it is over), the shares' partial results alternate between two buffers of their own across the calls, and
  // the calls queue one behind the other. The same launches with the same arguments: the same bits. Whoever queued
  // the span's calls synchronizes the devices and then calls span_done() (it checks the shares' waits).
  bool span_async = bundle::kSpanAsync;
  void span_done();
  // asynchronous span calls: the host's time on a call's arrays before its uploads, and waiting for a set of them
  // to be free (cumulative, seconds; a span bound by its devices waits, one bound by the host does not)
  double span_prep_seconds = 0.0, span_wait_seconds = 0.0;
  // Over a long context a call's pieces take 128 rows of the attention block (half the cache reads; a row's bits do
  // not depend on its piece). false: 64 rows everywhere.
  bool wide_pieces = bundle::kWidePieces;

  Blas& blas() { return *parts_[0]->blas; }
  // Tests: the shares as they are (their parameters by name: Part::params).
  const auto& parts_for_tests() const { return parts_; }

  // Where a call's time goes, when time_phases is set: every phase is followed by a synchronization and its wall time
  // added under its name (the synchronizations cost time of their own: the shares are the reading, not the total).
  bool time_phases = false;
  std::map<std::string, double> profile_seconds;
  // The time append() has spent queueing its work, before it waits for the devices (cumulative, seconds): a step
  // whose queueing takes as long as the step is bound by the host.
  double queue_seconds = 0.0;
  void lap(const char* name);

 private:
  friend class Update;     // the backward of this forward (update.h) reads the shares' weights and the call's arrays
  friend class Optimizer;  // the update's optimizer (optimizer.h) rewrites them
  using Pos = std::array<int64_t, 3>;
  struct Placed {  // a piece of a share's CallBuffers
    void* ptr = nullptr;
    void* data() const { return ptr; }
  };
  // A share of the model: its slice of every weight, its heads' caches and states, and its copy of the call's
  // arrays and of the residual stream, on one device.
  struct Part {
    int index = 0, device = 0;
    // the share's dimensions (the model's, for one share)
    int64_t heads = 0, kv_heads = 0, key_heads = 0, value_heads = 0, intermediate = 0, vocab = 0, vocab_first = 0;
    int64_t conv_channels() const { return (2 * key_heads + value_heads) * 128; }
    int64_t value_dim() const { return value_heads * 128; }
    std::unique_ptr<Blas> blas;
    std::unique_ptr<Arena> arena;
    size_t row_bytes = 0;  // when set (an update's forward, from a call it measured): a call's arena so many bytes a row
    std::unordered_map<std::string, Param> params;
    // per layer: keys and values [max_sessions * max_len, kv_heads, head_dim] bf16 (full attention), or the carried
    // convolution inputs [max_sessions, channels, width - 1] bf16 and the state [max_sessions, value_heads, 128, 128]
    // fp32 (Gated DeltaNet)
    std::vector<DeviceBuffer> keys, values, carried, state;
    // per Gated DeltaNet layer: what the speculative rows of a session's last call did (accept())
    std::vector<DeviceBuffer> conv_stage, rule_stage;
    DeviceBuffer scratch;
    // the call in progress: its small arrays (pieces of `inputs`, void at the next call)
    CallBuffers inputs;
    CallBuffers span_inputs[2];         // a span's calls, in turn (span_async), each with the event behind its last call
    void* span_inputs_done[2] = {nullptr, nullptr};
    DeviceBuffer exchange[2];           // a span's calls: own and spare, across the calls
    DeviceBuffer columns;               // calls of many rows: this share's columns of a sublayer's sum (bf16 [rows, hidden]), read by the others
    DeviceBuffer columns_small;         // the same for the calls of a step's graphs (graph_rows_ rows; made once: the graphs keep it)
    CallBuffers draft_inputs;  // the small arrays of the draft head's drafts: their places depend on the queries alone
    Placed apply;  // per session, how many staged rows precede its rows
    Placed slot, row_session, row_begin, commit, block_table, cache_at, q_begin, seq_len, cos, sin;
    uint16_t* x = nullptr;   // the residual stream, bf16 (under fp32_stream: the rows' input embeddings rounded)
    float* xf = nullptr;     // the residual stream in fp32 (fp32_stream)
    float* inv = nullptr;
    uint16_t* h = nullptr;   // a norm of the stream: a sublayer's input
    uint16_t* mix = nullptr; // a sublayer's output
    float* own = nullptr;    // two shares: this share's partial result of the sublayer's output projection, and the
    float* peer = nullptr;   // other share's
    float* spare = nullptr;  // direct exchange: own alternates between two buffers (the peer reads the last one in place)
    DeviceBuffer marks;      // direct exchange: [1] a wait that ran out, [2] the sequence the other share has reached, written by it
                             // ([0] the sequence this share has reached, with FRT_TRAIN_LM_MARKS=own)
    void* logits = nullptr;
    uint16_t* final = nullptr;
    void* done = nullptr;    // events: the share's queue has reached the point marked; its copy from the peer is over
    void* copied = nullptr;
    // the draft head's share: its heads' keys and values per session, laid out as an attention layer's, and its scratch
    std::unique_ptr<Arena> draft_arena;
    DeviceBuffer draft_keys, draft_values;
    const Param& param(const std::string& name) const;
    const uint16_t* w(const std::string& name) const { return static_cast<const uint16_t*>(param(name).data.data()); }
    uint16_t* alloc(int64_t rows, int64_t dim) { return static_cast<uint16_t*>(arena->alloc(static_cast<size_t>(rows * dim) * 2)); }
    float* alloc_f32(int64_t rows, int64_t dim) { return static_cast<float*>(arena->alloc(static_cast<size_t>(rows * dim) * 4)); }
  };
  // Called, when set, by a Gated DeltaNet layer of a call for each share (the update's span reads a layer's states
  // and rows from it): before the call's convolution and rule advance the sessions' carried inputs and states
  // (`stacked` null), and after them with the call's stacked projections, convolution output and rule output (in
  // the call's arena: copied before the call ends).
  struct DeltaTap {
    int64_t layer = 0;
    const float* states = nullptr;      // the layer's states of every session [max_sessions, value_heads, 128, 128]
    const uint16_t* carried = nullptr;  // its carried inputs [max_sessions, channels, width - 1]
    const uint16_t* stacked = nullptr;  // [rows, channels + value_dim + 2 value_heads]
    const uint16_t* mixed = nullptr;    // [rows, channels]
    const uint16_t* core = nullptr;     // [rows, value_dim]
  };
  std::function<void(Part& part, const DeltaTap& t)> delta_tap_;
  Part& lead_part() { return *parts_[0]; }
  const Param& param(const std::string& name) const { return parts_[0]->param(name); }
  const uint16_t* w(const std::string& name) const { return parts_[0]->w(name); }
  void load(const std::string& dir);
  void sync();  // every share's device
  // kernels::rms_norm_bf16 with the rows' scales in the caller's arena: the library's own scratch is one buffer for
  // the process, which two devices with peer access would both write
  // out rows lie out_pitch elements apart (0: dim)
  static void rms_norm(Arena& arena, const uint16_t* x, const uint16_t* weight, uint16_t* out, float eps, int64_t rows, int64_t dim, int64_t out_pitch = 0);
  // y = bf16(a + b) and its norm
  static void add_rms_norm(Arena& arena, const uint16_t* a, const uint16_t* b, uint16_t* y, const uint16_t* weight, uint16_t* out, float eps, int64_t rows,
                           int64_t dim);
  uint16_t* linear(Part& part, const uint16_t* x, const std::string& weight, int64_t rows);
  // y[rows, out] = x[rows, in] w[out, in]^T, bf16 operands; y bf16 or (f32_out) the fp32 sums. The kernel is the
  // model's choice (stream_linear_): cuBLASLt's algorithm of the reference rows, or the linear that only reads its
  // weights (kernels/stream_linear.cu) where the shape fits it. Either computes a row from the row alone.
  void product(Part& part, const uint16_t* x, const void* w, void* y, int64_t rows, int64_t in, int64_t out, bool f32_out);
  // A product of the draft head: a draft is a guess, so the kernel is chosen for the few rows a draft has
  // (FRT_TRAIN_LM_DRAFT_LINEAR=stream: the streaming linear where the shape fits; blas: as product()).
  void draft_product(Part& part, const uint16_t* x, const void* w, void* y, int64_t rows, int64_t in, int64_t out, bool f32_out);
  // The cut of a product's `in` whose sums the streaming linear adds in order: from the shape alone.
  static int64_t stream_segments(int64_t in, int64_t out);
  // the activations of a call of `rows` rows: the bump arena a share's call takes (a bound from the widest arrays,
  // or part.row_bytes a row where it is set)
  size_t call_bytes(const Part& part, int64_t rows) const;
  // The sublayer's output in part.mix: the layer's own bf16 product (one share), or the shares' partial results in
  // part.own, exchanged and summed by join().
  void attention_layer(Part& part, int64_t layer);
  void delta_layer(Part& part, int64_t layer);
  void mlp(Part& part, int64_t layer);
  void output_projection(Part& part, const uint16_t* x, const std::string& weight);
  // given (bf16 rows on the first share's device): those as the sublayer's output on every share, the exchange made
  void join(const uint16_t* given = nullptr);
  // What each share reads to join (kernels::ShareTerms): the shares' partial results in share order as that share
  // reaches them, and, for those on other devices, the marks to wait for (their cells in this share's memory) and the
  // cells this share's mark goes to; the sequence is counted from the call's first (base). exchange() queues what makes
  // them readable; rotate() follows the kernels that read them.
  // reader_marks: the kernel that reads the results writes its share's marks itself (direct exchange only)
  std::vector<kernels::ShareTerms> exchange(bool reader_marks = false);
  // A call of many rows (by_columns_): the sum in two exchanges, each kernel writing its share's marks: [0] over the
  // partial results (kernels::sum_columns_to_bf16 into part.columns), [1] over the columns (every share's slice).
  std::array<std::vector<kernels::ShareTerms>, 2> exchange_columns();
  void rotate();
  // `nbytes` of `from`'s memory, as its queue leaves them, into `to`'s
  void transfer(Part& from, const void* src, Part& to, void* dst, size_t nbytes);
  void attend(Part& part, int64_t heads, int64_t kv_heads, const uint16_t* q, const uint16_t* keys, const uint16_t* values, const int32_t* block_table,
              const int32_t* q_begin, const int32_t* seq_len, int64_t sequences, int64_t max_q, int64_t total_keys, uint16_t* out,
              const int32_t* seq_first = nullptr, const uint16_t* gate = nullptr, int64_t gate_pitch = 0);
  struct DraftItem {
    int32_t session;
    int64_t slot;  // the sequence index whose keys and values the item is
    Pos pos;       // the rotary position of that row
  };
  void rotary_tables(const std::vector<Pos>& pos, std::vector<uint16_t>* cos16, std::vector<uint16_t>* sin16, std::vector<float>* cos32,
                     std::vector<float>* sin32) const;
  // The draft head. One share: whole on its device. Two: its layer is cut as the model's layers are (queries, keys
  // and values by heads, the MLP by channels, the output projections by their inner dimension, the partial results
  // joined); the projection that fuses its inputs and the head over the list stay on the first share. A draft is a
  // guess: the cut changes its bits, never what is generated.
  struct DraftRows {
    std::array<uint16_t*, kMaxShares> fused{}, normed{};  // per share
  };
  void draft_fuse(const uint16_t* embedding, const uint16_t* state, const std::vector<DraftItem>& items, DraftRows* out);
  void draft_fuse_at(const uint16_t* embedding, const uint16_t* state, int64_t m, const std::array<const uint16_t*, kMaxShares>& cos,
                     const std::array<const uint16_t*, kMaxShares>& sin, const std::array<const int32_t*, kMaxShares>& at, DraftRows* out);
  // mixed[p] = bf16(own[0] + own[1] + ...) on every share, or on the first only: the shares' fp32 partial results of one
  // of the draft layer's output projections (each rows_ * hidden floats long at least: what exchange() may copy)
  void draft_join(const std::array<float*, kMaxShares>& own, const std::array<uint16_t*, kMaxShares>& mixed, int64_t n, bool first_only);
  void draft_fill_call(const std::vector<SessionRows>& rows, const std::vector<int64_t>& before);
  uint16_t* draft_alloc(int64_t rows, int64_t dim) { return draft_alloc(lead_part(), rows, dim); }
  static uint16_t* draft_alloc(Part& part, int64_t rows, int64_t dim) { return static_cast<uint16_t*>(part.draft_arena->alloc(static_cast<size_t>(rows * dim) * 2)); }

  Config config_;
  Profile profile_;
  int64_t max_sessions_, max_len_, block_size_ = 256, table_width_;
  std::vector<std::unique_ptr<Part>> parts_;
  // Two devices with peer access exchange without the host: each marks a sequence number behind its partial result
  // and the other waits for it on the device, then reads the result where it lies (kernels::mark_sequence). Otherwise
  // events and peer copies order the two queues. FRT_TRAIN_LM_EXCHANGE=events forces the latter.
  bool direct_ = false;
  bool push_marks_ = false;
  int* mark_cell(Part& writer, Part& reader);
  // The pinned products' calls of so many rows and more run an algorithm with the reference's sums, checked against the
  // reference's at a plan's first call (Blas::set_same_sums): FRT_TRAIN_LM_SAME_SUMS_FROM, else the bundle's; 0 off.
  static int64_t same_sums_from();
  // Sequences are passed to the kernels counted from a base each device holds in a cell of its own ([3] of marks),
  // so a call's launches take the same arguments every time; rebase() makes the next sequence the base.
  int base_ = 0;
  const int* base_cell(Part& part) const;
  void rebase();
  // A call's device work from the embedding to the head as a graph a device (FRT_TRAIN_LM_GRAPH=0 turns it off), captured the
  // second time a call of a shape comes and replayed from then on: a launch in a graph follows the one before it
  // sooner than one queued by itself. What a graph's launches take by value is the shape (StepKey); everything
  // else they read from device arrays filled before the graph is launched, at places that are part of the key.
  struct StepKey {
    int64_t rows = 0, sessions = 0, pieces = 0, piece_tokens = 0, key_bound = 0;
    uint64_t places = 0;  // the call's device arrays, the arenas and the attention's scratch: what may be replaced
    bool operator<(const StepKey& o) const {
      return std::tie(rows, sessions, pieces, piece_tokens, key_bound, places) < std::tie(o.rows, o.sessions, o.pieces, o.piece_tokens, o.key_bound, o.places);
    }
  };
  struct StepGraphs {
    std::array<void*, kMaxShares> graph{};
    std::array<void*, kMaxShares> exec{};
    // what the work leaves on the host: the buffers it allocated, the sequences it used
    struct Left {
      uint16_t* x = nullptr;
      float* xf = nullptr;
      float* inv = nullptr;
      uint16_t* h = nullptr;
      uint16_t* mix = nullptr;
      float* own = nullptr;
      float* peer = nullptr;
      float* spare = nullptr;
      void* logits = nullptr;
      uint16_t* final = nullptr;
      size_t top = 0;
    };
    std::array<Left, kMaxShares> left{};
    uint16_t* embed = nullptr;
    int sequences = 0;
    uint64_t used = 0;
  };
  bool step_graphs_on_ = false;
  std::array<void*, kMaxShares> step_stream_{};
  std::map<StepKey, StepGraphs> step_graphs_;
  std::map<StepKey, int> step_seen_;
  uint64_t step_clock_ = 0;
  StepKey step_key(int64_t key_bound);
  void capture_step(const StepKey& key, const std::function<void()>& work);
  bool capture_work(StepGraphs& graphs, const std::function<void()>& work);
  void launch_graphs(StepGraphs& graphs);
  void store_graphs(std::map<StepKey, StepGraphs>& cache, const StepKey& key, const StepGraphs& graphs);
  // the draft head's drafts of a call, the same way: its key's rows are the queries, its sessions the drafts
  std::map<StepKey, StepGraphs> draft_graphs_;
  std::map<StepKey, int> draft_seen_;
  int64_t key_bound(int64_t keys) const;  // the ladder's bound of a number of keys
  void replay_step(StepGraphs& graphs);
  void keep_step(StepGraphs& graphs, int sequences_before);
  void put_step(const StepGraphs& graphs);
  int64_t attention_bound() const;  // the bound of keys an attention launch of this call is given

 public:
  int64_t step_captures = 0, step_replays = 0, step_refused = 0;  // calls captured as graphs; replayed from one; not capturable
  double launch_seconds = 0.0;  // the host's time in the graphs' launches (a share's launch after another's)
  std::array<double, kMaxShares> launch_share_seconds{};

 private:
  int sequence_ = 0;
  int64_t columns_from_ = bundle::kShareColumnsFrom;  // FRT_TRAIN_LM_COLUMNS_FROM (two shares; more: columns_from_more_)
  int64_t columns_from_more_ = bundle::kShareColumnsFromMore;
  bool batch_uploads_ = bundle::kBatchUploads;  // FRT_TRAIN_LM_BATCH_UPLOADS
  int64_t graph_rows_ = bundle::kGraphRows;           // the most rows of a call a step's graph takes (FRT_TRAIN_LM_GRAPH_ROWS)
  size_t graphs_kept_ = bundle::kGraphsKept;          // the shapes whose graphs are kept, the step's and the drafts' each (FRT_TRAIN_LM_GRAPHS_KEPT)
  uint16_t* columns_of(Part& part) const;             // the buffer of the call in progress' columns
  bool by_columns_ = false;                          // the call in progress sums across the shares in columns
  void check_marks();
  std::vector<int64_t> lengths_;
  // the attention caches' blocks: which a session holds, in order, and which are free
  int64_t pool_blocks_ = 0;
  std::vector<std::vector<int32_t>> blocks_;
  std::vector<int32_t> free_blocks_;
  void reserve_rows(int32_t session, int64_t rows);  // blocks for the session's first `rows` rows
  int64_t cache_row(int32_t session, int64_t row) const {  // where a session's row lies in the caches
    return static_cast<int64_t>(blocks_[static_cast<size_t>(session)][static_cast<size_t>(row / block_size_)]) * block_size_ + row % block_size_;
  }
  std::vector<int32_t> pending_;  // per session: staged rows kept since its last call
  struct LastCall {               // a session's rows in the last call (first < 0: none)
    int64_t first = -1, commit = 0, count = 0;
  };
  std::vector<LastCall> last_call_;

  // the draft head: its keys and values per session, laid out as an attention layer's; the final state and the
  // rotary position of every session's last committed row (what the next row's token is fused with)
  bool has_draft_ = false;
  DeviceBuffer last_final_;
  DeviceBuffer draft_list_ids_, draft_list_head_;  // the list's token ids [count] and its rows of lm_head [count, hidden]
  int64_t draft_list_count_ = 0;
  std::vector<int64_t> draft_list_host_;            // the list's ids: its rows of lm_head again after lm_head changes
  std::string model_dir_;                           // the checkpoint the parameters were read from
  int64_t draft_window_ = bundle::kDraftWindow;
  bool stream_linear_ = bundle::kStreamLinear;  // FRT_TRAIN_LM_LINEAR=stream
  bool draft_stream_ = bundle::kDraftStream;    // the draft head's products by the stream kernel (guesses: their bits are free); FRT_TRAIN_LM_DRAFT_LINEAR=blas for the pinned GEMM
  bool stream_sums_ = bundle::kStreamSums;    // FRT_TRAIN_LM_LINEAR=stream_sums: only the products kept as fp32 sums (output projections, the head)
  std::vector<Pos> last_pos_;

  // the call in progress
  void need_logits() const;  // the last call computed its logits (it was not a span)
  bool spanned_ = false;     // the last call was a span
  int span_parity_ = 0;      // the set of span_inputs the next asynchronous span call takes
  int exchange_own_ = 0;     // the exchange buffer that is own at the next asynchronous span call
  int64_t rows_ = 0, sessions_ = 0, pieces_ = 0, piece_tokens_ = 0, total_keys_ = 0;
  int64_t piece_tokens_max_ = 1;  // the most tokens of a piece of this call: the attention's block holds no more rows than that needs
  std::vector<int32_t> row_begin_host_, slot_host_;
  Placed ids_;
  // the call's draws, queued by append() or by sample(): per share a block of token [rows] int64 and four fp32 arrays
  // [rows] (one share: the draws' log-probabilities and log sum exp; shares: the share winner's sum, the share's
  // max and sum exp, the winner's logit)
  struct Drawn {
    bool queued = false, read = false;
    std::vector<uint64_t> seeds;
    std::vector<int64_t> positions;
    float temperature = 0.0f;
    std::array<void*, kMaxShares> out{};
    std::vector<int64_t> tokens;
    std::vector<float> log_probs;
    std::array<void*, kMaxShares> head_values{}, head_index{};  // the shares' own k largest logits and their tokens
    std::vector<int32_t> head_ids;
    std::vector<float> head_log_probs;
  };
  Drawn drawn_;
  int64_t heads_ = 0;
  void queue_draws(const std::vector<uint64_t>& seeds, const std::vector<int64_t>& positions, float temperature);
  void read_draws();
  std::chrono::steady_clock::time_point lap_start_ = std::chrono::steady_clock::now();
  uint16_t* embed_ = nullptr;             // the rows' input embeddings, bf16 (given rows rounded), on the first share
  std::vector<int64_t> row_seq_host_;     // a row's index in its session
  std::vector<Pos> row_pos_host_;
  std::vector<int32_t> row_slot_host_;    // a row's session
};

}  // namespace flashrt_train::qwen3_5
