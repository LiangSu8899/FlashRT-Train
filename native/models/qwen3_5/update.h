#pragma once

#include <array>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <exception>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "core/arena.h"
#include "core/blas.h"
#include "core/cuda_buffer.h"
#include "models/qwen3_5/rollout.h"

// The backward of the decoder's forward (rollout.h) for an update of its weights: a trajectory at a time, layer by
// layer from the last, a layer's rows a call (chunk) at a time.
//
// The forward is the rollout's own. forward() gives a trajectory's rows to an empty session chunk by chunk
// (Rollout::append) and keeps the residual stream at every boundary (Rollout::tap): after the embeddings, between a
// layer's two halves, after every layer. What the rows score is read there too, with the rollout's arithmetic.
//
// The backward holds one adjoint of the stream for the whole trajectory and takes it back a half layer at a time:
// head (the loss's gradient at the logits to the last layer's output), then for every layer from the last its MLP
// half and its token mixer's half, then the token embeddings. A half's backward computes the half's values again
// from the kept stream with the forward's kernels, then its gradients:
//   MLP             chunk by chunk, the chunks independent;
//   attention       the layer's keys and values are laid out head-major for the whole trajectory first; then the
//                   chunks from the last: a chunk's queries against every key up to its own rows (probabilities
//                   [heads, chunk, keys]), their adjoints added to the keys' and values' of the whole trajectory,
//                   which are complete for a chunk's own rows when the chunk is reached;
//   Gated DeltaNet  the session's state and carried inputs before every chunk are kept by a pass of the mixer over
//                   the chunks; then the chunks from the last, each run again from its kept state with the state
//                   after every row kept (kernels/gated_delta_backward.cu), the state's adjoint and the
//                   convolution's passed from a chunk to the one before it.
//
// Arithmetic (the fp32_stream profile). The stream's adjoint is fp32. A half's output is bf16, so the adjoint it
// starts from is the stream's rounded to bf16; the products of the backward take bf16 operands and accumulate in
// fp32 like the forward's (probabilities and their adjoints are rounded to bf16 where they are operands), and where
// a result is added to something fp32 (a weight's gradient, the keys' and values' adjoints, the adjoint of a norm's
// output) the fp32 sums are kept. The attention's output is computed again from the dense probabilities, not by the
// forward's paged kernel: the same sums in another order. Weight gradients are fp32 and per share: a share's slice
// of a weight has its slice of the gradient, on the share's device.
//
// Memory. The adjoint is held for the whole trajectory on the first share's device (2 x rows x hidden fp32). The
// stream: with stride 0 every boundary is kept on that device ((2 layers + 1) x rows x hidden fp32, the form for short
// trajectories); with a stride k the forward keeps the input of every k-th layer and the last layer's output in host
// memory, and the backward walks the spans of k layers from the last, computing each span's boundaries again from
// its kept input (Rollout's span of the layers: the same bits as the whole forward) before the span's halves, so the
// device holds (2 k + 1) boundaries at a time. The gradients are the same bits whatever the stride.
namespace flashrt_train::qwen3_5 {

class Update {
 public:
  // chunk: the rows of a call, in the forward and in every half's backward. stride: the layers of a span (0: the
  // stream at every boundary kept on the device).
  explicit Update(Rollout& rollout, int64_t chunk = 256, int64_t stride = 0);
  int64_t stride() const { return stride_; }
  // The stride for the trajectories that follow (between one backward and the next forward): a short trajectory's
  // boundaries fit with a long stride, a long one's need a short one (the device holds 2 stride + 1 of them).
  void set_stride(int64_t stride);
  // With a stride: where the kept boundaries live. Empty: host memory, laid out as the file's and written and read
  // ahead the same way, by copies (bundle::kBoundaryMemoryFile; else an array each). A directory: one file there,
  // the kept boundaries one after another, written by the forward a chunk at a time and read back a boundary at a
  // time by each span's recompute, with direct I/O (a 161k-row trajectory's boundaries are 3.3 GB each and do not fit
  // host memory next to an optimizer's gradients). The bits are the same either way.
  void set_boundary_dir(const std::string& dir);
  ~Update();
  Update(const Update&) = delete;
  Update& operator=(const Update&) = delete;

  void zero();  // every gradient
  // A share's gradient of a parameter (the share's slice, fp32, on its device), or null when nothing touched it.
  const float* grad(int64_t share, const std::string& name) const;
  std::vector<float> grad_host(int64_t share, const std::string& name) const;

  // A trajectory's rows (SessionRows of the whole trajectory): the session is reset and given them chunk by chunk.
  // targets [count]: log_probs [count] = log p(targets[row] | the row's context). at_ids [count * per_row] (or
  // null): at_log_probs likewise at per_row more tokens a row (-1: none), e.g. the sampler's recorded heads.
  void forward(const SessionRows& rows, const std::vector<int64_t>& targets, std::vector<float>* log_probs, const std::vector<int64_t>* at_ids = nullptr,
               int64_t per_row = 0, std::vector<float>* at_log_probs = nullptr);
  int64_t rows() const { return rows_; }

  // The whole backward of the trajectory forward() was given: the loss's gradient at a row's logits is
  // dense[row] * p[row, :] with p the row's distribution, but for the listed (row, token) places, where it is
  // values[i] (each place once; the caller has p there from the scores): what a policy-gradient loss with a
  // centering term over a short list gives (flashrt_train/lm/rl/loss.py). Accumulates every gradient of the decoder.
  void backward(const std::vector<float>& dense, const std::vector<int32_t>& rows, const std::vector<int64_t>& tokens, const std::vector<float>& values);
  // Its pieces, in the order backward() runs them; each takes the adjoint the update holds one step back. With a
  // stride the boundaries a piece reads are on the device only for the span of the layers asked for last (span(l0,
  // l1): layers l0 .. l1 - 1; the head reads the last layer's output, which the span that ends the model holds).
  void span(int64_t first, int64_t last);
  void head(const std::vector<float>& dense, const std::vector<int32_t>& rows, const std::vector<int64_t>& tokens, const std::vector<float>& values);
  void mlp(int64_t layer);    // from a layer's output to the stream between its halves
  void mixer(int64_t layer);  // from there to the layer's input
  void embeddings();          // the token embeddings' gradient from the adjoint of the input rows
  // The adjoint the update holds [rows, hidden], on the host: after backward(), of the input rows (a row whose
  // embedding was given, an image row, has the adjoint its giver takes on). set_adjoint: a piece from a given one.
  std::vector<float> adjoint() const;
  void set_adjoint(const std::vector<float>& host);
  // The adjoint of the given input rows only (ascending), into out [n, hidden] on the host: an image's rows, what its
  // tower takes on.
  void adjoint_rows(const int64_t* rows, int64_t n, float* out) const;

  // What backward() does with a group of gradients once the trajectory's part of them is whole (lm_head and the
  // final norm after the head, a layer's after its two halves, the token embeddings' at the end): their sum of
  // squares is added to squares(), and unless keep is set their device memory is freed. A model whose gradients do
  // not fit its devices next to its weights runs with keep off and takes each group as it is settled (taken:
  // called with a gradient's share, name, device pointer and element count before it is freed).
  bool keep = true;
  // The rows of a call in the halves whose rows are independent of each other (the head, the MLP): many at a time,
  // so that a weight's gradient takes the sums of many rows at once (the token mixers' halves keep `chunk`).
  int64_t wide_chunk = bundle::kWideChunk;
  std::function<void(int64_t share, const std::string& name, const float* gradient, int64_t count)> taken;
  // When set, the token embeddings' gradient goes here instead: only the rows of the trajectory's tokens are not
  // zero, those rows (ascending), `width` elements each, gathered one after the other at `gradient` (on the device).
  std::function<void(int64_t share, const std::string& name, const float* gradient, int64_t width, const std::vector<int64_t>& rows)> taken_rows;
  // When set, called after each group of gradients is handed over (a settle: every share's gradients of a group of
  // parameters, share after share): what an ordered optimizer takes as the end of the trajectory's pieces of them.
  std::function<void()> settled_group;
  // The sum over the shares of the squares of each share's settled gradients: the squared norm of a trajectory's
  // gradient, but for a whole parameter several shares give parts of (the head norms), whose parts' squares are
  // added rather than their sum's; the optimizer's norm is of the accumulated gradients.
  double squares() const { return squares_; }
  void clear_squares() { squares_ = 0.0; }

 private:
  using Part = Rollout::Part;
  float* grad_buffer(Part& part, const std::string& name);
  // A gradient's device memory: a buffer of the size from the share's pool of settled ones (a layer's gradients
  // have the shapes of the layer before it of its kind), zeroed on the compute stream, or a new one.
  DeviceBuffer take_buffer(Part& part, size_t nbytes);
  float* floats(Part& part, int64_t n);
  uint16_t* halves(Part& part, int64_t n);
  Arena& arena(Part& part) { return *arenas_[static_cast<size_t>(part.index)]; }
  // The backward's products (weight gradients, input adjoints, the attention's): a share's own Blas, not pinned to
  // the forward's reference algorithms, whose rows invariance a backward does not need. The forward's values a half
  // computes again go through the rollout's products (Rollout::product): the forward's bits.
  Blas& blas(Part& part) { return *blas_[static_cast<size_t>(part.index)]; }
  void reserve(Part& part, int64_t bytes);  // the share's arena, while nothing of it is in use
  void carry(Part& from, const void* src, Part& to, void* dst, size_t nbytes);
  // a boundary of the stream [rows, hidden] fp32 (the first share's device): 0 after the embeddings, 1 + 2 i between
  // layer i's halves, 2 + 2 i after layer i
  float* tape(int64_t boundary) const;
  bool kept(int64_t boundary) const;  // with a stride: a boundary the forward keeps in host memory
  bool derived(int64_t boundary) const;  // with from_mix_: a boundary not kept, computed from the layer before's kept arrays
  // with a stride: an attention layer that ends a span (not the last layer) whose mixer output the forward keeps, so
  // that the span does not compute it again (its middle boundary is its input plus the kept output: the same add)
  bool mix_kept(int64_t layer) const;
  void mix_add(int64_t layer, const float* x, float* mid);  // mid = x + the kept mixer output, every row
  void hold(int64_t boundary);        // a device buffer for a boundary
  float* layer_input(int64_t layer) const { return tape(layer == 0 ? 0 : 2 * layer); }
  void flip() { std::swap(adjoint_, spare_); }
  // A half's arrays on every share, for the whole trajectory: its input h = the norm of the stream (the forward's
  // bits) and the adjoint of its output gy rounded to bf16, [rows, hidden] bf16 each; dh, the share's part of h's
  // adjoint, fp32; on the first share `peer`, another share's dh copied there. The first share computes h and gy,
  // the others take copies queued behind its event; each share then queues its calls of the half with no wait of
  // the host; the shares' dh come back to the first the same way. Also per share: the rows' rotary tables, the rows
  // of a call 0 .. chunk - 1, a Gated DeltaNet call's session arrays (for a full call and for the last one), the
  // attention's keys and values for the whole trajectory, and the Gated DeltaNet's states before every call: what
  // a call reads besides the arena, set up before the calls are queued.
  struct Lanes {
    DeviceBuffer h, gy, dh, peer;
    DeviceBuffer cos, sin, index, small_full, small_last;
    DeviceBuffer keys, values, d_keys, d_values;
    DeviceBuffer states, carried, state, carry, adjoint, tail, tail_next;
    DeviceBuffer gdn_rows;  // a Gated DeltaNet half's rows of every call, kept from the pass over the calls (when they fit)
    // the Gated DeltaNet backward's two streams: the history phase of a call on `side` while the call after it runs
    // its rule phase; scratch and (when computed again) the call's rows for two calls in turn, by the call's parity
    void* side = nullptr;
    void* side_in[2] = {nullptr, nullptr};    // the call's rows are ready and its scratch is free (the compute stream)
    void* side_out[2] = {nullptr, nullptr};   // the call's history phase is done (the side stream)
    DeviceBuffer delta_scratch[2], delta_rows[2];
    DeviceBuffer wide_stacked;  // with wide gradients: the stacked projections' adjoint of a group of calls
    DeviceBuffer wide_gated;    // and the attention's gated output (the output projection's input) of a group
    DeviceBuffer wide_core;     // and a Gated DeltaNet half's output of the rule of a group, when its rows are computed again
    // a Gated DeltaNet layer's states and carried inputs before every call and its rows, taken from the span that
    // computed the layer again (by layer, until the layer's backward reads them)
    struct Taken {
      DeviceBuffer states, carried, rows;
    };
    std::map<int64_t, Taken> taken;
    std::vector<Taken> spare;  // read and done with: their memory for the next span's (no frees between the halves)
    void* ready = nullptr;     // the first share: h and gy are computed / another share's dh is taken
    void* copied = nullptr;    // a share: its copies of h and gy are made
    void* finished = nullptr;  // a share: its calls of the half are done (dh is complete)
    void* summed = nullptr;    // a share: its columns of the shares' dh are summed into the first share's (by columns)
    void* scattered = nullptr; // a share: its piece of the rows of h and gy is copied from the first share (spread)
  };
  void lanes(int64_t rows);  // for a trajectory of `rows` rows
  // A trajectory of another length: the arrays sized by the last one's rows (the lanes', the kept and taken Gated
  // DeltaNet rows, the stream's adjoints) freed before this one's are made. Made first, the two trajectories' arrays
  // would be held at once, and the span's take, which sizes itself by the memory left, would leave less for the rest.
  // Where the arrays lie changes, not what is computed in them.
  void release_rows();
  void begin_half(const std::string& norm, const float* x, const float* g);
  // the shares' dh added on the first share, then the norm's backward over every row: g_x = g_through + the norm's
  // input adjoint
  void end_half(const std::string& norm, const float* x, const float* g_through, float* g_x);
  void zero_async(void* p, size_t nbytes);  // on the current device's compute stream
  // the head's: a share's input adjoint added on the first share (with waits: the head is one call a trajectory)
  void add_from(Part& part, float* dh, float*& total, int64_t rows);
  void norm_backward(const std::string& weight, const float* x, const float* g_out, const float* g_through, float* g_x, int64_t rows);
  void attention(int64_t layer);
  int64_t attention_rows(int64_t rows, int64_t heads) const;
  void delta(int64_t layer);
  // A group of gradients whole (those of the shares whose names `wanted` takes): their sums of squares queued on the
  // device (added to squares() at the end of the backward, in the order of the groups and in a group by share then
  // name, whatever the calls a group was settled in), and unless keep is set handed over and freed. `group`: the
  // group the gradients belong to (a layer settled in two calls: its MLP half's after the MLP, the rest after the
  // mixer)
  void settle(const std::function<bool(const std::string&)>& wanted, int64_t group);
  void settle(const std::string& prefix, int64_t group) {
    settle([&](const std::string& name) { return name.rfind(prefix, 0) == 0; }, group);
  }
  void fold_squares();  // the backward's queued sums of squares added to squares() (waits for them)
  void release_later();  // the handed over buffers not kept for reuse freed (their copies waited for)

  Rollout& rollout_;
  int64_t chunk_;
  std::vector<std::unique_ptr<Arena>> arenas_;
  std::vector<std::unique_ptr<Blas>> blas_;
  std::vector<std::unordered_map<std::string, DeviceBuffer>> grads_;
  // a settled buffer: with the handover's copies on a stream of their own, an event after them (the next user of the
  // buffer waits for it on the compute stream)
  struct Pooled {
    DeviceBuffer buffer;
    void* copied = nullptr;
  };
  std::vector<std::multimap<size_t, Pooled>> pool_;  // per share: settled buffers, by size (of a size: the oldest first)
  std::vector<std::vector<Pooled>> later_;           // per share: settled buffers not kept, freed at the next settle
  std::vector<std::vector<void*>> copied_events_;    // per share: events for reuse
  // FRT_TRAIN_LM_HANDOVER_SIDE (with keep off and taken): the gradients' copies to the host on a stream of their own
  // beside the compute stream, a layer's MLP half's settled after the MLP (the copies beside the mixer)
  bool handover_side_ = bundle::kHandoverSide;
  std::vector<void*> handover_streams_, handover_ready_;  // per share
  int64_t handover_waits_ = 0;  // (with the report: this backward's buffers taken from the pool before their copies were over)
  // the sums of squares: every parameter of a share has its tasks (slices of kSlice elements) at a place of its own
  // in the share's device arrays (ranges: begin [tasks] then end [tasks]; sums [tasks] fp64), made at the first settle
  struct SumSlot {
    int64_t first = 0, count = 0;
  };
  std::vector<std::unordered_map<std::string, SumSlot>> sum_slots_;  // per share
  std::vector<DeviceBuffer> sum_ranges_, sums_;                       // per share
  std::vector<int64_t> sum_tasks_;                                    // per share
  struct Settled {
    int64_t group, share;
    std::string name;
  };
  std::vector<Settled> settled_;  // this backward's, in the order settled
  // the trajectory
  int64_t stride_;
  bool plain_delta_ = bundle::kPlainDelta;  // the Gated DeltaNet's backward in the plain form (the reference)
  bool fused_softmax_ = bundle::kFusedSoftmax;   // the attention's softmaxes and their bf16 casts in one pass each (the same bits; split: two)
  bool keep_rows_ = bundle::kKeepRows;        // a Gated DeltaNet half's rows kept from the pass over the calls when they fit
  bool prefetch_on_ = bundle::kBoundaryPrefetch;      // with the boundaries in a file: the next span's input read while a span is computed
  bool mixer_last_ = bundle::kMixerLast;       // a span's last layer computed again through its mixer half only (its output is kept)
  bool delta_overlap_ = bundle::kDeltaOverlap;    // the Gated DeltaNet backward's history phase of a call beside the rule phase of the next
  bool input_async_ = bundle::kInputAsync;     // with the boundaries in a file: a span's input copied to the device beside its calls (FRT_TRAIN_LM_SPAN_INPUT_ASYNC=1; by default at once, no slower on the target)
  bool wide_grads_ = bundle::kWideGrads;       // the attention's and Gated DeltaNet halves' projections' gradients over groups of calls
                                 // (wide_chunk rows a product: a sum order of its own, as the MLP's and the head's)
  bool span_take_ = bundle::kSpanTake;        // a span's Gated DeltaNet layers' states and rows taken for their backward (when they fit)
  int64_t forward_rows_ = bundle::kForwardRows;     // the forward's rows a call (-1: 1024, or the chunk with the boundaries in a file and no room; 0: the chunk)
  int64_t forward_call_rows_ = 0;  // the last forward's
  bool forward_measure_ = bundle::kForwardMeasure;   // with the boundaries in a file: the larger calls' arenas by the first call's (FRT_TRAIN_LM_FORWARD_MEASURE=0: by the bound)
  size_t forward_row_bytes_ = 0;  // the last forward's, a row of the first share's (0: by the bound)
  static constexpr size_t kForwardRoom = size_t(4) << 30;  // free device memory the forward's larger calls leave
  bool keep_mix_ = bundle::kKeepMix;         // the spans' last attention layers' mixer outputs kept by the forward
  bool from_mix_ = bundle::kFromMix;        // stride 1, a file: an attention layer's output not kept, computed again from its input and kept mixer output (FRT_TRAIN_LM_SPAN_FROM_MIX=1)
  bool fused_attention_ = bundle::kFusedAttention;  // the attention half's attention in the fused kernels (causal_attention.cu); 0: products and softmaxes
  int history_every_ = bundle::kHistoryEvery;        // the column form's history every so many rows (0: the form's, 4 staged, else 1)
  bool rule_ahead_ = bundle::kRuleAhead;      // the column form's rule reading a row ahead
  bool delta_staged_ = bundle::kDeltaStaged;     // the column form's staged history and rule (FRT_TRAIN_LM_DELTA_STAGED=0: the kernels before)
  bool conv_window_ = bundle::kConvWindow;      // the convolution's weight gradient over a window (FRT_TRAIN_LM_CONV_WINDOW=0: as before)
  int64_t attention_bytes_ = bundle::kAttentionBytes;  // the attention backward's budget for a call's probabilities (0: the default)
  bool report_ = false;                         // FRT_TRAIN_LM_UPDATE_REPORT for this backward
  std::map<std::string, double> report_parts_;  // seconds by part of the halves that time their parts
  // this backward's spans: their Gated DeltaNet layers, those taken, the least budget a span had and a layer's need
  int64_t take_wanted_ = 0, take_layers_ = 0, take_budget_ = -1, take_need_ = 0;
  std::vector<int64_t> embed_rows_;  // the rows of the token embeddings' gradient this backward wrote (its tokens, ascending)
  int64_t rows_ = 0;
  int32_t session_ = 0;
  std::vector<int64_t> input_ids_, input_pos_;  // the trajectory's rows as given (pos [3][rows])
  std::vector<int64_t> ids_;                  // -1: a row whose embedding was given
  std::vector<std::array<int64_t, 3>> pos_;
  std::vector<Lanes> lanes_;
  std::vector<DeviceBuffer> tape_;            // [2 layers + 1]; with a stride only the span's are held
  std::vector<DeviceBuffer> tape_spare_;      // a span's boundaries' memory for the next span's (no frees between spans)
  std::vector<std::unique_ptr<float[]>> host_tape_;  // [2 layers + 1]; with a stride the kept boundaries
  // the kept boundaries in a file (set_boundary_dir): its descriptor, each kept boundary's byte offset, a page-locked
  // stage for the copies between the device and the file
  std::string boundary_dir_;
  int boundary_fd_ = -1;
  bool boundary_direct_ = false;
  // without a directory, the kept boundaries in host memory laid out as the file's (bundle::kBoundaryMemoryFile): the
  // same writes through the stages and reads ahead, by copies (the trajectory's, freed after its backward)
  bool memory_store_ = bundle::kBoundaryMemoryFile;
  struct MemoryFile {  // anonymous memory in huge pages where the system gives them (its pages taken as the writes come)
    char* data = nullptr;
    size_t bytes = 0;
    void reset(size_t n = 0);
    char* get() const { return data; }
    ~MemoryFile() { reset(); }
  };
  MemoryFile memory_file_;
  bool filed() const { return boundary_fd_ >= 0 || memory_file_.get() != nullptr; }  // the kept boundaries in a file, or one in memory
  void io(bool writing, void* buffer, int64_t bytes, int64_t offset);
  std::vector<int64_t> boundary_at_;  // [2 layers + 1]: -1 for a boundary not kept
  PinnedBuffer boundary_stage_;       // the reads'
  // the forward's writes: a chunk's rows copied to a stage of a ring on the compute stream (an event after the copy),
  // written to the file by threads (FRT_TRAIN_LM_WRITERS, 1 by default) in the order queued while the forward goes on;
  // flushed before the file is read. With the report on, the forward's waits for a stage, the writers' time and bytes.
  struct WriteStage {
    PinnedBuffer buffer;
    void* event = nullptr;
    bool busy = false;
    // with the side stream: the rows copied on the device first (the compute stream goes on), then to the host beside it
    DeviceBuffer device;
    void* ready = nullptr;
  };
  bool write_side_ = bundle::kWriteSideStream;  // FRT_TRAIN_LM_WRITE_SIDE
  bool dh_columns_ = bundle::kDhColumns;        // FRT_TRAIN_LM_DH_COLUMNS
  bool spread_halves_ = bundle::kSpreadHalves;   // FRT_TRAIN_LM_SPREAD_HALVES
  void* write_stream_ = nullptr;
  struct Write {
    size_t stage;
    int64_t offset, bytes;
  };
  std::vector<WriteStage> write_stages_;
  size_t next_write_ = 0, writes_pending_ = 0;
  std::deque<Write> writes_;
  bool writer_stop_ = false;
  std::exception_ptr writer_error_;
  std::mutex write_mu_;
  std::condition_variable write_cv_;
  std::vector<std::thread> writers_;
  double write_waited_ = 0.0, write_busy_ = 0.0;  // (under write_mu_)
  int64_t written_bytes_ = 0;
  // the backward's reads: the next span's input read by a thread into a page-locked buffer while a span is computed
  PinnedBuffer prefetch_buffer_;
  int64_t prefetched_ = -1;  // the boundary the buffer holds (or is being read into)
  PinnedBuffer prefetch_held_;  // the span's own input (the buffer read the span before), while it goes to the device
  int64_t held_in_ = -1;        // the boundary prefetch_held_ holds (-1: none a span reads again)
  // a span computed from a given mixer output: a call's rows of its input and of that output, two stages in turn, an
  // event when the call that read a stage is over
  DeviceBuffer resume_stage_[2], resume_mix_[2];
  std::vector<void*> call_events_;
  // with input_async_: the span's input to the device a call's rows at a time on a stream beside the compute stream
  // (an event a call: the call waits for its rows only), the copies queued at once behind the span's start
  void* input_stream_ = nullptr;
  std::vector<void*> input_events_;
  // the kept mixer outputs read with the boundaries, two in turn (a span reads its own while the next one's is read)
  PinnedBuffer prefetch_mix_[2];
  int64_t prefetched_mix_[2] = {-1, -1};  // the layer each holds
  int mix_turn_ = 0;
  std::thread prefetch_;
  std::exception_ptr prefetch_error_;
  void boundary_write(int64_t boundary, int64_t first_row, const void* device, int64_t rows);
  void boundary_read(int64_t boundary, void* device);
  // rows of row_bytes at a file offset (a 4 KiB multiple): written behind the compute stream, read a piece at a time
  void file_write(int64_t offset, int64_t first_row, const void* device, int64_t rows, int64_t row_bytes);
  std::vector<int64_t> mix_at_;                         // [layers]: the kept mixer output's place in the file, -1: none
  std::vector<std::unique_ptr<uint16_t[]>> host_mix_;  // [layers]: or in host memory
  DeviceBuffer mix_stage_;                              // a piece of a kept mixer output on the device
  void flush_writes();
  int64_t span_first_ = -1, span_last_ = -1;  // the span whose boundaries the device holds
  DeviceBuffer adjoint_, spare_;              // [rows, hidden] fp32, the first share's device
  double squares_ = 0.0;
};

}  // namespace flashrt_train::qwen3_5
