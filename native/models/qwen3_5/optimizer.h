#pragma once

#include <condition_variable>
#include <cstdint>
#include <deque>
#include <exception>
#include <map>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "core/cuda_buffer.h"
#include "models/qwen3_5/rollout.h"
#include "models/qwen3_5/vision.h"

// The update's optimizer: torch.optim.AdamW's step (the foreach implementation, decoupled weight decay) on fp32
// master copies of the decoder's parameters, after the gradients' global norm is clipped as
// torch.nn.utils.clip_grad_norm_ clips it; then the weights the rollout computes with are rewritten as the masters
// rounded, so that the next rollout runs the updated policy.
//
// The parameters are the rollout's, in its layout (a share's slice of a cut parameter, a share's copy of a whole one,
// a layer's projections stacked as the rollout stacks them): the update is elementwise, and the states line up with
// the gradients the update gives. A whole parameter has one state; its gradient is the sum of what the shares give
// (each share adds the part of its heads), and its new values go to every share that holds it. The masters start as
// the checkpoint's values (a bf16 tensor widened, an fp32 one as it is), read through the parameters' pieces
// (Rollout's provenance of every parameter). The draft head's parameters are not trained.
//
// What a step does with a parameter: torch's sequence of foreach operations, each rounded to fp32
// (kernels::adamw_step_foreach, compared with torch in tests/native/kernels/test_adamw_torch.cpp), on the device that holds the
// parameter, a slice of at most kSlice elements at a time.
//
// Where the states live. The gradients accumulate in host memory (fp32, one array a state). The masters and the two
// moments are in host memory too, or, for a model whose states do not fit there (a 27B model's are 324 GB), in three
// files of a directory on a local disk (Config::state_dir), every state at an offset of a multiple of 4 KiB, read
// and written a slice at a time with direct I/O. With the files, the gradients may have a budget of host memory
// (Config::grad_host_bytes; a 27B model's are 108 GB): a state's gradient takes its room there or goes to a fourth
// file (grad.f32, the same offsets), a stage read, added to and written back as it arrives, as the state's first
// gradient of a step comes. The file's part is spread over the arrivals (a gradient goes there while the file's so far
// stays within its share of the bytes placed), so that its reads and writes run beside the backward rather than all at
// its end (FRT_TRAIN_LM_SPILL_SPREAD=0: the first to come take the host memory). The arithmetic is the same in every
// place: the same bits.
//
// The image tower (add_tower): its parameters are fp32 and computed with as they are, so each is its own master; a
// step takes the tower's accumulated gradients (Vision::backward) with the decoder's into the global norm, and writes
// the new values back unrounded (Vision::set_parameter), then clears the tower's gradients.
namespace flashrt_train::qwen3_5 {

class Optimizer {
 public:
  struct Config {
    double beta1 = 0.9, beta2 = 0.999, eps = 1e-8, weight_decay = 0.01;
    double max_grad_norm = 1.0;  // <= 0: no clipping
    std::string state_dir;       // empty: the masters and moments in host memory; a directory: in files there
    // the accumulated gradients' room in host memory, bytes: 0 no budget, every one there, its array kept from step
    // to step; > 0 (with state_dir) a state's there while the step's so far fit, the others' in the state files'
    // grad.f32, and the host arrays freed after every step (the rollout between two steps takes the memory)
    int64_t grad_host_bytes = 0;
  };
  static constexpr int64_t kSlice = int64_t{1} << 25;  // elements of a parameter on the device at a time

  Optimizer(Rollout& rollout, const Config& config);
  ~Optimizer();
  Optimizer(const Optimizer&) = delete;
  Optimizer& operator=(const Optimizer&) = delete;

  // A share's gradient of a parameter (`count` fp32 on the share's device, written by work queued on its compute
  // stream), added to the step's. A parameter the optimizer does not train (the draft head's) is an error. The call
  // returns once the copy to the host is queued on the share's compute stream (into a page-locked stage, behind the
  // work that wrote the gradient: the device memory may be written again by work queued after it): a host thread
  // adds the stages into the states' gradients in the order they were queued, while the devices go on. step(),
  // view() and flush() wait for every queued gradient.
  void accumulate(int64_t share, const std::string& name, const float* gradient, int64_t count);
  void flush();
  // The same from host memory.
  void accumulate_host(int64_t share, const std::string& name, const float* gradient, int64_t count);
  // A gradient of which only some rows are not zero (the token embeddings'): `rows` (ascending) of `width` elements
  // each, their values one after the other at `gradient` (on the share's device, written by work queued on its
  // compute stream); the parameter's other rows have zeros. Only those rows are brought and added (in place in the
  // gradients' file, a run of rows a read and a write). The same bits as accumulate() of the whole gradient: none
  // of these gradients' elements is -0, so adding a zero leaves an element as it is. Returns once they are added.
  void accumulate_rows(int64_t share, const std::string& name, const float* gradient, int64_t width, const std::vector<int64_t>& rows);
  // The image tower's parameters trained too (named model.visual.<name>, share -1 in view() and parameters()); the
  // tower must outlive the optimizer.
  void add_tower(Vision& tower);

  // Replicas: data parallelism over one host's devices. Another decoder of the same checkpoint, profile and cut (its
  // shares, on devices of its own) and its image tower (when the optimizer trains one: add_tower first; else null):
  // a step writes its weights and its tower's parameters too, and its update's gradients come here as the first
  // decoder's do. Both must outlive the optimizer. Before set_ordered and before any gradient.
  void add_replica(Rollout& rollout, Vision* tower);
  int64_t replicas() const { return static_cast<int64_t>(replicas_.size()); }
  // The batch's order. Every gradient comes with its trajectory's place in the step's batch (0, 1, ... in a step: the
  // update's set_place), and a parameter's gradients are added in that order whatever replica gives them and whenever:
  // a parameter takes a place's pieces once the place before is over for it, and a replica that comes early waits for
  // its turn there. A trajectory's pieces of a parameter come from one thread, its update's, in the order its backward
  // gives them (the shares that compute a part of the gradient, in share order); they are over when the group they
  // were handed in is (settled: the end of a settle of the update) or when the place is (end_place). The step's gradients are then the batch's sum in the batch's order: the same bits on any
  // number of replicas, one replica running the places in turn being the reference. The tower's gradients are taken
  // a trajectory at a time (take_tower) instead of summed on its device across trajectories, which adds them in
  // another association than without the order: the order is an arithmetic of its own. The gradients stay in host
  // memory (no budget of host or device memory for them). Before any gradient; the adder starts here.
  void set_ordered(bool ordered);
  bool ordered() const { return ordered_; }
  // A share's gradient of a parameter, from `rollout`'s update (the first decoder or a replica), at `place` in the
  // batch (ordered); waits for the parameter's turn, then as accumulate() above.
  void accumulate(const Rollout& rollout, int64_t share, const std::string& name, const float* gradient, int64_t count, int64_t at);
  // The same for the rows of a gradient (accumulate_rows above), added before it returns.
  void accumulate_rows(const Rollout& rollout, int64_t share, const std::string& name, const float* gradient, int64_t width, const std::vector<int64_t>& rows,
                       int64_t at);
  // `rollout`'s update has handed a group of gradients over: its pieces of them for their place are over.
  void settled(const Rollout& rollout);
  // A trajectory's tower gradients (its tower's, after that trajectory's backward through it) at its place (ordered),
  // then the tower's gradients cleared.
  void take_tower(Vision& tower, int64_t at);
  // The trajectory at place `at` is over (its backward and its tower's): a parameter it gave no piece of passes it.
  void end_place(int64_t at);
  // A replica failed in the middle of a step: every replica waiting for its turn gives up (throws), and the step's
  // gradients, now a part of the batch's, are refused by step() (the loop ends there).
  void abort();

  struct Result {
    double norm = 0.0;         // the accumulated gradients' global norm (fp64)
    float coefficient = 1.0f;  // the clip coefficient the gradients were multiplied by
    bool skipped = false;      // a norm that is not finite: no update (verl's rule)
    int64_t parameters = 0;    // the states updated
    // The step's first-order change of the loss the accumulated gradients are of: the sum over every element of its
    // gradient (as accumulated, not clipped) times the change of the weight the rollout computes with (the master
    // rounded as the rollout holds it), in fp64; and how many of those weights changed.
    double predicted = 0.0;
    int64_t changed = 0;
    double predicted_tower = 0.0;  // the image tower's part of predicted (and of changed)
    int64_t changed_tower = 0;
  };
  // One step with the learning rate over every parameter that has a gradient, then the accumulated gradients are
  // cleared (torch: a parameter without a gradient is not stepped).
  Result step(double lr);
  int64_t steps() const { return steps_; }
  // The gradients' budget of host memory from the next step's first gradient on (Config::grad_host_bytes).
  void set_grad_host_bytes(int64_t bytes);
  // A share's device memory for the gradients from the next step's first gradient on (0, the default: none): a state
  // the share alone holds (a cut parameter's share) may accumulate there, within the budget, as its first gradient of
  // the step comes (before host memory and the file): copied, then added on the device behind the work that wrote
  // each gradient (an fp32 add, as in host memory: the same bits). The step reads them back for the norm and the
  // update, and frees them.
  void set_grad_device_bytes(int64_t share, int64_t bytes);
  int64_t grad_device_used() const;  // the step's gradients' bytes in device memory (all shares; after it, the last step's)
  // Where the gradients of the step being accumulated (or of the last step, after it) are: bytes in host memory and
  // in the file.
  std::pair<int64_t, int64_t> grad_placement() const {
    return grad_host_used_ + grad_file_used_ > 0 ? std::pair<int64_t, int64_t>{grad_host_used_, grad_file_used_} : last_placement_;
  }
  bool direct_io() const { return direct_; }  // the state files are read and written with direct I/O

  // The masters as a checkpoint: every tensor of the rollout's checkpoint files (model*.safetensors) into one
  // dir/model.safetensors, a trained one assembled from the masters and rounded to the tensor's dtype (bf16 to
  // nearest even; fp32 as it is), the others as they were; the checkpoint's other files copied. A rollout made from
  // it computes with the weights this one computes with after the step.
  void save(const std::string& dir) const;

  // Tests: a parameter's master, moments and accumulated gradient (share: any share that holds it), copied out.
  struct View {
    bool found = false;
    size_t state = 0;  // which state: the shares that hold a whole parameter see the same one
    std::vector<float> master, exp_avg, exp_avg_sq, grad;
    int64_t step = 0;
    bool has_grad = false;
  };
  View view(int64_t share, const std::string& name) const;
  std::vector<std::pair<int64_t, std::string>> parameters() const;  // (first holder share, name) of every state, in order

 private:
  // A large host array, not initialized: its pages are first touched by the threads that fill it, two-megabyte pages
  // where the kernel gives them (a 27B model's gradients are 108 GB: four-kilobyte faults alone take a minute).
  class HostArray {
   public:
    HostArray() = default;
    ~HostArray();
    HostArray(const HostArray&) = delete;
    HostArray& operator=(const HostArray&) = delete;
    HostArray(HostArray&& other) noexcept : data_(std::exchange(other.data_, nullptr)), size_(std::exchange(other.size_, 0)) {}
    void allocate(size_t n);  // n floats (kept when it already holds n)
    void release();
    static size_t bytes_of(size_t n);  // what n floats take
    float* data() const { return data_; }
    size_t size() const { return size_; }

   private:
    float* data_ = nullptr;
    size_t size_ = 0;
  };
  struct State {
    std::string name;
    std::vector<int64_t> holders;  // the shares that hold the parameter (a cut one: its share); a tower's: none
    std::string tower_name;        // a tower's parameter: its name in the tower
    int64_t count = 0;
    std::vector<Piece> pieces;     // of the first holder's parameter
    std::vector<float> master, exp_avg, exp_avg_sq;  // in host memory (no state_dir)
    int64_t offset = 0;                              // in the files (state_dir): bytes
    HostArray grad;
    bool spilled = false;  // the step's gradient is in the gradients' file (at offset), not in grad
    DeviceBuffer on_device;  // or in its holder's device memory (set_grad_device_bytes)
    bool has_grad = false;
    int64_t step = 0;
    // ordered: the place whose pieces the state takes next (whose turn it is), whether that place's thread holds the
    // turn (its pieces are coming), and the state's pieces queued for the adder and not added yet
    int64_t next_place = 0;
    bool held = false;
    int64_t queued = 0;
  };
  enum Kind { kMaster = 0, kExpAvg = 1, kExpAvgSq = 2, kGrad = 3 };  // kGrad: in the files only
  State& state(int64_t share, const std::string& name);
  // n elements of a state's array from element `first` into / out of `host` (a slice's buffer: page-locked, 4 KiB
  // aligned, room for kSlice elements, which the files' direct I/O may read or write a little past n into)
  void read(Kind kind, const State& s, int64_t first, int64_t n, float* host) const;
  void write(Kind kind, State& s, int64_t first, int64_t n, const float* host);
  std::vector<float> read_all(Kind kind, const State& s) const;
  // a piece of a gradient arriving: the first of the step's gradients of the state is copied, the others added
  void add(State& s, bool fresh, int64_t first, const float* host, int64_t n);
  // the state's first gradient of the step: its place (from accumulate() by `share`: its device within the share's
  // budget; host memory within the budget, or the file)
  void place(State& s, int64_t share = -1);
  double squares_of(const State& s) const;  // its gradient's sum of squares in fp64 (sum_squares' bits)
  // n elements of a state's gradient in the file from element `first` (a multiple of 1024) into / out of g (4 KiB
  // aligned, room for n rounded up to 1024), in a few parts at once: the disk takes more at once than one request
  void grad_io(bool writing, const State& s, int64_t first, int64_t n, float* g) const;
  // The new values of the parameter's elements [first, first + n) in every share that holds it, from the masters
  // after the step (host): bf16 parameters the masters rounded; an fp32 one (A_log, dt_bias) the masters as the
  // profile keeps it (under fp32_stream rounded through bf16, as the rollout loads it); a norm's widened copy for the
  // fp32 stream with them. Adds to the result's predicted change and count of changed weights (from the masters
  // before the step and the gradient).
  void write_back(State& s, const float* before, const float* after, const float* grad, int64_t first, int64_t n, Result& r);

  Rollout& rollout_;
  Config config_;
  std::vector<State> states_;                                // by name, then share
  std::map<std::pair<std::string, int64_t>, size_t> index_;  // (name, any holder share) -> state
  int64_t steps_ = 0;
  int files_[4] = {-1, -1, -1, -1};  // master, exp_avg, exp_avg_sq, grad (state_dir)
  int64_t grad_host_used_ = 0, grad_file_used_ = 0;  // the step's gradients' bytes in host memory, in the file
  std::vector<int64_t> grad_device_bytes_, grad_device_used_;  // by share: the budget of device memory, the step's bytes there
  int64_t last_device_used_ = 0;                                 // the last step's
  // the spread of the file's part: the step's placed and spilled bytes (as host arrays: whole pages), all the states'
  bool spill_spread_ = bundle::kSpillSpread;  // FRT_TRAIN_LM_SPILL_SPREAD
  int64_t grad_placed_ = 0, grad_spilled_ = 0, grad_total_ = 0;
  std::pair<int64_t, int64_t> last_placement_{0, 0};  // the last step's
  HostArray spill_;  // a stage of a gradient in the file, read and written back (kStage floats)
  bool direct_ = false;          // the files are opened for direct I/O
  // a slice's three arrays read (and written back) at once, a thread each: the disk takes more at once than one
  // stream of requests gives it (FRT_TRAIN_LM_OPTIMIZER_PARALLEL_IO=0: one after another)
  bool parallel_io_ = bundle::kParallelIo;
  // write_back's arrays kept from slice to slice (FRT_TRAIN_LM_OPTIMIZER_KEEP_BUFFERS=0: made for each slice, their
  // pages faulted in and zeroed every time)
  bool keep_buffers_ = bundle::kKeepBuffers;
  std::unique_ptr<uint16_t[]> back_halves_;
  std::unique_ptr<float[]> back_values_;
  bool report_ = false;  // FRT_TRAIN_LM_UPDATE_REPORT: the step's stages timed, printed at its end
  // the handover's times since the last step (host clocks, no waits for the devices; printed with the report or
  // FRT_TRAIN_LM_HANDOVER_TIMES): the thread that hands over waiting for the ring's room, the adder waiting for the
  // copies, adding in host memory, through the file (and the bytes)
  bool handover_times_ = false;
  double room_waited_ = 0.0, adder_copies_ = 0.0, adder_memory_ = 0.0, adder_file_ = 0.0;  // (the threads' sums)
  int64_t room_waits_ = 0, adder_file_bytes_ = 0;
  int64_t file_bytes_ = 0;       // the files' size
  Vision* tower_ = nullptr;
  void take_tower_gradients();

  // The step with every state in host memory (bundle::kDeviceStep): the slices spread over the devices the replicas hold,
  // a thread a device, each slice's arrays copied from the states (page-locked) and back, its new weights rounded on the
  // device and copied to every replica's share that holds the parameter (another device's over the link), its
  // first-order change summed there as write_back sums it. The same bits as the pipeline over host stages.
  struct SliceJob {
    State* s;
    int64_t first, n;
  };
  bool device_step_ = bundle::kDeviceStep;
  std::vector<std::pair<void*, size_t>> registered_;  // host arrays page-locked for the device step
  bool peers_enabled_ = false;
  void step_on_devices(const std::vector<SliceJob>& jobs, double lr, Result& r);

  // the replicas (the first decoder and its tower first) and the batch's order
  std::vector<Rollout*> replicas_;
  std::vector<Vision*> towers_;
  bool ordered_ = false;
  bool aborted_ = false;
  std::mutex place_mu_;                       // place()'s counters, from the replicas' threads
  std::vector<PinnedBuffer> row_stages_;      // ordered accumulate_rows: a replica's stage (the ring is the adder's)
  int64_t replica_of(const Rollout& rollout) const;
  int64_t replica_of(const Vision& tower) const;
  // the ring's pieces carry an event of their slot's device: a replica's shares, then its tower
  int64_t slots_per_replica() const { return static_cast<int64_t>(rollout_.parts_.size()) + 1; }
  int64_t slot_of(int64_t replica, int64_t share) const { return replica * slots_per_replica() + (share < 0 ? slots_per_replica() - 1 : share); }
  // waits for the state's turn at place `at` and holds it for the replica (once: the place's later pieces of it come
  // with the turn held); pass_turn() ends the place's turn (under mu_), and the places over without a piece after it
  // track: the turn goes on the replica's list (passed when its decoder's pieces are settled); a tower's turn does not
  // (take_tower passes it itself: the tower may run on a thread of its own beside the decoder's)
  void wait_turn(State& s, int64_t at, int64_t replica, bool track = true);
  void pass_turn(State& s);
  std::vector<std::vector<State*>> turns_held_;  // by replica: the states whose turn it holds
  std::set<int64_t> places_over_;          // the step's places that are over (end_place)
  // a gradient on the current device (the slot's) through the ring to the adder, behind the work queued on the stream
  void enqueue(State& s, bool fresh, int64_t slot, const float* gradient, int64_t count);

  // the gradients on their way from the devices: a ring of page-locked memory the pieces take room of in turn (as
  // many bytes as they have, so that a layer's many small gradients and its large ones are on their way at once), each
  // with an event of its share's device recorded after its copy. The pieces of the states in host memory are queued
  // in order for the adder thread, those of the states in the file for a thread of their own (the file's reads and
  // writes do not hold up the adds in memory; FRT_TRAIN_LM_FILE_THREAD=0: the adder takes them all); a state's
  // pieces are all in one queue, added in the order they came. The ring's rooms are given back in the order they
  // were taken, the oldest as soon as it is done.
  struct Held {
    int64_t room;  // the ring's bytes (with the end of the ring a piece skipped)
    bool done;
  };
  struct Arrival {
    State* s;
    bool fresh;
    int64_t first, n;
    float* data;   // in the ring
    Held* held;    // its room
    void* event;   // its slot's
    int64_t slot;  // (one decoder without replicas: its share)
  };
  PinnedBuffer ring_;
  mutable PinnedBuffer norm_stage_;  // a device's gradient read back for its sum of squares, a slice at a time
  int64_t ring_bytes_ = 0, ring_head_ = 0, ring_used_ = 0;  // the next piece's offset (or the start), the bytes held
  std::deque<Held> held_;                                  // the rooms held, oldest first
  std::vector<std::vector<void*>> free_events_;            // by slot
  std::vector<void*> all_events_;                          // with their devices (all_devices_), destroyed at the end
  std::vector<int> all_devices_;
  // the pieces of the states in host memory go to one of several adder threads by their state (a state's pieces all to
  // the same thread, in the order they come: the same adds), those in the file to one thread of their own
  std::vector<std::deque<Arrival>> arrivals_;
  std::deque<Arrival> file_arrivals_;
  int adders_ = bundle::kAdders;  // FRT_TRAIN_LM_ADDERS
  size_t adder_of(const State& s) const { return static_cast<size_t>(&s - states_.data()) % arrivals_.size(); }
  bool file_thread_ = bundle::kFileThread;
  size_t pending_ = 0;  // pieces queued or being added
  bool stop_ = false;
  std::exception_ptr adder_error_;
  std::mutex mu_;
  std::condition_variable cv_;
  std::thread adder_, filer_;
  std::vector<std::thread> more_adders_;
  void start_adder();
  void adder_loop(bool file, size_t which = 0);
  // room for `bytes` in the ring (waits for it) and an event of the slot's device (the current one): where the piece
  // goes, the room it holds; the caller queues the piece with them
  float* take_room(int64_t slot, int64_t bytes, Held*& held, void*& event);
};

}  // namespace flashrt_train::qwen3_5
