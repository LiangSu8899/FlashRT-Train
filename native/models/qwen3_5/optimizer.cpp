#include "models/qwen3_5/optimizer.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <array>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cmath>
#include <cstdlib>
#include <condition_variable>
#include <cstring>
#include <exception>
#include <filesystem>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <thread>

#include "core/safetensors.h"
#include "kernels/kernels.h"

namespace flashrt_train::qwen3_5 {
namespace {

constexpr int64_t kGrain = int64_t{1} << 22;  // elements of a host thread's piece of work
constexpr int64_t kAlign = 4096;              // the files' offsets and the sizes of their reads and writes
constexpr int64_t kStage = int64_t{1} << 26;  // elements of a gradient brought from a device at a time
constexpr int64_t kRingBytes = bundle::kRingBytes;  // the ring the gradients come through (FRT_TRAIN_LM_RING_MB)

int64_t aligned(int64_t bytes) { return (bytes + kAlign - 1) / kAlign * kAlign; }

// Runs f(first, last) over [0, n) in pieces of `grain` on a few threads; pieces are independent.
template <typename F>
void parallel_slices(int64_t n, F&& f, int64_t grain = kGrain) {
  const int64_t pieces = (n + grain - 1) / grain;
  if (pieces <= 1) {
    if (n > 0) f(int64_t{0}, n);
    return;
  }
  const int64_t threads = std::min<int64_t>(pieces, std::max(1u, std::min(16u, std::thread::hardware_concurrency())));
  std::vector<std::thread> pool;
  for (int64_t t = 0; t < threads; ++t) {
    pool.emplace_back([&, t] {
      for (int64_t s = t; s < pieces; s += threads) f(s * grain, std::min(n, (s + 1) * grain));
    });
  }
  for (auto& th : pool) th.join();
}

// The sum of squares in fp64 of x[first, last), in order: a piece's (every sum of squares here is of such pieces).
[[gnu::noinline]] double piece_squares(const float* x, int64_t first, int64_t last) {
  double s = 0.0;
  for (int64_t i = first; i < last; ++i) s += static_cast<double>(x[i]) * x[i];
  return s;
}

// The sums of squares in fp64 of a host array's pieces of a fixed size (each summed in order), appended to `parts`.
void square_parts(const float* x, int64_t n, std::vector<double>& parts) {
  const int64_t pieces = (n + kGrain - 1) / kGrain;
  const size_t at = parts.size();
  parts.resize(at + static_cast<size_t>(std::max<int64_t>(pieces, 1)), 0.0);
  parallel_slices(n, [&](int64_t first, int64_t last) { parts[at + static_cast<size_t>(first / kGrain)] = piece_squares(x, first, last); });
}

// The sum of squares of a host array in fp64: pieces of a fixed size summed in order, the pieces' sums in order
// (the same bits whatever the threads, and whether the array is given at once or in runs of a multiple of kGrain).
double sum_squares(const float* x, int64_t n) {
  std::vector<double> part;
  square_parts(x, n, part);
  double total = 0.0;
  for (const double p : part) total += p;
  return total;
}

bool trained(const std::string& name, const Param& p) { return !p.pieces.empty() && !name.starts_with("mtp."); }

int64_t width_of(const Param& p) { return numel(p.shape) / p.shape.at(0); }

// A host allocation aligned for direct I/O.
struct Aligned {
  float* data = nullptr;
  explicit Aligned(int64_t bytes) {
    data = static_cast<float*>(std::aligned_alloc(kAlign, static_cast<size_t>(aligned(std::max<int64_t>(bytes, 4)))));
    if (data == nullptr) throw std::runtime_error("optimizer: out of host memory");
  }
  ~Aligned() { std::free(data); }
  Aligned(const Aligned&) = delete;
  Aligned& operator=(const Aligned&) = delete;
};

// Reads or writes all `bytes` at `offset` (a direct read or write of a multiple of 4 KiB is not cut short but for
// the kernel's limit of a call, itself a multiple of 4 KiB).
void transfer(bool writing, int fd, void* buffer, int64_t bytes, int64_t offset) {
  char* at = static_cast<char*>(buffer);
  while (bytes > 0) {
    const ssize_t done = writing ? ::pwrite(fd, at, static_cast<size_t>(bytes), offset) : ::pread(fd, at, static_cast<size_t>(bytes), offset);
    if (done < 0) {
      if (errno == EINTR) continue;
      throw std::runtime_error(std::string("optimizer: ") + (writing ? "writing" : "reading") + " the states: " + std::strerror(errno));
    }
    if (done == 0) throw std::runtime_error("optimizer: reading the states: the file ends early");
    at += done;
    bytes -= done;
    offset += done;
  }
}

// The checkpoint's tensors by name: the files' mappings and entries.
struct Sources {
  std::vector<std::unique_ptr<SafetensorsFile>> files;
  std::map<std::string, std::pair<const SafetensorsFile*, const SafetensorsEntry*>> tensors;
  std::vector<std::string> order;  // the files' tensors in file order, then entry order

  explicit Sources(const std::string& dir) {
    std::vector<std::string> paths;
    for (const auto& entry : std::filesystem::directory_iterator(dir)) {
      const std::string name = entry.path().filename().string();
      if (name.starts_with("model") && name.ends_with(".safetensors")) paths.push_back(entry.path().string());
    }
    std::sort(paths.begin(), paths.end());
    for (const std::string& path : paths) {
      files.push_back(std::make_unique<SafetensorsFile>(path));
      for (const SafetensorsEntry& e : files.back()->entries()) {
        tensors[e.name] = {files.back().get(), &e};
        order.push_back(e.name);
      }
    }
  }
  // n elements of a tensor from element i (row-major) in fp32
  static void run(const std::pair<const SafetensorsFile*, const SafetensorsEntry*>& t, int64_t i, int64_t n, float* out) {
    const SafetensorsEntry& e = *t.second;
    const uint8_t* data = t.first->data(e);
    if (e.dtype == DType::F32) {
      std::memcpy(out, data + i * 4, static_cast<size_t>(n) * 4);
    } else if (e.dtype == DType::BF16) {
      const uint16_t* v = reinterpret_cast<const uint16_t*>(data) + i;
      for (int64_t j = 0; j < n; ++j) out[j] = bf16_to_f32(v[j]);
    } else {
      throw std::runtime_error("optimizer: " + e.name + " is neither bf16 nor fp32");
    }
  }
};

// A state's masters from the checkpoint, through its pieces (every element of the parameter from one piece; a
// piece is as wide as the parameter, `width`).
void fill(const Sources& sources, const std::vector<Piece>& pieces, int64_t width, int64_t count, const std::string& name, float* out) {
  int64_t filled = 0;
  for (const Piece& piece : pieces) {
    const auto found = sources.tensors.find(piece.source);
    if (found == sources.tensors.end()) throw std::runtime_error("optimizer: the checkpoint has no " + piece.source);
    if (piece.cols != width) throw std::runtime_error("optimizer: a piece of " + name + " is not as wide as the parameter");
    const SafetensorsEntry& e = *found->second.second;
    const int64_t source_width = numel(e.shape) / e.shape.at(0);
    if (piece.source_col == 0 && piece.cols == source_width) {  // whole rows: one run
      parallel_slices(piece.rows * piece.cols, [&](int64_t a, int64_t b) {
        Sources::run(found->second, piece.source_row * source_width + a, b - a, out + piece.row * width + a);
      });
    } else {
      parallel_slices(
          piece.rows,
          [&](int64_t a, int64_t b) {
            for (int64_t r = a; r < b; ++r)
              Sources::run(found->second, (piece.source_row + r) * source_width + piece.source_col, piece.cols, out + (piece.row + r) * width);
          },
          std::max<int64_t>(1, kGrain / std::max<int64_t>(piece.cols, 1)));
    }
    filled += piece.rows * piece.cols;
  }
  if (filled != count) throw std::runtime_error("optimizer: the pieces of " + name + " do not cover it");
}

}  // namespace

Optimizer::Optimizer(Rollout& rollout, const Config& config) : rollout_(rollout), config_(config) {
  if (config_.grad_host_bytes > 0 && config_.state_dir.empty()) throw std::runtime_error("optimizer: a budget of host memory for the gradients needs the state files (state_dir)");
  if (const char* how = std::getenv("FRT_TRAIN_LM_OPTIMIZER_PARALLEL_IO")) parallel_io_ = std::string(how) != "0";
  if (const char* how = std::getenv("FRT_TRAIN_LM_OPTIMIZER_KEEP_BUFFERS")) keep_buffers_ = std::string(how) != "0";
  if (const char* how = std::getenv("FRT_TRAIN_LM_DEVICE_STEP")) device_step_ = std::string(how) != "0";
  report_ = std::getenv("FRT_TRAIN_LM_UPDATE_REPORT") != nullptr;
  handover_times_ = std::getenv("FRT_TRAIN_LM_HANDOVER_TIMES") != nullptr;
  if (const char* how = std::getenv("FRT_TRAIN_LM_SPILL_SPREAD")) spill_spread_ = std::string(how) != "0";
  if (const char* how = std::getenv("FRT_TRAIN_LM_FILE_THREAD")) file_thread_ = std::string(how) != "0";
  if (const char* how = std::getenv("FRT_TRAIN_LM_ADDERS")) adders_ = std::max(1, std::atoi(how));
  arrivals_.resize(static_cast<size_t>(adders_));
  grad_device_bytes_.assign(rollout_.parts_.size(), 0);
  grad_device_used_.assign(rollout_.parts_.size(), 0);
  replicas_ = {&rollout_};
  towers_ = {nullptr};
  // the trained parameters, by name then share; a whole one once with every share that holds it
  std::map<std::string, std::vector<int64_t>> holders;
  for (auto& owned : rollout_.parts_)
    for (const auto& [name, p] : owned->params)
      if (trained(name, p)) holders[name].push_back(owned->index);
  for (auto& [name, shares] : holders) {
    std::sort(shares.begin(), shares.end());
    const Param& first = rollout_.parts_[static_cast<size_t>(shares[0])]->param(name);
    if (first.whole) {
      State s;
      s.name = name;
      s.holders = shares;
      s.count = numel(first.shape);
      s.pieces = first.pieces;
      states_.push_back(std::move(s));
    } else {
      for (const int64_t share : shares) {
        const Param& p = rollout_.parts_[static_cast<size_t>(share)]->param(name);
        if (p.whole) throw std::runtime_error("optimizer: " + name + " is whole on one share and cut on another");
        State s;
        s.name = name;
        s.holders = {share};
        s.count = numel(p.shape);
        s.pieces = p.pieces;
        states_.push_back(std::move(s));
      }
    }
  }
  for (size_t i = 0; i < states_.size(); ++i)
    for (const int64_t share : states_[i].holders) index_[{states_[i].name, share}] = i;

  if (!config_.state_dir.empty()) {
    std::filesystem::create_directories(config_.state_dir);
    int64_t bytes = 0;
    for (State& s : states_) {
      s.offset = bytes;
      bytes += aligned(s.count * 4);
    }
    const char* names[4] = {"master.f32", "exp_avg.f32", "exp_avg_sq.f32", "grad.f32"};
    // direct I/O where the file system has it: a step reads and writes the states once, the page cache is no help
    auto open_all = [&](int flags) {
      for (int k = 0; k < 4; ++k) {
        const std::string path = config_.state_dir + "/" + names[k];
        files_[k] = ::open(path.c_str(), O_RDWR | O_CREAT | O_TRUNC | flags, 0644);
        if (files_[k] < 0) {
          const int error = errno;
          for (int j = 0; j < k; ++j) ::close(std::exchange(files_[j], -1));
          if (flags != 0 && error == EINVAL) return false;
          throw std::runtime_error("optimizer: cannot open " + path + ": " + std::strerror(error));
        }
      }
      return true;
    };
    direct_ = open_all(O_DIRECT);
    if (!direct_) open_all(0);
    for (const int fd : files_)  // a file of holes: the moments start at zero (the gradients' file: the space, unused but past the budget)
      if (::ftruncate(fd, bytes) != 0) throw std::runtime_error(std::string("optimizer: cannot size the state files: ") + std::strerror(errno));
    file_bytes_ = bytes;
  }
  // the masters from the checkpoint, through the pieces
  const Sources sources(rollout_.model_dir());
  for (State& s : states_) {
    const int64_t width = width_of(rollout_.parts_[static_cast<size_t>(s.holders[0])]->param(s.name));
    if (files_[0] < 0) {
      s.master.resize(static_cast<size_t>(s.count));
      fill(sources, s.pieces, width, s.count, s.name, s.master.data());
      s.exp_avg.assign(static_cast<size_t>(s.count), 0.0f);
      s.exp_avg_sq.assign(static_cast<size_t>(s.count), 0.0f);
    } else {
      const Aligned master(s.count * 4);
      fill(sources, s.pieces, width, s.count, s.name, master.data);
      for (int64_t first = 0; first < s.count; first += kSlice) write(kMaster, s, first, std::min(kSlice, s.count - first), master.data + first);
    }
  }
}

Optimizer::~Optimizer() {
  if (adder_.joinable()) {
    {
      std::lock_guard<std::mutex> lock(mu_);
      stop_ = true;
    }
    cv_.notify_all();
    adder_.join();
    for (std::thread& t : more_adders_) t.join();
    if (filer_.joinable()) filer_.join();
  }
  for (size_t k = 0; k < all_events_.size(); ++k) {
    DeviceScope scope(all_devices_[k]);
    event_destroy(all_events_[k]);
  }
  for (const auto& [data, bytes] : registered_) host_unregister(data);  // (before the arrays are freed)
  for (const int fd : files_)
    if (fd >= 0) ::close(fd);
}

void Optimizer::start_adder() {
  if (adder_.joinable()) return;
  // FRT_TRAIN_LM_RING_MB: the ring's size (the devices go on while the adder is at most so much behind; the adds'
  // order is the arrivals' whatever the size; at least a piece's kStage floats)
  ring_bytes_ = kRingBytes;
  if (const char* e = std::getenv("FRT_TRAIN_LM_RING_MB"); e != nullptr && std::atoll(e) > 0) ring_bytes_ = std::atoll(e) << 20;
  ring_bytes_ = std::max(aligned(ring_bytes_), kStage * 4);
  ring_ = PinnedBuffer(static_cast<size_t>(ring_bytes_));
  ring_head_ = ring_used_ = 0;
  free_events_.assign(replicas_.size() * static_cast<size_t>(slots_per_replica()), {});
  adder_ = std::thread([this] { adder_loop(false, 0); });
  for (size_t k = 1; k < arrivals_.size(); ++k) more_adders_.emplace_back([this, k] { adder_loop(false, k); });
  if (file_thread_) filer_ = std::thread([this] { adder_loop(true); });
}

void Optimizer::adder_loop(bool file, size_t which) {
  std::deque<Arrival>& queue = file ? file_arrivals_ : arrivals_[which];
  for (;;) {
    Arrival a{};
    {
      std::unique_lock<std::mutex> lock(mu_);
      cv_.wait(lock, [&] { return stop_ || !queue.empty(); });
      if (queue.empty()) return;
      a = queue.front();
      queue.pop_front();
    }
    using Clock = std::chrono::steady_clock;
    const auto t0 = Clock::now();
    auto t1 = t0;
    try {
      event_synchronize(a.event);
      t1 = Clock::now();
      add(*a.s, a.fresh, a.first, a.data, a.n);
    } catch (...) {
      std::lock_guard<std::mutex> lock(mu_);
      if (!adder_error_) adder_error_ = std::current_exception();
    }
    const auto t2 = Clock::now();
    {
      std::lock_guard<std::mutex> lock(mu_);
      adder_copies_ += std::chrono::duration<double>(t1 - t0).count();
      (a.s->spilled ? adder_file_ : adder_memory_) += std::chrono::duration<double>(t2 - t1).count();
      if (a.s->spilled) adder_file_bytes_ += a.n * 4;
      a.held->done = true;  // its room, and every older one done, given back
      while (!held_.empty() && held_.front().done) {
        ring_used_ -= held_.front().room;
        held_.pop_front();
      }
      free_events_[static_cast<size_t>(a.slot)].push_back(a.event);
      --a.s->queued;
      --pending_;
    }
    cv_.notify_all();
  }
}

float* Optimizer::take_room(int64_t slot, int64_t bytes, Held*& held, void*& event) {
  bytes = aligned(bytes);
  if (bytes > ring_bytes_) throw std::runtime_error("optimizer: a piece larger than the gradients' ring");
  std::unique_lock<std::mutex> lock(mu_);
  // the held room runs from (ring_head_ - ring_used_) around to ring_head_; a piece that does not fit before the
  // ring's end starts it again at 0 and holds the end it skips
  int64_t at = 0, room = 0;
  const auto fits = [&] {
    if (adder_error_ != nullptr) return true;
    if (ring_used_ == 0) ring_head_ = 0;
    const int64_t skip = ring_head_ + bytes > ring_bytes_ ? ring_bytes_ - ring_head_ : 0;
    if (ring_used_ + skip + bytes > ring_bytes_) return false;
    at = skip > 0 ? 0 : ring_head_;
    room = skip + bytes;
    return true;
  };
  if (!fits()) {
    const auto t0 = std::chrono::steady_clock::now();
    cv_.wait(lock, fits);
    room_waited_ += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    ++room_waits_;
  }
  if (adder_error_) std::rethrow_exception(adder_error_);
  ring_head_ = at + bytes == ring_bytes_ ? 0 : at + bytes;
  ring_used_ += room;
  held_.push_back(Held{room, false});
  held = &held_.back();  // (a deque's elements stay where they are as others come and go at its ends)
  ++pending_;
  std::vector<void*>& events = free_events_[static_cast<size_t>(slot)];
  if (events.empty()) {
    lock.unlock();
    event = event_create();  // (the current device: the share's)
    lock.lock();
    all_events_.push_back(event);
    all_devices_.push_back(current_device());
  } else {
    event = events.back();
    events.pop_back();
  }
  return reinterpret_cast<float*>(static_cast<char*>(ring_.data()) + at);
}

void Optimizer::flush() {
  std::unique_lock<std::mutex> lock(mu_);
  cv_.wait(lock, [&] { return pending_ == 0 || adder_error_ != nullptr; });
  if (adder_error_) std::rethrow_exception(adder_error_);
}

Optimizer::HostArray::~HostArray() { std::free(data_); }

size_t Optimizer::HostArray::bytes_of(size_t n) {
  constexpr size_t kPage = size_t{2} << 20;
  return (std::max<size_t>(n, 1) * sizeof(float) + kPage - 1) / kPage * kPage;
}

void Optimizer::HostArray::release() {
  std::free(std::exchange(data_, nullptr));
  size_ = 0;
}

void Optimizer::HostArray::allocate(size_t n) {
  if (n == size_) return;
  std::free(std::exchange(data_, nullptr));
  size_ = 0;
  constexpr size_t kPage = size_t{2} << 20;
  const size_t bytes = bytes_of(n);
  data_ = static_cast<float*>(std::aligned_alloc(kPage, bytes));
  if (data_ == nullptr) throw std::runtime_error("optimizer: out of host memory for the gradients");
  ::madvise(data_, bytes, MADV_HUGEPAGE);  // a hint: without it (or without the kernel's support) small pages
  size_ = n;
}

void Optimizer::read(Kind kind, const State& s, int64_t first, int64_t n, float* host) const {
  if (kind == kGrad && files_[0] < 0) throw std::runtime_error("optimizer: the gradients' file without the state files");
  if (files_[0] < 0) {
    const std::vector<float>& v = kind == kMaster ? s.master : kind == kExpAvg ? s.exp_avg : s.exp_avg_sq;
    std::memcpy(host, v.data() + first, static_cast<size_t>(n) * 4);
    return;
  }
  transfer(false, files_[kind], host, aligned(n * 4), s.offset + first * 4);
}

void Optimizer::write(Kind kind, State& s, int64_t first, int64_t n, const float* host) {
  if (kind == kGrad && files_[0] < 0) throw std::runtime_error("optimizer: the gradients' file without the state files");
  if (files_[0] < 0) {
    std::vector<float>& v = kind == kMaster ? s.master : kind == kExpAvg ? s.exp_avg : s.exp_avg_sq;
    std::memcpy(v.data() + first, host, static_cast<size_t>(n) * 4);
    return;
  }
  transfer(true, files_[kind], const_cast<float*>(host), aligned(n * 4), s.offset + first * 4);
}

Optimizer::State& Optimizer::state(int64_t share, const std::string& name) {
  const auto it = index_.find({name, share});
  if (it == index_.end()) throw std::runtime_error("optimizer: share " + std::to_string(share) + " has no trained parameter " + name);
  return states_[it->second];
}

void Optimizer::add(State& s, bool fresh, int64_t first, const float* host, int64_t n) {
  if (s.spilled) {  // through a stage's buffer: read (the first: not), added to, written back
    spill_.allocate(static_cast<size_t>(kStage));
    float* g = spill_.data();
    for (int64_t done = 0; done < n; done += kStage) {
      const int64_t m = std::min(kStage, n - done);
      if (fresh) {
        parallel_slices(m, [&](int64_t a, int64_t b) { std::memcpy(g + a, host + done + a, static_cast<size_t>(b - a) * 4); });
      } else {
        grad_io(false, s, first + done, m, g);
        parallel_slices(m, [&](int64_t a, int64_t b) {
          for (int64_t i = a; i < b; ++i) g[i] += host[done + i];
        });
      }
      grad_io(true, s, first + done, m, g);
    }
    return;
  }
  float* g = s.grad.data() + first;
  if (fresh) {
    parallel_slices(n, [&](int64_t a, int64_t b) { std::memcpy(g + a, host + a, static_cast<size_t>(b - a) * 4); });
  } else {
    parallel_slices(n, [&](int64_t a, int64_t b) {
      for (int64_t i = a; i < b; ++i) g[i] += host[i];
    });
  }
}

void Optimizer::accumulate(int64_t share, const std::string& name, const float* gradient, int64_t count) {
  State& s = state(share, name);
  if (count != s.count) throw std::runtime_error("optimizer: a gradient of " + s.name + " of another size than the parameter");
  const bool fresh = !s.has_grad;
  if (fresh) place(s, share);  // here, before the adder writes it
  s.has_grad = true;
  DeviceScope scope(rollout_.parts_.at(static_cast<size_t>(share))->device);
  if (s.on_device.data() != nullptr) {  // on the share's device, behind the work that wrote the gradient
    float* g = static_cast<float*>(s.on_device.data());
    if (fresh) {
      copy_device_to_device(g, gradient, static_cast<size_t>(count) * 4);
    } else {
      kernels::add_f32(g, gradient, g, count);  // (host memory's g[i] += x[i])
    }
    return;
  }
  if (ordered_) throw std::runtime_error("optimizer: ordered, a gradient of " + s.name + " without its place in the batch");
  start_adder();
  enqueue(s, fresh, share, gradient, count);
}

void Optimizer::enqueue(State& s, bool fresh, int64_t slot, const float* gradient, int64_t count) {
  for (int64_t first = 0; first < count; first += kStage) {
    const int64_t n = std::min(kStage, count - first);
    Held* held = nullptr;
    void* event = nullptr;
    float* data = take_room(slot, n * 4, held, event);
    copy_device_to_host_async(data, gradient + first, static_cast<size_t>(n) * 4);  // behind the work that wrote it
    event_record(event);
    {
      std::lock_guard<std::mutex> lock(mu_);
      ++s.queued;
      (file_thread_ && s.spilled ? file_arrivals_ : arrivals_[adder_of(s)]).push_back(Arrival{&s, fresh, first, n, data, held, event, slot});
    }
    cv_.notify_all();
  }
}

void Optimizer::accumulate_host(int64_t share, const std::string& name, const float* gradient, int64_t count) {
  if (ordered_) throw std::runtime_error("optimizer: ordered, a host gradient of " + name + " without its place in the batch");
  flush();  // after what is on its way
  State& s = state(share, name);
  if (count != s.count) throw std::runtime_error("optimizer: a gradient of " + s.name + " of another size than the parameter");
  const bool fresh = !s.has_grad;
  if (fresh) place(s);
  add(s, fresh, 0, gradient, count);
  s.has_grad = true;
}

void Optimizer::accumulate_rows(int64_t share, const std::string& name, const float* gradient, int64_t width, const std::vector<int64_t>& rows) {
  if (ordered_) throw std::runtime_error("optimizer: ordered, rows of a gradient of " + name + " without their place in the batch");
  flush();  // after what is on its way: the adder idle, its stages and the gradients' file this thread's
  State& s = state(share, name);
  if (width <= 0 || width > kStage || s.count % width != 0) throw std::runtime_error("optimizer: rows of " + s.name + " of a width that is not its");
  const int64_t table = s.count / width;
  for (size_t i = 0; i < rows.size(); ++i)
    if (rows[i] < 0 || rows[i] >= table || (i > 0 && rows[i] <= rows[i - 1])) throw std::runtime_error("optimizer: the rows of " + s.name + " are not ascending rows of it");
  if (!s.has_grad) {  // the other rows' zeros, as accumulate()'s first copy has them
    place(s);
    if (!s.spilled) {
      float* g = s.grad.data();
      parallel_slices(s.count, [&](int64_t a, int64_t b) { std::memset(g + a, 0, static_cast<size_t>(b - a) * 4); });
    } else {
      const int64_t length = aligned(s.count * 4);
      if (::fallocate(files_[kGrad], FALLOC_FL_PUNCH_HOLE | FALLOC_FL_KEEP_SIZE, s.offset, length) != 0) {  // (a file system without holes: zeros written)
        const int64_t piece = std::min<int64_t>(length, kStage * 4);
        const Aligned zeros(piece);
        std::memset(zeros.data, 0, static_cast<size_t>(piece));
        for (int64_t at = 0; at < length; at += piece) transfer(true, files_[kGrad], zeros.data, std::min(piece, length - at), s.offset + at);
      }
    }
  }
  s.has_grad = true;
  if (rows.empty()) return;
  start_adder();  // (its ring: idle after the flush)
  DeviceScope scope(rollout_.parts_.at(static_cast<size_t>(share))->device);
  float* stage = static_cast<float*>(ring_.data());
  const int64_t per = kStage / width;  // rows a stage
  for (size_t at = 0; at < rows.size(); at += static_cast<size_t>(per)) {
    const int64_t n = std::min<int64_t>(per, static_cast<int64_t>(rows.size() - at));
    const int64_t* r = rows.data() + at;
    copy_device_to_host(stage, gradient + static_cast<int64_t>(at) * width, static_cast<size_t>(n * width) * 4);
    if (!s.spilled) {
      float* g = s.grad.data();
      parallel_slices(
          n,
          [&](int64_t a, int64_t b) {
            for (int64_t i = a; i < b; ++i) {
              float* d = g + r[i] * width;
              const float* x = stage + i * width;
              for (int64_t j = 0; j < width; ++j) d[j] += x[j];
            }
          },
          std::max<int64_t>(1, kGrain / width));
      continue;
    }
    // in the file: the rows in runs of whole blocks (rows sharing a block in one run), a run read, added to, written back
    struct Run {
      int64_t lo, hi, first, last;  // the file's bytes [lo, hi), the rows [first, last) of this stage
    };
    std::vector<Run> runs;
    for (int64_t i = 0; i < n; ++i) {
      const int64_t start = s.offset + r[i] * width * 4, lo = start / kAlign * kAlign, hi = aligned(start + width * 4);
      if (!runs.empty() && (lo < runs.back().hi || (lo == runs.back().hi && runs.back().hi - runs.back().lo < kStage))) {
        runs.back().hi = std::max(runs.back().hi, hi);
        runs.back().last = i + 1;
      } else {
        runs.push_back(Run{lo, hi, i, i + 1});
      }
    }
    const int64_t threads = std::min<int64_t>(static_cast<int64_t>(runs.size()), 16);
    std::vector<std::exception_ptr> failed(static_cast<size_t>(threads));
    std::vector<std::thread> pool;
    for (int64_t t = 0; t < threads; ++t)
      pool.emplace_back([&, t] {
        try {
          for (size_t k = static_cast<size_t>(t); k < runs.size(); k += static_cast<size_t>(threads)) {
            const Run& run = runs[k];
            const Aligned buffer(run.hi - run.lo);
            transfer(false, files_[kGrad], buffer.data, run.hi - run.lo, run.lo);
            for (int64_t i = run.first; i < run.last; ++i) {
              float* d = buffer.data + (s.offset + r[i] * width * 4 - run.lo) / 4;
              const float* x = stage + i * width;
              for (int64_t j = 0; j < width; ++j) d[j] += x[j];
            }
            transfer(true, files_[kGrad], buffer.data, run.hi - run.lo, run.lo);
          }
        } catch (...) {
          failed[static_cast<size_t>(t)] = std::current_exception();
        }
      });
    for (auto& th : pool) th.join();
    for (const std::exception_ptr& e : failed)
      if (e) std::rethrow_exception(e);
  }
}

// ---- replicas and the batch's order ------------------------------------------------------------------------------

void Optimizer::add_replica(Rollout& rollout, Vision* tower) {
  if (ordered_ || adder_.joinable()) throw std::runtime_error("optimizer: a replica is added before the batch's order and before any gradient");
  if (&rollout == &rollout_ || std::find(replicas_.begin(), replicas_.end(), &rollout) != replicas_.end()) throw std::runtime_error("optimizer: a replica added twice");
  if (rollout.profile() != rollout_.profile() || rollout.parts_.size() != rollout_.parts_.size() || rollout.model_dir() != rollout_.model_dir())
    throw std::runtime_error("optimizer: a replica of another checkpoint, profile or cut");
  for (size_t p = 0; p < rollout_.parts_.size(); ++p) {  // the same parameters in the same places
    const auto& mine = rollout_.parts_[p]->params;
    const auto& its = rollout.parts_[p]->params;
    if (mine.size() != its.size()) throw std::runtime_error("optimizer: a replica's share holds other parameters");
    for (const auto& [name, param] : mine) {
      const auto found = its.find(name);
      if (found == its.end() || found->second.shape != param.shape || found->second.dtype != param.dtype || found->second.whole != param.whole)
        throw std::runtime_error("optimizer: a replica's " + name + " is not the first decoder's");
    }
  }
  if ((tower_ != nullptr) != (tower != nullptr)) throw std::runtime_error("optimizer: a replica's tower, as the first decoder's (add_tower first)");
  if (tower != nullptr) {
    if (std::find(towers_.begin(), towers_.end(), tower) != towers_.end()) throw std::runtime_error("optimizer: a tower of two replicas");
    if (tower->parameters() != tower_->parameters()) throw std::runtime_error("optimizer: a replica's tower of other parameters");
  }
  replicas_.push_back(&rollout);
  towers_.push_back(tower);
}

void Optimizer::set_ordered(bool ordered) {
  if (ordered == ordered_) return;
  flush();
  for (const State& s : states_)
    if (s.has_grad) throw std::runtime_error("optimizer: the batch's order is set between steps");
  if (ordered) {
    if (config_.grad_host_bytes > 0) throw std::runtime_error("optimizer: ordered, the gradients stay in host memory (no budget for them)");
    for (const int64_t b : grad_device_bytes_)
      if (b > 0) throw std::runtime_error("optimizer: ordered, the gradients stay in host memory (no device budget for them)");
    start_adder();  // here, before the replicas' threads hand over
    row_stages_.resize(replicas_.size());
    turns_held_.assign(replicas_.size(), {});
  } else if (replicas_.size() > 1) {
    throw std::runtime_error("optimizer: replicas add their gradients in the batch's order");
  }
  ordered_ = ordered;
  for (State& s : states_) s.next_place = 0, s.held = false;
  places_over_.clear();
}

int64_t Optimizer::replica_of(const Rollout& rollout) const {
  for (size_t r = 0; r < replicas_.size(); ++r)
    if (replicas_[r] == &rollout) return static_cast<int64_t>(r);
  throw std::runtime_error("optimizer: a gradient of a decoder that is not one of its replicas");
}

int64_t Optimizer::replica_of(const Vision& tower) const {
  for (size_t r = 0; r < towers_.size(); ++r)
    if (towers_[r] == &tower) return static_cast<int64_t>(r);
  throw std::runtime_error("optimizer: gradients of a tower that is not one of its replicas'");
}

void Optimizer::wait_turn(State& s, int64_t at, int64_t replica, bool track) {
  std::unique_lock<std::mutex> lock(mu_);
  std::vector<State*>& mine = turns_held_.at(static_cast<size_t>(replica));
  if (s.held && s.next_place == at && std::find(mine.begin(), mine.end(), &s) != mine.end()) return;  // (its turn, held)
  if (at < s.next_place || places_over_.count(at) > 0) throw std::runtime_error("optimizer: " + s.name + " given at place " + std::to_string(at) + " after its turn");
  const auto ready = [&] { return adder_error_ != nullptr || aborted_ || (s.next_place == at && !s.held); };
  if (!cv_.wait_for(lock, std::chrono::seconds(60), ready)) {  // (a turn that never comes is a defect: say which)
    std::fprintf(stderr, "optimizer: %s at place %lld waits for a minute: the state takes place %lld next (%s)\n", s.name.c_str(), static_cast<long long>(at),
                 static_cast<long long>(s.next_place), s.held ? "its turn held" : "not held");
    cv_.wait(lock, ready);
  }
  if (adder_error_) std::rethrow_exception(adder_error_);
  if (aborted_) throw std::runtime_error("optimizer: the step was given up (a replica failed)");
  s.held = true;
  if (track) mine.push_back(&s);
}

void Optimizer::pass_turn(State& s) {
  s.held = false;
  ++s.next_place;
  while (places_over_.count(s.next_place) > 0) ++s.next_place;  // (over without a piece of it)
}

void Optimizer::settled(const Rollout& rollout) {
  if (!ordered_) return;
  const int64_t replica = replica_of(rollout);
  {
    std::lock_guard<std::mutex> lock(mu_);
    std::vector<State*>& mine = turns_held_.at(static_cast<size_t>(replica));
    for (State* s : mine) pass_turn(*s);
    mine.clear();
  }
  cv_.notify_all();
}

void Optimizer::end_place(int64_t at) {
  if (!ordered_) throw std::runtime_error("optimizer: a place is over in the batch's order only");
  {
    std::lock_guard<std::mutex> lock(mu_);
    for (const std::vector<State*>& mine : turns_held_)
      for (const State* s : mine)
        if (s->next_place == at) throw std::runtime_error("optimizer: place " + std::to_string(at) + " is over with the turn of " + s->name + " held");
    places_over_.insert(at);
    for (State& s : states_)
      if (s.next_place == at && !s.held) pass_turn(s);
  }
  cv_.notify_all();
}

void Optimizer::abort() {
  {
    std::lock_guard<std::mutex> lock(mu_);
    aborted_ = true;
  }
  cv_.notify_all();
}

void Optimizer::accumulate(const Rollout& rollout, int64_t share, const std::string& name, const float* gradient, int64_t count, int64_t at) {
  if (!ordered_) {
    if (&rollout != &rollout_) throw std::runtime_error("optimizer: a replica's gradient without the batch's order");
    accumulate(share, name, gradient, count);
    return;
  }
  if (at < 0) throw std::runtime_error("optimizer: ordered, a gradient of " + name + " without its place in the batch");
  const int64_t replica = replica_of(rollout);
  State& s = state(share, name);
  if (count != s.count) throw std::runtime_error("optimizer: a gradient of " + s.name + " of another size than the parameter");
  wait_turn(s, at, replica);  // (held until the group is settled)
  const bool fresh = !s.has_grad;
  if (fresh) {
    std::lock_guard<std::mutex> lock(place_mu_);
    place(s, share);
  }
  s.has_grad = true;
  DeviceScope scope(rollout.parts_.at(static_cast<size_t>(share))->device);
  enqueue(s, fresh, slot_of(replica, share), gradient, count);
}

void Optimizer::accumulate_rows(const Rollout& rollout, int64_t share, const std::string& name, const float* gradient, int64_t width, const std::vector<int64_t>& rows,
                                int64_t at) {
  if (!ordered_) {
    if (&rollout != &rollout_) throw std::runtime_error("optimizer: a replica's gradient without the batch's order");
    accumulate_rows(share, name, gradient, width, rows);
    return;
  }
  if (at < 0) throw std::runtime_error("optimizer: ordered, rows of a gradient of " + name + " without their place in the batch");
  const int64_t replica = replica_of(rollout);
  State& s = state(share, name);
  if (width <= 0 || width > kStage || s.count % width != 0) throw std::runtime_error("optimizer: rows of " + s.name + " of a width that is not its");
  const int64_t table = s.count / width;
  for (size_t i = 0; i < rows.size(); ++i)
    if (rows[i] < 0 || rows[i] >= table || (i > 0 && rows[i] <= rows[i - 1])) throw std::runtime_error("optimizer: the rows of " + s.name + " are not ascending rows of it");
  wait_turn(s, at, replica);  // (held until the group is settled)
  {
    {  // the state's pieces queued before (a whole gradient of it from an earlier place) added first
      std::unique_lock<std::mutex> lock(mu_);
      cv_.wait(lock, [&] { return s.queued == 0 || adder_error_ != nullptr; });
      if (adder_error_) std::rethrow_exception(adder_error_);
    }
    if (!s.has_grad) {  // the other rows' zeros, as a whole gradient's first copy has them
      {
        std::lock_guard<std::mutex> lock(place_mu_);
        place(s);
      }
      float* g = s.grad.data();
      parallel_slices(s.count, [&](int64_t a, int64_t b) { std::memset(g + a, 0, static_cast<size_t>(b - a) * 4); });
    }
    s.has_grad = true;
    if (!rows.empty()) {
      DeviceScope scope(rollout.parts_.at(static_cast<size_t>(share))->device);
      PinnedBuffer& stage_buffer = row_stages_.at(static_cast<size_t>(replica));
      if (stage_buffer.data() == nullptr) stage_buffer = PinnedBuffer(static_cast<size_t>(kStage) * 4);
      float* stage = static_cast<float*>(stage_buffer.data());
      float* g = s.grad.data();
      const int64_t per = kStage / width;  // rows a stage
      for (size_t done = 0; done < rows.size(); done += static_cast<size_t>(per)) {
        const int64_t n = std::min<int64_t>(per, static_cast<int64_t>(rows.size() - done));
        const int64_t* r = rows.data() + done;
        copy_device_to_host(stage, gradient + static_cast<int64_t>(done) * width, static_cast<size_t>(n * width) * 4);  // (behind the work that wrote it)
        parallel_slices(
            n,
            [&](int64_t a, int64_t b) {
              for (int64_t i = a; i < b; ++i) {
                float* d = g + r[i] * width;
                const float* x = stage + i * width;
                for (int64_t j = 0; j < width; ++j) d[j] += x[j];
              }
            },
            std::max<int64_t>(1, kGrain / width));
      }
    }
  }
}

void Optimizer::take_tower(Vision& tower, int64_t at) {
  if (!ordered_) throw std::runtime_error("optimizer: a trajectory's tower gradients are taken in the batch's order (set_ordered)");
  if (at < 0) throw std::runtime_error("optimizer: a tower's gradients without their place in the batch");
  const int64_t replica = replica_of(tower);
  DeviceScope scope(tower.device());
  cuda_synchronize();  // the trajectory's backward through the tower over (its gradients whole)
  for (State& s : states_) {
    if (s.tower_name.empty()) continue;
    const float* g = tower.grad(s.tower_name);
    if (g == nullptr) continue;  // (no piece: the place passes it when it is over)
    wait_turn(s, at, replica, false);  // (held here alone: the decoder's settling does not pass it)
    const bool fresh = !s.has_grad;
    if (fresh) {
      std::lock_guard<std::mutex> lock(place_mu_);
      s.grad.allocate(static_cast<size_t>(s.count));  // (in host memory: the tower's are small)
      s.spilled = false;
    }
    s.has_grad = true;
    enqueue(s, fresh, slot_of(replica, -1), g, s.count);
    {
      std::lock_guard<std::mutex> lock(mu_);
      pass_turn(s);
    }
    cv_.notify_all();
  }
  cuda_synchronize();  // the copies out of the tower's gradients over before they go
  tower.zero_grads();
}

void Optimizer::set_grad_host_bytes(int64_t bytes) {
  flush();
  if (bytes > 0 && files_[0] < 0) throw std::runtime_error("optimizer: a budget of host memory for the gradients needs the state files (state_dir)");
  config_.grad_host_bytes = bytes;
}

void Optimizer::set_grad_device_bytes(int64_t share, int64_t bytes) {
  flush();
  if (share < 0 || share >= static_cast<int64_t>(grad_device_bytes_.size()) || bytes < 0) throw std::runtime_error("optimizer: a device budget of no share or a negative one");
  for (const State& s : states_)
    if (s.has_grad) throw std::runtime_error("optimizer: a device budget set while a step's gradients accumulate");
  grad_device_bytes_[static_cast<size_t>(share)] = bytes;
}

int64_t Optimizer::grad_device_used() const {
  int64_t total = 0;
  for (const int64_t b : grad_device_used_) total += b;
  return total > 0 ? total : last_device_used_;
}

void Optimizer::place(State& s, int64_t share) {
  const int64_t bytes = static_cast<int64_t>(HostArray::bytes_of(static_cast<size_t>(s.count)));
  // a device's: a state its share alone holds, within the share's budget
  if (share >= 0 && s.tower_name.empty() && s.holders.size() == 1 && s.holders[0] == share) {
    const size_t k = static_cast<size_t>(share);
    const int64_t room = aligned(s.count * 4);
    if (grad_device_bytes_[k] > 0 && grad_device_used_[k] + room <= grad_device_bytes_[k]) {
      DeviceScope scope(rollout_.parts_[k]->device);
      s.on_device = DeviceBuffer(static_cast<size_t>(room));
      grad_device_used_[k] += room;
      grad_placed_ += bytes;
      return;
    }
  }
  int64_t budget = config_.grad_host_bytes;
  s.spilled = budget > 0 && grad_host_used_ + bytes > budget;
  if (budget > 0)
    for (const int64_t b : grad_device_bytes_) budget += b;  // (the file's part below: of what neither memory takes)
  if (!s.spilled && budget > 0 && spill_spread_) {
    if (grad_total_ == 0)  // (the tower's not: take_tower_gradients keeps them in host memory outside the budget)
      for (const State& t : states_)
        if (t.tower_name.empty()) grad_total_ += static_cast<int64_t>(HostArray::bytes_of(static_cast<size_t>(t.count)));
    // the file's part of the bytes placed so far kept within its part of all (what does not fit in the budget)
    if (grad_total_ > budget)
      s.spilled = static_cast<double>(grad_spilled_ + bytes) * static_cast<double>(grad_total_) <=
                  static_cast<double>(grad_total_ - budget) * static_cast<double>(grad_placed_ + bytes);
  }
  grad_placed_ += bytes;
  if (s.spilled) {
    grad_spilled_ += bytes;
    grad_file_used_ += s.count * 4;
  } else {
    s.grad.allocate(static_cast<size_t>(s.count));
    grad_host_used_ += bytes;
  }
}

void Optimizer::grad_io(bool writing, const State& s, int64_t first, int64_t n, float* g) const {
  if (files_[kGrad] < 0) throw std::runtime_error("optimizer: the gradients' file without the state files");
  constexpr int64_t kParts = 4;
  const int64_t per = ((n + kParts - 1) / kParts + 1023) / 1024 * 1024;  // elements: a multiple of 4 KiB
  std::exception_ptr failed[kParts];
  std::vector<std::thread> pool;
  for (int64_t k = 0; k < kParts && k * per < n; ++k)
    pool.emplace_back([&, k] {
      const int64_t a = k * per, c = std::min(per, n - a);
      try {
        transfer(writing, files_[kGrad], g + a, aligned(c * 4), s.offset + (first + a) * 4);
      } catch (...) {
        failed[k] = std::current_exception();
      }
    });
  for (auto& t : pool) t.join();
  for (const auto& e : failed)
    if (e) std::rethrow_exception(e);
}

double Optimizer::squares_of(const State& s) const {
  if (s.on_device.data() != nullptr) {  // read back a slice at a time: the same pieces of the sum as in host memory
    static_assert(kSlice % kGrain == 0, "a slice is whole pieces of the sum");
    std::vector<double> part;
    if (norm_stage_.nbytes() < static_cast<size_t>(std::min(kSlice, s.count)) * 4) norm_stage_ = PinnedBuffer(static_cast<size_t>(kSlice) * 4);
    float* buffer = static_cast<float*>(norm_stage_.data());  // page-locked: the copies at the bus's rate
    DeviceScope scope(rollout_.parts_[static_cast<size_t>(s.holders[0])]->device);
    for (int64_t first = 0; first < s.count; first += kSlice) {
      const int64_t n = std::min(kSlice, s.count - first);
      copy_device_to_host(buffer, static_cast<const float*>(s.on_device.data()) + first, static_cast<size_t>(n) * 4);
      square_parts(buffer, n, part);
    }
    double total = 0.0;
    for (const double p : part) total += p;
    return total;
  }
  if (!s.spilled) return sum_squares(s.grad.data(), static_cast<int64_t>(s.grad.size()));
  static_assert(kSlice % kGrain == 0, "a run of the file is whole pieces of the sum");
  std::vector<double> part;
  const Aligned buffer(std::min(kSlice, s.count) * 4);
  for (int64_t first = 0; first < s.count; first += kSlice) {
    const int64_t n = std::min(kSlice, s.count - first);
    grad_io(false, s, first, n, buffer.data);
    square_parts(buffer.data, n, part);
  }
  double total = 0.0;
  for (const double p : part) total += p;
  return total;
}

void Optimizer::add_tower(Vision& tower) {
  if (tower_ != nullptr) throw std::runtime_error("optimizer: a tower was added already");
  flush();  // the states move as the list grows
  const Sources sources(rollout_.model_dir());
  const size_t first_new = states_.size();
  for (const auto& [name, count] : tower.parameters()) {
    State s;
    s.name = "model.visual." + name;
    s.tower_name = name;
    s.count = count;
    const auto found = sources.tensors.find(s.name);
    if (found == sources.tensors.end()) throw std::runtime_error("optimizer: the checkpoint has no " + s.name);
    const SafetensorsEntry& e = *found->second.second;
    if (e.dtype != DType::F32 || numel(e.shape) != count) throw std::runtime_error("optimizer: " + s.name + " is not the tower's fp32 parameter");
    const int64_t rows = e.shape.at(0);
    s.pieces = {Piece{s.name, 0, 0, rows, count / rows, 0}};
    states_.push_back(std::move(s));
  }
  for (size_t i = first_new; i < states_.size(); ++i) index_[{states_[i].name, -1}] = i;
  if (files_[0] >= 0) {
    for (size_t i = first_new; i < states_.size(); ++i) {
      states_[i].offset = file_bytes_;
      file_bytes_ += aligned(states_[i].count * 4);
    }
    for (const int fd : files_)
      if (::ftruncate(fd, file_bytes_) != 0) throw std::runtime_error(std::string("optimizer: cannot size the state files: ") + std::strerror(errno));
  }
  for (size_t i = first_new; i < states_.size(); ++i) {
    State& s = states_[i];
    const int64_t width = s.pieces[0].cols;
    if (files_[0] < 0) {
      s.master.resize(static_cast<size_t>(s.count));
      fill(sources, s.pieces, width, s.count, s.name, s.master.data());
      s.exp_avg.assign(static_cast<size_t>(s.count), 0.0f);
      s.exp_avg_sq.assign(static_cast<size_t>(s.count), 0.0f);
    } else {
      const Aligned master(s.count * 4);
      fill(sources, s.pieces, width, s.count, s.name, master.data);
      for (int64_t first = 0; first < s.count; first += kSlice) write(kMaster, s, first, std::min(kSlice, s.count - first), master.data + first);
    }
  }
  tower_ = &tower;
  towers_[0] = &tower;
}

// The tower's accumulated gradients into its states', from its device.
void Optimizer::take_tower_gradients() {
  if (tower_ == nullptr) return;
  DeviceScope scope(tower_->device());
  cuda_synchronize();
  for (State& s : states_) {
    if (s.tower_name.empty()) continue;
    const float* g = tower_->grad(s.tower_name);
    if (g == nullptr) continue;
    s.grad.allocate(static_cast<size_t>(s.count));  // (in host memory, whatever the budget: the tower's are small)
    s.spilled = false;
    copy_device_to_host(s.grad.data(), g, static_cast<size_t>(s.count) * 4);
    s.has_grad = true;
  }
}

void Optimizer::write_back(State& s, const float* before, const float* after, const float* grads, int64_t first, int64_t n, Result& r) {
  if (!s.tower_name.empty()) {  // fp32, computed with as it is: the master is the value
    const int64_t pieces = (n + kGrain - 1) / kGrain;
    std::vector<double> predicted(static_cast<size_t>(std::max<int64_t>(pieces, 1)), 0.0);
    std::vector<int64_t> changed(predicted.size(), 0);
    const float* grad = grads;
    parallel_slices(n, [&](int64_t a, int64_t b) {
      double sum = 0.0;
      int64_t count = 0;
      for (int64_t i = a; i < b; ++i)
        if (after[i] != before[i]) {
          ++count;
          sum += static_cast<double>(grad[i]) * (static_cast<double>(after[i]) - static_cast<double>(before[i]));
        }
      predicted[static_cast<size_t>(a / kGrain)] = sum;
      changed[static_cast<size_t>(a / kGrain)] = count;
    });
    for (size_t i = 0; i < predicted.size(); ++i) {
      r.predicted += predicted[i];
      r.changed += changed[i];
      r.predicted_tower += predicted[i];
      r.changed_tower += changed[i];
    }
    for (Vision* tower : towers_) tower->set_parameter(s.tower_name, after, first, n);
    return;
  }
  const Param& p0 = rollout_.parts_[static_cast<size_t>(s.holders[0])]->param(s.name);
  const bool bf16 = p0.dtype == DType::BF16;
  if (!bf16 && p0.dtype != DType::F32) throw std::runtime_error("optimizer: " + s.name + " is neither bf16 nor fp32");
  // the weight the rollout computes with: the master rounded (bf16 parameters, and fp32 ones under fp32_stream,
  // which the rollout holds rounded through bf16), or the master
  const bool rounded = bf16 || rollout_.profile() == Profile::fp32_stream;
  std::vector<uint16_t> fresh_halves;
  std::vector<float> fresh_values;
  uint16_t* halves;
  float* values;  // the weights as fp32: an fp32 parameter's values, a norm's widened copy
  if (keep_buffers_) {  // (every element is written below before it is read)
    if (!back_halves_) {
      back_halves_.reset(new uint16_t[static_cast<size_t>(kSlice)]);
      back_values_.reset(new float[static_cast<size_t>(kSlice)]);
    }
    if (n > kSlice) throw std::runtime_error("optimizer: a slice of more than kSlice elements");
    halves = back_halves_.get();
    values = back_values_.get();
  } else {
    fresh_halves.resize(static_cast<size_t>(n));
    fresh_values.resize(static_cast<size_t>(n));
    halves = fresh_halves.data();
    values = fresh_values.data();
  }
  const int64_t pieces = (n + kGrain - 1) / kGrain;
  std::vector<double> predicted(static_cast<size_t>(std::max<int64_t>(pieces, 1)), 0.0);
  std::vector<int64_t> changed(predicted.size(), 0);
  const float* grad = grads;
  parallel_slices(n, [&](int64_t a, int64_t b) {
    double sum = 0.0;
    int64_t count = 0;
    for (int64_t i = a; i < b; ++i) {
      const uint16_t h = f32_to_bf16(after[i]);
      halves[static_cast<size_t>(i)] = h;
      const float now = rounded ? bf16_to_f32(h) : after[i];
      const float was = rounded ? bf16_to_f32(f32_to_bf16(before[i])) : before[i];
      values[static_cast<size_t>(i)] = now;
      if (now != was) {
        ++count;
        sum += static_cast<double>(grad[i]) * (static_cast<double>(now) - static_cast<double>(was));
      }
    }
    predicted[static_cast<size_t>(a / kGrain)] = sum;
    changed[static_cast<size_t>(a / kGrain)] = count;
  });
  for (size_t i = 0; i < predicted.size(); ++i) {
    r.predicted += predicted[i];
    r.changed += changed[i];
  }
  for (Rollout* replica : replicas_) {  // (every replica holds the same weights)
    for (const int64_t share : s.holders) {
      auto& part = *replica->parts_[static_cast<size_t>(share)];
      DeviceScope scope(part.device);
      Param& p = part.params.at(s.name);
      if (bf16) {
        copy_host_to_device(static_cast<uint16_t*>(p.data.data()) + first, halves, static_cast<size_t>(n) * 2);
        const auto wide = part.params.find(s.name + ".f32");
        if (wide != part.params.end()) copy_host_to_device(static_cast<float*>(wide->second.data.data()) + first, values, static_cast<size_t>(n) * 4);
      } else {
        copy_host_to_device(static_cast<float*>(p.data.data()) + first, values, static_cast<size_t>(n) * 4);
      }
    }
  }
}

void Optimizer::step_on_devices(const std::vector<SliceJob>& jobs, double lr, Result& r) {
  // the devices that hold a state: every replica's device of a share that does (a tower's: the towers'); the step runs on
  // all of them
  std::vector<std::vector<int>> candidates(jobs.size());
  std::vector<int> devices;
  for (size_t j = 0; j < jobs.size(); ++j) {
    const State& s = *jobs[j].s;
    if (!s.tower_name.empty()) {
      for (const Vision* tower : towers_) candidates[j].push_back(tower->device());
    } else {
      for (const Rollout* replica : replicas_)
        for (const int64_t share : s.holders) candidates[j].push_back(replica->parts_[static_cast<size_t>(share)]->device);
    }
    for (const int d : candidates[j])
      if (std::find(devices.begin(), devices.end(), d) == devices.end()) devices.push_back(d);
  }
  std::sort(devices.begin(), devices.end());
  if (!peers_enabled_) {  // a slice's weights go to the other replicas' devices over the link
    for (const int a : devices)
      for (const int b : devices)
        if (a < b) enable_peer_access(a, b);
    peers_enabled_ = true;
  }
  // the states page-locked once: their slices go to and from the devices without a host stage
  const auto t_register = std::chrono::steady_clock::now();
  {  // (a thread an array at a time: the kernel pins the pages of several at once)
    std::vector<std::pair<void*, size_t>> arrays;
    for (const SliceJob& job : jobs) {
      State& s = *job.s;
      if (job.first != 0) continue;
      for (const auto& [data, bytes] : {std::pair<void*, size_t>{s.master.data(), s.master.size() * 4}, {s.exp_avg.data(), s.exp_avg.size() * 4},
                                        {s.exp_avg_sq.data(), s.exp_avg_sq.size() * 4}, {s.grad.data(), static_cast<size_t>(s.count) * 4}}) {
        bool known = data == nullptr || bytes == 0;
        for (const auto& r : registered_) known = known || r.first == data;
        if (!known) arrays.emplace_back(data, bytes);
      }
    }
    std::atomic<size_t> next{0};
    std::mutex mu;
    std::vector<std::exception_ptr> errors(16);
    std::vector<std::thread> pinning;
    for (size_t k = 0; k < errors.size(); ++k)
      pinning.emplace_back([&, k] {
        try {
          for (size_t a = next++; a < arrays.size(); a = next++) {
            host_register(arrays[a].first, arrays[a].second);
            std::lock_guard<std::mutex> lock(mu);
            registered_.push_back(arrays[a]);
          }
        } catch (...) {
          errors[k] = std::current_exception();
        }
      });
    for (std::thread& th : pinning) th.join();
    for (const std::exception_ptr& e : errors)
      if (e) std::rethrow_exception(e);
  }
  const double registering = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_register).count();
  // a slice to the device with the fewest elements so far, whether it holds the parameter or not (the weights go over
  // the link to the shares that do; a tower's from its master): the devices are done together. FRT_TRAIN_LM_STEP_SPREAD=0:
  // the job's turn among the devices that hold it (a tower's weights and biases alternate: one device took every weight)
  static const bool spread = [] {
    const char* how = std::getenv("FRT_TRAIN_LM_STEP_SPREAD");
    return how == nullptr || std::string(how) != "0";
  }();
  std::vector<std::vector<size_t>> mine(devices.size());
  std::vector<int64_t> given(devices.size(), 0);
  for (size_t j = 0; j < jobs.size(); ++j) {
    const size_t w = static_cast<size_t>(spread ? std::min_element(given.begin(), given.end()) - given.begin()
                                                : std::find(devices.begin(), devices.end(), candidates[j][j % candidates[j].size()]) - devices.begin());
    mine[w].push_back(j);
    given[w] += jobs[j].n;
  }
  const int64_t pieces_max = kSlice / kGrain;
  PinnedBuffer host_sums(jobs.size() * static_cast<size_t>(pieces_max) * 8), host_counts(jobs.size() * static_cast<size_t>(pieces_max) * 8);
  double* all_sums = static_cast<double*>(host_sums.data());
  int64_t* all_counts = static_cast<int64_t*>(host_counts.data());
  std::vector<std::exception_ptr> failed(devices.size());
  // the towers' parameters from the masters after every slice is back (FRT_TRAIN_LM_TOWER_AFTER, default 1; 0: a tower
  // slice's as soon as it is back, its stream synchronized there: the host held a slice at a time, its device's queue
  // drained, the step's slowest device): the same values written
  static const bool tower_after = [] {
    const char* how = std::getenv("FRT_TRAIN_LM_TOWER_AFTER");
    return how == nullptr || std::string(how) != "0";
  }();
  std::vector<double> done_at(devices.size(), 0.0), queued_at(devices.size(), 0.0);  // (the report's: when a device's last slice was back, queued)
  std::vector<int64_t> moved(devices.size(), 0);                                       // (the report's: elements a device stepped)
  // (the report's: a device's seconds in its slices' copies in, kernels, weights to the decoders, copies out, summed over
  // the two streams, which overlap: what a slow device spends its time in)
  constexpr int kMarks = 5;
  std::vector<std::array<double, kMarks - 1>> spent(devices.size(), std::array<double, kMarks - 1>{});
  const auto t_start = std::chrono::steady_clock::now();
  std::vector<std::thread> workers;
  for (size_t w = 0; w < devices.size(); ++w) {
    workers.emplace_back([&, w] {
      try {
        const int d = devices[w];
        DeviceScope scope(d);
        void* const outer = compute_stream();
        // two sets of a slice's arrays, a stream each: one slice's copies beside the other's
        struct Set {
          void* stream = nullptr;
          DeviceBuffer master, grad, exp_avg, exp_avg_sq, before, halves, values, sums, counts;
        };
        Set sets[2];
        for (Set& set : sets) {
          set.stream = stream_create_nonblocking();
          for (DeviceBuffer* b : {&set.master, &set.grad, &set.exp_avg, &set.exp_avg_sq, &set.before, &set.values}) *b = DeviceBuffer(static_cast<size_t>(kSlice) * 4);
          set.halves = DeviceBuffer(static_cast<size_t>(kSlice) * 2);
          set.sums = DeviceBuffer(static_cast<size_t>(pieces_max) * 8);
          set.counts = DeviceBuffer(static_cast<size_t>(pieces_max) * 8);
        }
        std::vector<void*> marks;  // (the report's: kMarks a slice, on its stream)
        const auto mark = [&] {
          if (!report_) return;
          marks.push_back(event_timed_create());
          event_record(marks.back());
        };
        size_t k = 0;
        for (const size_t j : mine[w]) {
          Set& set = sets[k++ % 2];
          set_compute_stream(set.stream);
          const SliceJob& job = jobs[j];
          State& s = *job.s;
          const size_t bytes = static_cast<size_t>(job.n) * 4;
          moved[w] += job.n;
          float* master = static_cast<float*>(set.master.data());
          float* before = static_cast<float*>(set.before.data());
          float* grad = static_cast<float*>(set.grad.data());
          float* values = static_cast<float*>(set.values.data());
          uint16_t* halves = static_cast<uint16_t*>(set.halves.data());
          mark();
          copy_host_to_device_async(master, s.master.data() + job.first, bytes);
          copy_host_to_device_async(grad, s.grad.data() + job.first, bytes);
          copy_host_to_device_async(set.exp_avg.data(), s.exp_avg.data() + job.first, bytes);
          copy_host_to_device_async(set.exp_avg_sq.data(), s.exp_avg_sq.data() + job.first, bytes);
          mark();
          copy_device_to_device(before, master, bytes);
          kernels::adamw_step_foreach(DType::F32, master, grad, set.exp_avg.data(), set.exp_avg_sq.data(), job.n, r.coefficient, lr, config_.beta1, config_.beta2,
                                      config_.eps, config_.weight_decay, s.step);
          double* d_sums = static_cast<double*>(set.sums.data());
          int64_t* d_counts = static_cast<int64_t*>(set.counts.data());
          const int64_t pieces = (job.n + kGrain - 1) / kGrain;
          if (!s.tower_name.empty()) {  // fp32, computed with as it is
            kernels::weights_after_step_f32(before, master, grad, nullptr, nullptr, job.n, false, kGrain, d_sums, d_counts);
            mark();
          } else {  // the weights computed with, as write_back makes them
            const Param& p0 = rollout_.parts_[static_cast<size_t>(s.holders[0])]->param(s.name);
            const bool bf16 = p0.dtype == DType::BF16;
            const bool rounded = bf16 || rollout_.profile() == Profile::fp32_stream;
            kernels::weights_after_step_f32(before, master, grad, bf16 ? halves : nullptr, values, job.n, rounded, kGrain, d_sums, d_counts);
            mark();
            for (Rollout* replica : replicas_) {
              for (const int64_t share : s.holders) {
                auto& part = *replica->parts_[static_cast<size_t>(share)];
                Param& p = part.params.at(s.name);
                const auto put = [&](void* to, const void* from, size_t n) {
                  if (part.device == d) {
                    copy_device_to_device(to, from, n);
                  } else {
                    copy_peer_async(to, part.device, from, d, n);
                  }
                };
                if (bf16) {
                  put(static_cast<uint16_t*>(p.data.data()) + job.first, halves, static_cast<size_t>(job.n) * 2);
                  const auto wide = part.params.find(s.name + ".f32");
                  if (wide != part.params.end()) put(static_cast<float*>(wide->second.data.data()) + job.first, values, bytes);
                } else {
                  put(static_cast<float*>(p.data.data()) + job.first, values, bytes);
                }
              }
            }
          }
          mark();
          copy_device_to_host_async(s.master.data() + job.first, master, bytes);
          copy_device_to_host_async(s.exp_avg.data() + job.first, set.exp_avg.data(), bytes);
          copy_device_to_host_async(s.exp_avg_sq.data() + job.first, set.exp_avg_sq.data(), bytes);
          copy_device_to_host_async(all_sums + j * static_cast<size_t>(pieces_max), d_sums, static_cast<size_t>(pieces) * 8);
          copy_device_to_host_async(all_counts + j * static_cast<size_t>(pieces_max), d_counts, static_cast<size_t>(pieces) * 8);
          mark();
          if (!s.tower_name.empty() && !tower_after) {  // every tower's parameter from the master, once it is back
            stream_synchronize(set.stream);
            for (Vision* tower : towers_) tower->set_parameter(s.tower_name, s.master.data() + job.first, job.first, job.n);
          }
        }
        queued_at[w] = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
        for (Set& set : sets) {
          stream_synchronize(set.stream);
          stream_destroy(set.stream);
        }
        done_at[w] = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
        for (size_t i = 0; i + kMarks <= marks.size(); i += kMarks)
          for (size_t m = 0; m + 1 < kMarks; ++m) spent[w][m] += event_elapsed_ms(marks[i + m], marks[i + m + 1]) / 1e3;
        for (void* event : marks) event_destroy(event);
        set_compute_stream(outer);
      } catch (...) {
        failed[w] = std::current_exception();
      }
    });
  }
  for (std::thread& t : workers) t.join();
  for (const std::exception_ptr& e : failed)
    if (e) std::rethrow_exception(e);
  if (tower_after)  // (every slice's stream synchronized by its worker: the masters are back)
    for (const SliceJob& job : jobs)
      if (!job.s->tower_name.empty())
        for (Vision* tower : towers_) tower->set_parameter(job.s->tower_name, job.s->master.data() + job.first, job.first, job.n);
  // the first-order change, in the slices' order and each slice's pieces' (write_back's)
  for (size_t j = 0; j < jobs.size(); ++j) {
    const int64_t pieces = (jobs[j].n + kGrain - 1) / kGrain;
    const bool tower = !jobs[j].s->tower_name.empty();
    for (int64_t i = 0; i < pieces; ++i) {
      const double sum = all_sums[j * static_cast<size_t>(pieces_max) + static_cast<size_t>(i)];
      const int64_t count = all_counts[j * static_cast<size_t>(pieces_max) + static_cast<size_t>(i)];
      r.predicted += sum;
      r.changed += count;
      if (tower) {
        r.predicted_tower += sum;
        r.changed_tower += count;
      }
    }
  }
  if (report_) {
    std::fprintf(stderr, "optimizer step on %zu devices: %.2f s (%zu slices; the states page-locked in %.2f s)\n", devices.size(),
                 std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count(), jobs.size(), registering);
    for (size_t w = 0; w < devices.size(); ++w)  // 16 B an element in (master, gradient, moments), 12 out
      std::fprintf(stderr, "  device %d: %zu slices, %.2f G elements (%.1f GB in, %.1f GB out), queued by %.2f s, done at %.2f s: %.1f GB/s in, %.1f out; copies in %.2f, kernels %.2f, weights out %.2f, copies out %.2f s\n",
                   devices[w], mine[w].size(), moved[w] / 1e9, moved[w] * 16 / 1e9, moved[w] * 12 / 1e9, queued_at[w], done_at[w],
                   done_at[w] > 0 ? moved[w] * 16 / 1e9 / done_at[w] : 0.0, done_at[w] > 0 ? moved[w] * 12 / 1e9 / done_at[w] : 0.0, spent[w][0], spent[w][1], spent[w][2], spent[w][3]);
  }
}

Optimizer::Result Optimizer::step(double lr) {
  if (aborted_) throw std::runtime_error("optimizer: the step's gradients are a part of the batch's (a replica failed): no step");
  Result r;
  using Clock = std::chrono::steady_clock;
  auto sec = [](Clock::time_point a, Clock::time_point b) { return std::chrono::duration<double>(b - a).count(); };
  const auto t_start = Clock::now();
  flush();
  if (report_ || handover_times_)
    std::fprintf(stderr,
                 "the gradients' handover since the last step: the ring's room waited for %.2f s (%lld times); the adders: the copies %.2f s, "
                 "adding in host memory %.2f s, through the file %.2f s (%.2f GB)\n",
                 room_waited_, static_cast<long long>(room_waits_), adder_copies_, adder_memory_, adder_file_, adder_file_bytes_ / 1e9);
  room_waited_ = adder_copies_ = adder_memory_ = adder_file_ = 0.0;
  room_waits_ = adder_file_bytes_ = 0;
  if (!ordered_) take_tower_gradients();  // (ordered: taken a trajectory at a time)
  const auto t_flushed = Clock::now();
  // the global norm: a parameter's sum of squares in fp64, the parameters' in their order. The pieces of the gradients
  // in host memory all at once on a pool of threads first (FRT_TRAIN_LM_NORM_THREADS, default 64; 0: a state at a
  // time, as squares_of): the same pieces, each summed in order, added in the same order, so the same bits
  double squares = 0.0;
  {
    const char* how = std::getenv("FRT_TRAIN_LM_NORM_THREADS");
    const int64_t threads = std::min<int64_t>(how != nullptr ? std::atoll(how) : 64, std::max(1u, std::thread::hardware_concurrency()));
    std::vector<std::vector<double>> parts(states_.size());  // a state's pieces' sums (empty: squares_of at the sum)
    struct Task {
      size_t state;
      int64_t first, last;
    };
    std::vector<Task> tasks;
    if (threads > 0) {
      for (size_t i = 0; i < states_.size(); ++i) {
        const State& s = states_[i];
        if (!s.has_grad || s.on_device.data() != nullptr || s.spilled) continue;
        const int64_t n = static_cast<int64_t>(s.grad.size()), pieces = (n + kGrain - 1) / kGrain;
        parts[i].assign(static_cast<size_t>(std::max<int64_t>(pieces, 1)), 0.0);
        for (int64_t k = 0; k < pieces; ++k) tasks.push_back({i, k * kGrain, std::min(n, (k + 1) * kGrain)});
      }
      std::atomic<size_t> next{0};
      std::vector<std::thread> pool;
      for (int64_t w = 0; w < std::min<int64_t>(threads, static_cast<int64_t>(tasks.size())); ++w)
        pool.emplace_back([&] {
          for (size_t k = next++; k < tasks.size(); k = next++)
            parts[tasks[k].state][static_cast<size_t>(tasks[k].first / kGrain)] = piece_squares(states_[tasks[k].state].grad.data(), tasks[k].first, tasks[k].last);
        });
      for (std::thread& th : pool) th.join();
    }
    for (size_t i = 0; i < states_.size(); ++i) {
      const State& s = states_[i];
      if (!s.has_grad) continue;
      if (parts[i].empty()) {
        squares += squares_of(s);
      } else {  // (sum_squares: the pieces' sums in order)
        double total = 0.0;
        for (const double p : parts[i]) total += p;
        squares += total;
      }
    }
  }
  r.norm = std::sqrt(squares);
  const auto t_norm = Clock::now();
  double read_busy = 0.0, write_busy = 0.0, in_copies = 0.0, step_out = 0.0, back_busy = 0.0;  // (the report's)
  size_t slices = 0;
  if (!std::isfinite(r.norm)) {
    r.skipped = true;
  } else if (config_.max_grad_norm > 0.0) {
    // torch: clip_coef = max_norm / (total_norm + 1e-6), clamped at 1, in the norm's dtype (fp32)
    const float total = static_cast<float>(r.norm);
    r.coefficient = std::min(static_cast<float>(config_.max_grad_norm) / (total + 1e-6f), 1.0f);
  }
  if (!r.skipped) {
    ++steps_;
    // the slices, in the states' order; three stages at once: a thread reads slice j + 1's master and moments while
    // this one computes slice j on its device and another writes slice j - 1's back, through three sets of a slice's
    // page-locked arrays (master before, after, the two moments) taken in turn
    using Job = SliceJob;
    std::vector<Job> jobs;
    for (State& s : states_) {
      if (!s.has_grad) continue;
      ++s.step;
      ++r.parameters;
      for (int64_t first = 0; first < s.count; first += kSlice) jobs.push_back({&s, first, std::min(kSlice, s.count - first)});
    }
    // every state in host memory: the slices on the replicas' devices (step_on_devices); else the pipeline over host
    // stages below, a slice at a time on its holder's device (the states in files, or gradients on a device)
    bool on_devices = device_step_ && files_[0] < 0;
    for (const Job& job : jobs) on_devices = on_devices && !job.s->spilled && job.s->on_device.data() == nullptr;
    if (on_devices) {
      step_on_devices(jobs, lr, r);
    } else {
      constexpr size_t kSets = 3;
      int64_t largest = 1;
      for (const Job& job : jobs) largest = std::max(largest, job.n);
      const size_t bytes_max = static_cast<size_t>(aligned(largest * 4));  // what a slice's direct read or write may take
      bool any_spilled = false;  // (or on a device: a slice's gradient read back into the fifth array)
      for (const Job& job : jobs) any_spilled = any_spilled || job.s->spilled || job.s->on_device.data() != nullptr;
      std::array<std::array<PinnedBuffer, 5>, kSets> sets;  // master before, after, the two moments, a gradient from the file
      for (auto& set : sets)
        for (size_t k = 0; k < set.size(); ++k)
          if (k < 4 || any_spilled) set[k] = PinnedBuffer(bytes_max);
      auto host = [&](size_t j, int k) { return static_cast<float*>(sets[j % kSets][static_cast<size_t>(k)].data()); };
      std::mutex mu;
      std::condition_variable cv;
      size_t read_count = 0, computed = 0, written = 0;
      std::exception_ptr error;
      auto fail = [&](std::exception_ptr e) {
        std::lock_guard<std::mutex> lock(mu);
        if (!error) error = e;
        cv.notify_all();
      };
      auto wait_for = [&](auto ready) {
        std::unique_lock<std::mutex> lock(mu);
        cv.wait(lock, [&] { return error != nullptr || ready(); });
        return error == nullptr;
      };
      auto advance = [&](size_t& counter) {
        {
          std::lock_guard<std::mutex> lock(mu);
          ++counter;
        }
        cv.notify_all();
      };
      // a slice's three arrays (four: a gradient from the file): one after another, or (files and parallel_io_) at
      // once, a thread each
      auto three = [&](auto&& each, int arrays = 3) {
        if (!parallel_io_ || files_[0] < 0) {
          for (int k = 0; k < arrays; ++k) each(k);
          return;
        }
        std::exception_ptr failed[4];
        std::thread others[3];
        for (int k = 1; k < arrays; ++k)
          others[k - 1] = std::thread([&, k] {
            try {
              each(k);
            } catch (...) {
              failed[k] = std::current_exception();
            }
          });
        try {
          each(0);
        } catch (...) {
          failed[0] = std::current_exception();
        }
        for (auto& t : others)
          if (t.joinable()) t.join();
        for (const auto& e : failed)
          if (e) std::rethrow_exception(e);
      };
      std::thread reader([&] {
        try {
          for (size_t j = 0; j < jobs.size(); ++j) {
            if (!wait_for([&] { return j < written + kSets; })) return;  // the set's last slice written back
            const Job& job = jobs[j];
            const auto t0 = Clock::now();
            three([&](int k) { read(static_cast<Kind>(k), *job.s, job.first, job.n, host(j, k == 0 ? 0 : k == 3 ? 4 : k + 1)); }, job.s->spilled ? 4 : 3);
            read_busy += sec(t0, Clock::now());
            advance(read_count);
          }
        } catch (...) {
          fail(std::current_exception());
        }
      });
      std::thread writer([&] {
        try {
          for (size_t j = 0; j < jobs.size(); ++j) {
            if (!wait_for([&] { return j < computed; })) return;
            const Job& job = jobs[j];
            const auto t0 = Clock::now();
            three([&](int k) { write(static_cast<Kind>(k), *job.s, job.first, job.n, host(j, k + 1)); });
            write_busy += sec(t0, Clock::now());
            advance(written);
          }
        } catch (...) {
          fail(std::current_exception());
        }
      });
      try {
        std::map<int, std::array<DeviceBuffer, 4>> slots;  // a slice's arrays on each device
        for (size_t j = 0; j < jobs.size(); ++j) {
          if (!wait_for([&] { return j < read_count; })) break;
          const Job& job = jobs[j];
          State& s = *job.s;
          const int device = s.tower_name.empty() ? rollout_.parts_[static_cast<size_t>(s.holders[0])]->device : tower_->device();
          DeviceScope scope(device);
          auto& b = slots[device];
          if (b[0].data() == nullptr)
            for (auto& buffer : b) buffer = DeviceBuffer(bytes_max);
          const size_t bytes = static_cast<size_t>(job.n) * 4;
          const auto t0 = Clock::now();
          const float* held = s.on_device.data() != nullptr ? static_cast<const float*>(s.on_device.data()) + job.first : nullptr;  // on the device
          copy_host_to_device(b[0].data(), host(j, 0), bytes);
          const float* grad = s.spilled || held != nullptr ? host(j, 4) : s.grad.data() + job.first;
          if (held != nullptr) {
            copy_device_to_device(b[1].data(), held, bytes);  // (queued before the step on the same stream)
          } else {
            copy_host_to_device(b[1].data(), grad, bytes);
          }
          copy_host_to_device(b[2].data(), host(j, 2), bytes);
          copy_host_to_device(b[3].data(), host(j, 3), bytes);
          const auto t1 = Clock::now();
          kernels::adamw_step_foreach(DType::F32, b[0].data(), b[1].data(), b[2].data(), b[3].data(), job.n, r.coefficient, lr, config_.beta1, config_.beta2,
                                      config_.eps, config_.weight_decay, s.step);
          copy_device_to_host(host(j, 1), b[0].data(), bytes);
          copy_device_to_host(host(j, 2), b[2].data(), bytes);
          copy_device_to_host(host(j, 3), b[3].data(), bytes);
          if (held != nullptr) copy_device_to_host(host(j, 4), held, bytes);  // write_back reads it (the step does not write it)
          const auto t2 = Clock::now();
          write_back(s, host(j, 0), host(j, 1), grad, job.first, job.n, r);
          in_copies += sec(t0, t1);
          step_out += sec(t1, t2);
          back_busy += sec(t2, Clock::now());
          ++slices;
          advance(computed);
        }
      } catch (...) {
        fail(std::current_exception());
      }
      reader.join();
      writer.join();
      if (error) std::rethrow_exception(error);
    }
    for (Rollout* replica : replicas_)  // its rows of lm_head
      if (!replica->draft_list_host_.empty()) replica->set_draft_list(std::vector<int64_t>(replica->draft_list_host_));
  }
  if (report_)
    std::fprintf(stderr,
                 "optimizer step: %.2f s: flush %.2f, norm %.2f, %zu slices %.2f (reads %.2f, writes %.2f, busy: in copies %.2f, step and out %.2f, "
                 "write back %.2f)%s%s; the gradients %.2f GB in host memory, %.2f GB in the file\n",
                 sec(t_start, Clock::now()), sec(t_start, t_flushed), sec(t_flushed, t_norm), slices, sec(t_norm, Clock::now()), read_busy, write_busy, in_copies,
                 step_out, back_busy, parallel_io_ ? "" : " [one array at a time]", keep_buffers_ ? "" : " [buffers each slice]", grad_host_used_ / 1e9,
                 grad_file_used_ / 1e9);
  for (State& s : states_) {
    s.has_grad = false;
    s.spilled = false;
    s.next_place = 0, s.held = false;
    if (config_.grad_host_bytes > 0) s.grad.release();
    if (s.on_device.data() != nullptr) {
      DeviceScope scope(rollout_.parts_[static_cast<size_t>(s.holders[0])]->device);
      s.on_device = DeviceBuffer();
    }
  }
  {  // the batch's order starts again at place 0 (every place of this step was over)
    std::lock_guard<std::mutex> lock(mu_);
    places_over_.clear();
  }
  if (config_.grad_host_bytes > 0) spill_.release();
  if ((report_ || handover_times_) && config_.grad_host_bytes > 0)
    std::fprintf(stderr, "the gradients' places: %.3f GB in host memory, %.3f GB in the file, %.3f GB in device memory (as whole pages: %.3f of %.3f GB placed, %.3f spilled)\n",
                 grad_host_used_ / 1e9, grad_file_used_ / 1e9, grad_device_used() / 1e9, grad_placed_ / 1e9, grad_total_ / 1e9, grad_spilled_ / 1e9);
  last_placement_ = {grad_host_used_, grad_file_used_};
  last_device_used_ = grad_device_used();
  grad_host_used_ = grad_file_used_ = 0;
  for (int64_t& b : grad_device_used_) b = 0;
  grad_placed_ = grad_spilled_ = grad_total_ = 0;
  for (Vision* tower : towers_)
    if (tower != nullptr) tower->zero_grads();
  return r;
}

std::vector<float> Optimizer::read_all(Kind kind, const State& s) const {
  std::vector<float> out(static_cast<size_t>(s.count));
  if (files_[0] < 0) {
    const std::vector<float>& v = kind == kMaster ? s.master : kind == kExpAvg ? s.exp_avg : s.exp_avg_sq;
    std::copy(v.begin(), v.end(), out.begin());
    return out;
  }
  const Aligned buffer(std::min(kSlice, s.count) * 4);
  for (int64_t first = 0; first < s.count; first += kSlice) {
    const int64_t n = std::min(kSlice, s.count - first);
    read(kind, s, first, n, buffer.data);
    std::memcpy(out.data() + first, buffer.data, static_cast<size_t>(n) * 4);
  }
  return out;
}

void Optimizer::save(const std::string& dir) const {
  std::filesystem::create_directories(dir);
  const std::string from = rollout_.model_dir();
  const Sources sources(from);
  // the states that hold a piece of each source tensor
  std::map<std::string, std::vector<const State*>> by_source;
  for (const State& s : states_) {
    std::vector<std::string> seen;
    for (const Piece& piece : s.pieces)
      if (std::find(seen.begin(), seen.end(), piece.source) == seen.end()) {
        seen.push_back(piece.source);
        by_source[piece.source].push_back(&s);
      }
  }
  std::vector<SafetensorsTensor> tensors;
  for (const std::string& name : sources.order) {
    const SafetensorsEntry& e = *sources.tensors.at(name).second;
    tensors.push_back(SafetensorsTensor{name, e.dtype, e.shape, nullptr});
  }
  std::vector<uint8_t> bytes;  // the tensor being written
  const State* held = nullptr;  // the state whose master was read last (a stacked state covers several tensors)
  std::vector<float> master;
  write_safetensors(dir + "/model.safetensors", tensors, {{"format", "pt"}}, [&](size_t i) {
    SafetensorsTensor& t = tensors[i];
    const auto& source = sources.tensors.at(t.name);
    const auto trained_here = by_source.find(t.name);
    if (trained_here == by_source.end()) {  // as it was
      t.data = source.first->data(*source.second);
      return;
    }
    const int64_t n = numel(t.shape), width = n / t.shape.at(0);
    std::vector<float> values(static_cast<size_t>(n), 0.0f);
    std::vector<uint8_t> covered(static_cast<size_t>(n), 0);
    for (const State* s : trained_here->second) {
      if (s != held) {
        master = read_all(kMaster, *s);
        held = s;
      }
      for (const Piece& piece : s->pieces) {  // a piece is as wide as its parameter (checked when the masters were read)
        if (piece.source != t.name) continue;
        for (int64_t r = 0; r < piece.rows; ++r)
          for (int64_t col = 0; col < piece.cols; ++col) {
            const int64_t at = (piece.source_row + r) * width + piece.source_col + col;
            values[static_cast<size_t>(at)] = master[static_cast<size_t>((piece.row + r) * piece.cols + col)];
            covered[static_cast<size_t>(at)] = 1;
          }
      }
    }
    if (std::find(covered.begin(), covered.end(), 0) != covered.end()) throw std::runtime_error("optimizer: the masters do not cover " + t.name);
    if (t.dtype == DType::BF16) {
      bytes.resize(static_cast<size_t>(n) * 2);
      uint16_t* out = reinterpret_cast<uint16_t*>(bytes.data());
      for (int64_t j = 0; j < n; ++j) out[j] = f32_to_bf16(values[static_cast<size_t>(j)]);
    } else if (t.dtype == DType::F32) {
      bytes.resize(static_cast<size_t>(n) * 4);
      std::memcpy(bytes.data(), values.data(), bytes.size());
    } else {
      throw std::runtime_error("optimizer: " + t.name + " is neither bf16 nor fp32");
    }
    t.data = bytes.data();
  });
  for (const auto& entry : std::filesystem::directory_iterator(from)) {
    const std::string name = entry.path().filename().string();
    if (name.starts_with("model") && name.ends_with(".safetensors")) continue;
    if (!entry.is_regular_file()) continue;
    std::filesystem::copy_file(entry.path(), std::filesystem::path(dir) / name, std::filesystem::copy_options::overwrite_existing);
  }
}

Optimizer::View Optimizer::view(int64_t share, const std::string& name) const {
  const_cast<Optimizer*>(this)->flush();
  const auto it = index_.find({name, share});
  if (it == index_.end()) return {};
  const State& s = states_[it->second];
  View out;
  out.found = true;
  out.state = it->second;
  out.master = read_all(kMaster, s);
  out.exp_avg = read_all(kExpAvg, s);
  out.exp_avg_sq = read_all(kExpAvgSq, s);
  if (s.on_device.data() != nullptr) {
    out.grad.resize(static_cast<size_t>(s.count));
    DeviceScope scope(rollout_.parts_[static_cast<size_t>(s.holders[0])]->device);
    copy_device_to_host(out.grad.data(), s.on_device.data(), static_cast<size_t>(s.count) * 4);
  } else if (s.spilled && s.has_grad) {
    out.grad = read_all(kGrad, s);
  } else {
    out.grad.assign(s.grad.data(), s.grad.data() + s.grad.size());
  }
  out.step = s.step;
  out.has_grad = s.has_grad;
  return out;
}

std::vector<std::pair<int64_t, std::string>> Optimizer::parameters() const {
  std::vector<std::pair<int64_t, std::string>> out;
  for (const State& s : states_) out.emplace_back(s.holders.empty() ? int64_t{-1} : s.holders[0], s.name);
  return out;
}

}  // namespace flashrt_train::qwen3_5
