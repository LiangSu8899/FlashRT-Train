#include "models/qwen3_5/update.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

#include <cerrno>
#include <cstring>
#include <filesystem>

#include <algorithm>
#include <chrono>
#include <numeric>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <stdexcept>

#include "kernels/kernels.h"

#include <cuda_runtime_api.h>

namespace flashrt_train::qwen3_5 {
namespace {

std::string layer_name(int64_t layer, const char* rest) { return "layers." + std::to_string(layer) + "." + rest; }

uint16_t to_bf16(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  u += 0x7fffu + ((u >> 16) & 1u);
  return static_cast<uint16_t>(u >> 16);
}

// c [m, n] fp32 (+)= a^T b, a [rows, m] and b [rows, n] bf16: a weight's gradient from the adjoint of a product's
// output and the product's input.
void weight_grad(Blas& blas, const uint16_t* a, int64_t m, const uint16_t* b, int64_t n, int64_t rows, float* c, bool accumulate = true) {
  blas.matmul(DType::BF16, DType::F32, true, a, rows, m, m, rows * m, false, b, rows, n, n, rows * n, c, n, m * n, 1, 1.0f, accumulate ? 1.0f : 0.0f);
}

// dx [rows, in] fp32 (+)= dy [rows, out] w [out, in]: a product's input adjoint, the fp32 sums kept.
void input_grad(Blas& blas, const uint16_t* dy, const uint16_t* w, float* dx, int64_t rows, int64_t in, int64_t out, bool accumulate) {
  blas.matmul(DType::BF16, DType::F32, false, dy, rows, out, out, rows * out, false, w, out, in, in, out * in, dx, in, rows * in, 1, 1.0f, accumulate ? 1.0f : 0.0f);
}

// c [batch][m][n] fp32 = alpha op(a) op(b) + beta c over a batch of bf16 matrices, each array with its own stride
// from a batch element to the next (the elements may be the first rows of longer arrays).
void products(Blas& blas, bool ta, const uint16_t* a, int64_t a_rows, int64_t a_cols, int64_t a_stride, bool tb, const uint16_t* b, int64_t b_rows, int64_t b_cols,
              int64_t b_stride, float* c, int64_t c_cols, int64_t c_stride, int64_t batch, float alpha = 1.0f, float beta = 0.0f) {
  blas.matmul(DType::BF16, DType::F32, ta, a, a_rows, a_cols, a_cols, a_stride, tb, b, b_rows, b_cols, b_cols, b_stride, c, c_cols, c_stride, batch, alpha, beta);
}

}  // namespace

Update::Update(Rollout& rollout, int64_t chunk, int64_t stride) : rollout_(rollout), chunk_(chunk), stride_(stride) {
  if (rollout_.profile() != Profile::fp32_stream) throw std::runtime_error("update: the fp32_stream profile only");
  if (chunk_ <= 0) throw std::runtime_error("update: a chunk of no rows");
  if (stride_ < 0) throw std::runtime_error("update: a negative stride");
  if (const char* how = std::getenv("FRT_TRAIN_LM_ATTENTION_SOFTMAX")) {  // fused by default (timed on the target: faster, the same bits)
    if (std::string(how) != "fused" && std::string(how) != "split") throw std::runtime_error("FRT_TRAIN_LM_ATTENTION_SOFTMAX: fused or split");
    fused_softmax_ = std::string(how) == "fused";
  }
  // the candidates' switches, read when an update is made (a process can make updates of several)
  if (const char* how = std::getenv("FRT_TRAIN_LM_DELTA_KEEP_ROWS")) keep_rows_ = std::string(how) != "0";
  if (const char* how = std::getenv("FRT_TRAIN_LM_BOUNDARY_PREFETCH")) prefetch_on_ = std::string(how) != "0";
  if (const char* how = std::getenv("FRT_TRAIN_LM_BOUNDARY_MEMORY")) memory_store_ = std::string(how) != "0";
  if (const char* how = std::getenv("FRT_TRAIN_LM_WRITE_SIDE")) write_side_ = std::string(how) != "0";
  if (const char* how = std::getenv("FRT_TRAIN_LM_DH_COLUMNS")) dh_columns_ = std::string(how) != "0";
  if (const char* how = std::getenv("FRT_TRAIN_LM_SPREAD_HALVES")) spread_halves_ = std::string(how) != "0";
  if (const char* how = std::getenv("FRT_TRAIN_LM_SPAN_MIXER_LAST")) mixer_last_ = std::string(how) != "0";
  if (const char* how = std::getenv("FRT_TRAIN_LM_DELTA_OVERLAP")) delta_overlap_ = std::string(how) != "0";
  if (const char* how = std::getenv("FRT_TRAIN_LM_SPAN_INPUT_ASYNC")) input_async_ = std::string(how) != "0";
  if (const char* how = std::getenv("FRT_TRAIN_LM_SPAN_TAKE")) span_take_ = std::string(how) != "0";
  {  // (the rollout's, set by every update made: an A/B's arms each set it)
    const char* how = std::getenv("FRT_TRAIN_LM_SPAN_ASYNC");
    rollout_.span_async = how == nullptr ? bundle::kSpanAsync : std::string(how) != "0";
  }
  if (const char* how = std::getenv("FRT_TRAIN_LM_HANDOVER_SIDE")) handover_side_ = std::string(how) != "0";
  if (const char* how = std::getenv("FRT_TRAIN_LM_WIDE_GRADS")) wide_grads_ = std::string(how) != "0";
  if (const char* how = std::getenv("FRT_TRAIN_LM_WIDE_PIECES")) rollout_.wide_pieces = std::string(how) != "0";  // (the rollout's, from here on)
  // the rollout's pinned products: calls of so many rows and more by an algorithm with the reference's sums, checked
  // against the reference's at its first call (Blas::set_same_sums; FRT_TRAIN_LM_SAME_SUMS_FROM, the bundle's rows by default, 0
  // off). On sm_80 the update's calls of 1024 rows: the forward 15% faster at 36k rows, the backward's products of the
  // forward too, the same bits
  {
    const char* rows = std::getenv("FRT_TRAIN_LM_SAME_SUMS_FROM");
    const int64_t from = rows != nullptr ? std::max<int64_t>(0, std::atoll(rows)) : bundle::kSameSumsFrom;
    for (auto& owned : rollout_.parts_) owned->blas->set_same_sums(from);
  }
  if (const char* rows = std::getenv("FRT_TRAIN_LM_WIDE_CHUNK")) wide_chunk = std::max<int64_t>(chunk_, std::atoll(rows));  // (the MLP's and the head's rows a call, the wide gradients' groups)
  if (const char* how = std::getenv("FRT_TRAIN_LM_ATTENTION_FUSED")) fused_attention_ = std::string(how) != "0";
  if (const char* rows = std::getenv("FRT_TRAIN_LM_FORWARD_ROWS")) forward_rows_ = std::max<int64_t>(-1, std::atoll(rows));  // -1: by where the boundaries go
  if (const char* how = std::getenv("FRT_TRAIN_LM_FORWARD_MEASURE")) forward_measure_ = std::string(how) != "0";
  if (const char* how = std::getenv("FRT_TRAIN_LM_SPAN_ATTENTION_MIX")) keep_mix_ = std::string(how) != "0";
  if (const char* how = std::getenv("FRT_TRAIN_LM_SPAN_FROM_MIX")) from_mix_ = std::string(how) != "0";
  if (const char* how = std::getenv("FRT_TRAIN_LM_DELTA_EVERY")) history_every_ = std::max(1, std::atoi(how));
  if (const char* how = std::getenv("FRT_TRAIN_LM_DELTA_AHEAD")) rule_ahead_ = std::string(how) == "1";
  if (const char* how = std::getenv("FRT_TRAIN_LM_DELTA_STAGED")) delta_staged_ = std::string(how) != "0";
  if (const char* how = std::getenv("FRT_TRAIN_LM_CONV_WINDOW")) conv_window_ = std::string(how) != "0";
  if (const char* bytes = std::getenv("FRT_TRAIN_LM_ATTENTION_BYTES")) attention_bytes_ = std::atoll(bytes);
  if (const char* form = std::getenv("FRT_TRAIN_LM_DELTA_BACKWARD")) {
    if (std::string(form) != "plain" && std::string(form) != "columns") throw std::runtime_error("FRT_TRAIN_LM_DELTA_BACKWARD: plain or columns");
    plain_delta_ = std::string(form) == "plain";
  }
  const size_t shares = rollout_.parts_.size();
  grads_.resize(shares);
  pool_.resize(shares);
  later_.resize(shares);
  copied_events_.resize(shares);
  handover_streams_.assign(shares, nullptr);
  handover_ready_.assign(shares, nullptr);
  sum_slots_.resize(shares);
  sum_ranges_.resize(shares);
  sums_.resize(shares);
  sum_tasks_.assign(shares, 0);
  for (auto& owned : rollout_.parts_) {
    DeviceScope scope(owned->device);
    arenas_.push_back(std::make_unique<Arena>(size_t{64} << 20));
    blas_.push_back(std::make_unique<Blas>());  // the backward's products: the heuristic's choice for each shape
  }
}

void Update::set_stride(int64_t stride) {
  if (stride < 0) throw std::runtime_error("update: a negative stride");
  stride_ = stride;
  span_first_ = span_last_ = -1;
}

void Update::set_boundary_dir(const std::string& dir) {
  flush_writes();
  if (prefetch_.joinable()) prefetch_.join();
  prefetch_error_ = nullptr;
  prefetched_ = -1;
  prefetched_mix_[0] = prefetched_mix_[1] = -1;
  if (boundary_fd_ >= 0) ::close(std::exchange(boundary_fd_, -1));
  boundary_dir_ = dir;
  if (dir.empty()) return;
  std::filesystem::create_directories(dir);
  const std::string path = dir + "/update_boundaries.f32";
  boundary_fd_ = ::open(path.c_str(), O_RDWR | O_CREAT | O_TRUNC | O_DIRECT, 0644);
  boundary_direct_ = boundary_fd_ >= 0;
  if (boundary_fd_ < 0 && errno == EINVAL) boundary_fd_ = ::open(path.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0644);
  if (boundary_fd_ < 0) throw std::runtime_error("update: cannot open " + path + ": " + std::strerror(errno));
}

namespace {
constexpr int64_t kAlign = 4096;
int64_t aligned(int64_t bytes) { return (bytes + kAlign - 1) / kAlign * kAlign; }
void transfer(bool writing, int fd, void* buffer, int64_t bytes, int64_t offset) {
  char* at = static_cast<char*>(buffer);
  while (bytes > 0) {
    const ssize_t done = writing ? ::pwrite(fd, at, static_cast<size_t>(bytes), offset) : ::pread(fd, at, static_cast<size_t>(bytes), offset);
    if (done < 0) {
      if (errno == EINTR) continue;
      throw std::runtime_error(std::string("update: ") + (writing ? "writing" : "reading") + " the kept boundaries: " + std::strerror(errno));
    }
    if (done == 0) throw std::runtime_error("update: reading the kept boundaries: the file ends early");
    at += done;
    bytes -= done;
    offset += done;
  }
}
constexpr int64_t kBoundaryStage = int64_t{64} << 20;  // bytes of a boundary between the device and the file at a time
constexpr int64_t kKeptRowsBytes = int64_t{2} << 30;    // a share's bytes of a Gated DeltaNet half's rows kept for its backward
constexpr int64_t kTakeBytes = int64_t{12} << 30;       // a share's bytes of the Gated DeltaNet layers' states and rows taken from a span
constexpr int64_t kTakeMargin = int64_t{2} << 30;       // the device memory left free after them
// where a Gated DeltaNet call's rows go in an array of `rows` rows: [rows][pitch] stacked, then [rows][C] mixed, then
// [rows][vd] core, each part's start aligned to 128 elements (the products' operands stay aligned whatever the rows);
// which 3: the array's elements
int64_t gdn_region(int64_t C, int64_t vd, int64_t value_heads, int which, int64_t rows) {
  const int64_t pitch = C + vd + 2 * value_heads;
  auto up = [](int64_t n) { return (n + 127) / 128 * 128; };
  const int64_t mixed_at = up(rows * pitch), core_at = mixed_at + up(rows * C);
  return which == 0 ? int64_t{0} : which == 1 ? mixed_at : which == 2 ? core_at : core_at + up(rows * vd);
}
constexpr int64_t kAttentionBytes = int64_t{3} << 30;   // a share's bytes of an attention call's probabilities in the backward
constexpr int64_t kFusedQueryRows = 16384;              // the fused attention backward's rows of d_q at a time
}  // namespace

constexpr size_t kWriteStages = 16;  // the forward's writes in flight
constexpr int64_t kWriteStage = int64_t{8} << 20;

void Update::MemoryFile::reset(size_t n) {
  if (data != nullptr) ::munmap(data, bytes);
  data = nullptr;
  bytes = 0;
  if (n == 0) return;
  void* p = ::mmap(nullptr, n, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
  if (p == MAP_FAILED) throw std::runtime_error(std::string("update: host memory for the kept boundaries: ") + std::strerror(errno));
  ::madvise(p, n, MADV_HUGEPAGE);  // (a hint: 2 MiB pages fault in 512 times fewer)
  data = static_cast<char*>(p);
  bytes = n;
}

void Update::io(bool writing, void* buffer, int64_t bytes, int64_t offset) {
  if (boundary_fd_ >= 0) return transfer(writing, boundary_fd_, buffer, bytes, offset);
  if (writing) {
    std::memcpy(memory_file_.get() + offset, buffer, static_cast<size_t>(bytes));
  } else {
    std::memcpy(buffer, memory_file_.get() + offset, static_cast<size_t>(bytes));
  }
}

// a chunk's rows of a kept boundary into its place in the file, through a stage of the ring (the rows' offset is a
// multiple of the chunk's bytes; the tail of a write past the rows lands in the boundary's padding)
void Update::boundary_write(int64_t boundary, int64_t first_row, const void* device, int64_t rows) {
  file_write(boundary_at_[static_cast<size_t>(boundary)], first_row, device, rows, rollout_.config().hidden * 4);
}

void Update::file_write(int64_t offset, int64_t first_row, const void* device, int64_t rows, int64_t row_bytes) {
  // a piece's rows: a multiple of the rows that make 4 KiB (direct I/O), as many as a stage holds
  const int64_t unit = kAlign / std::gcd(row_bytes, kAlign), per_stage = std::max<int64_t>(unit, kWriteStage / row_bytes / unit * unit);
  if ((first_row * row_bytes) % kAlign != 0) throw std::runtime_error("update: a write of the kept rows off the file's 4 KiB pages");
  if (write_stages_.empty()) {
    write_stages_.resize(kWriteStages);
    for (WriteStage& st : write_stages_) {
      st.buffer = PinnedBuffer(static_cast<size_t>(kWriteStage + kAlign));
      st.event = event_create();  // on the lead device, the one the forward's boundaries are on
    }
  }
  {
    const char* how = std::getenv("FRT_TRAIN_LM_WRITERS");
    const int want = how != nullptr ? std::max(1, std::min(static_cast<int>(kWriteStages), std::atoi(how)))
                                    : (boundary_fd_ >= 0 ? bundle::kBoundaryWriters : bundle::kMemoryWriters);  // (copies: more threads)
    for (int i = static_cast<int>(writers_.size()); i < want; ++i)
      writers_.emplace_back([this] {
        for (;;) {
          Write w{};
          {
            std::unique_lock<std::mutex> lock(write_mu_);
            write_cv_.wait(lock, [&] { return writer_stop_ || !writes_.empty(); });
            if (writes_.empty()) return;
            w = writes_.front();
            writes_.pop_front();
          }
          const auto t0 = std::chrono::steady_clock::now();
          try {
            event_synchronize(write_stages_[w.stage].event);
            io(true, write_stages_[w.stage].buffer.data(), aligned(w.bytes), w.offset);
          } catch (...) {
            std::lock_guard<std::mutex> lock(write_mu_);
            if (!writer_error_) writer_error_ = std::current_exception();
          }
          {
            std::lock_guard<std::mutex> lock(write_mu_);
            write_stages_[w.stage].busy = false;
            --writes_pending_;
            write_busy_ += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            written_bytes_ += w.bytes;
          }
          write_cv_.notify_all();
        }
      });
  }
  const char* src = static_cast<const char*>(device);
  for (int64_t done = 0; done < rows;) {
    const int64_t n = std::min(rows - done, per_stage);
    size_t k;
    {
      std::unique_lock<std::mutex> lock(write_mu_);
      if (write_stages_[next_write_].busy) {
        const auto t0 = std::chrono::steady_clock::now();
        write_cv_.wait(lock, [&] { return writer_error_ != nullptr || !write_stages_[next_write_].busy; });
        write_waited_ += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      }
      if (writer_error_) std::rethrow_exception(writer_error_);
      k = next_write_;
      next_write_ = (next_write_ + 1) % write_stages_.size();
      write_stages_[k].busy = true;
      ++writes_pending_;
    }
    WriteStage& st = write_stages_[k];
    if (write_side_) {  // a copy on the device behind the rows' work, then to the host on the side stream
      if (write_stream_ == nullptr) write_stream_ = stream_create_nonblocking();
      if (st.device.data() == nullptr) {
        st.device = DeviceBuffer(static_cast<size_t>(kWriteStage + kAlign));
        st.ready = event_create();
      }
      copy_device_to_device(st.device.data(), src + done * row_bytes, static_cast<size_t>(n * row_bytes));
      event_record(st.ready);
      void* compute = compute_stream();
      set_compute_stream(write_stream_);
      stream_wait_event(st.ready);
      copy_device_to_host_async(st.buffer.data(), st.device.data(), static_cast<size_t>(n * row_bytes));
      event_record(st.event);
      set_compute_stream(compute);
    } else {
      copy_device_to_host_async(st.buffer.data(), src + done * row_bytes, static_cast<size_t>(n * row_bytes));  // behind the rows' work
      event_record(st.event);
    }
    {
      std::lock_guard<std::mutex> lock(write_mu_);
      writes_.push_back(Write{k, offset + (first_row + done) * row_bytes, n * row_bytes});
    }
    write_cv_.notify_all();
    done += n;
  }
}

void Update::flush_writes() {
  std::unique_lock<std::mutex> lock(write_mu_);
  write_cv_.wait(lock, [&] { return writes_pending_ == 0 || writer_error_ != nullptr; });
  if (writer_error_) std::rethrow_exception(writer_error_);
}

void Update::boundary_read(int64_t boundary, void* device) {
  flush_writes();
  const int64_t H = rollout_.config().hidden, row_bytes = H * 4, total = rows_ * row_bytes;
  for (int64_t done = 0; done < total;) {
    const int64_t n = std::min(total - done, kBoundaryStage / row_bytes * row_bytes);
    io(false, boundary_stage_.data(), aligned(n), boundary_at_[static_cast<size_t>(boundary)] + done);
    copy_host_to_device(static_cast<char*>(device) + done, boundary_stage_.data(), static_cast<size_t>(n));
    done += n;
  }
}

Update::~Update() {
  if (prefetch_.joinable()) prefetch_.join();
  if (!writers_.empty()) {
    {
      std::lock_guard<std::mutex> lock(write_mu_);
      writer_stop_ = true;
    }
    write_cv_.notify_all();
    for (std::thread& w : writers_) w.join();
  }
  {
    DeviceScope scope(rollout_.lead_part().device);
    if (write_stream_ != nullptr) synchronize_device(rollout_.lead_part().device);
    for (WriteStage& st : write_stages_) {
      if (st.event != nullptr) event_destroy(st.event);
      if (st.ready != nullptr) event_destroy(st.ready);
      st.device.reset();
    }
    if (write_stream_ != nullptr) stream_destroy(write_stream_);
    if (input_stream_ != nullptr) {
      synchronize_device(rollout_.lead_part().device);
      for (void* e : input_events_) event_destroy(e);
      for (void* e : call_events_) event_destroy(e);
      stream_destroy(input_stream_);
    }
  }
  if (boundary_fd_ >= 0) ::close(boundary_fd_);
  {
    DeviceScope scope(rollout_.lead_part().device);
    tape_.clear();
    tape_spare_.clear();
    host_tape_.clear();
    adjoint_.reset();
    spare_.reset();
  }
  for (auto& owned : rollout_.parts_) {
    DeviceScope scope(owned->device);
    if (static_cast<size_t>(owned->index) < lanes_.size()) {
      Lanes& l = lanes_[static_cast<size_t>(owned->index)];
      if (l.side != nullptr) synchronize_device(owned->device);
      for (void* e : {l.ready, l.copied, l.finished, l.summed, l.scattered, l.side_in[0], l.side_in[1], l.side_out[0], l.side_out[1]})
        if (e != nullptr) event_destroy(e);
      stream_destroy(l.side);
      l = Lanes{};
    }
    const size_t p = static_cast<size_t>(owned->index);
    if (handover_streams_[p] != nullptr) synchronize_device(owned->device);  // the copies on their way
    for (auto& [bytes, pooled] : pool_[p])
      if (pooled.copied != nullptr) event_destroy(pooled.copied);
    for (Pooled& pooled : later_[p])
      if (pooled.copied != nullptr) event_destroy(pooled.copied);
    for (void* e : copied_events_[p]) event_destroy(e);
    if (handover_ready_[p] != nullptr) event_destroy(handover_ready_[p]);
    stream_destroy(handover_streams_[p]);
    grads_[p].clear();
    pool_[p].clear();
    later_[p].clear();
    sums_[p].reset();
    sum_ranges_[p].reset();
    arenas_[static_cast<size_t>(owned->index)].reset();
    blas_[static_cast<size_t>(owned->index)].reset();
  }
}

void Update::zero() {
  for (auto& owned : rollout_.parts_) {
    DeviceScope scope(owned->device);
    for (auto& [name, buffer] : grads_[static_cast<size_t>(owned->index)]) zero_device(buffer.data(), buffer.nbytes());
  }
}

float* Update::grad_buffer(Part& part, const std::string& name) {
  auto& grads = grads_[static_cast<size_t>(part.index)];
  auto it = grads.find(name);
  if (it == grads.end()) {
    const Param& p = part.param(name);
    it = grads.emplace(name, take_buffer(part, static_cast<size_t>(numel(p.shape)) * 4)).first;
  }
  return static_cast<float*>(it->second.data());
}

DeviceBuffer Update::take_buffer(Part& part, size_t nbytes) {
  auto& pool = pool_[static_cast<size_t>(part.index)];
  DeviceBuffer b;
  const auto found = pool.lower_bound(nbytes);  // (of the size, the one settled first)
  if (found != pool.end() && found->first == nbytes) {
    b = std::move(found->second.buffer);
    if (void* copied = found->second.copied) {  // its handover's copies are queued before what writes it now
      if (report_ && cudaEventQuery(static_cast<cudaEvent_t>(copied)) == cudaErrorNotReady) ++handover_waits_;
      stream_wait_event(copied);
      copied_events_[static_cast<size_t>(part.index)].push_back(copied);
    }
    pool.erase(found);
  } else {
    b = DeviceBuffer(nbytes);
  }
  check_cuda(cudaMemsetAsync(b.data(), 0, nbytes, static_cast<cudaStream_t>(compute_stream())), "cudaMemsetAsync");
  return b;
}

const float* Update::grad(int64_t share, const std::string& name) const {
  const auto& grads = grads_.at(static_cast<size_t>(share));
  const auto it = grads.find(name);
  return it == grads.end() ? nullptr : static_cast<const float*>(it->second.data());
}

std::vector<float> Update::grad_host(int64_t share, const std::string& name) const {
  const auto& grads = grads_.at(static_cast<size_t>(share));
  const auto it = grads.find(name);
  if (it == grads.end()) return {};
  DeviceScope scope(rollout_.parts_[static_cast<size_t>(share)]->device);
  cuda_synchronize();
  std::vector<float> host(it->second.nbytes() / 4);
  copy_device_to_host(host.data(), it->second.data(), it->second.nbytes());
  return host;
}

float* Update::floats(Part& part, int64_t n) { return static_cast<float*>(arena(part).alloc(static_cast<size_t>(n) * 4)); }
uint16_t* Update::halves(Part& part, int64_t n) { return static_cast<uint16_t*>(arena(part).alloc(static_cast<size_t>(n) * 2)); }

void Update::reserve(Part& part, int64_t bytes) {
  Arena& a = arena(part);
  if (static_cast<int64_t>(a.capacity()) >= bytes) return;
  if (a.used() != 0) throw std::runtime_error("update: an arena asked to grow while in use");
  DeviceScope scope(part.device);
  cuda_synchronize();
  a.resize(static_cast<size_t>(bytes));
}

void Update::carry(Part& from, const void* src, Part& to, void* dst, size_t nbytes) {
  if (from.device == to.device) {
    DeviceScope scope(to.device);
    copy_device_to_device(dst, src, nbytes);
    return;
  }
  {
    DeviceScope scope(from.device);
    cuda_synchronize();
  }
  DeviceScope scope(to.device);
  copy_peer_async(dst, to.device, src, from.device, nbytes);
  cuda_synchronize();
}

std::vector<float> Update::adjoint() const {
  DeviceScope scope(rollout_.lead_part().device);
  cuda_synchronize();
  std::vector<float> host(adjoint_.nbytes() / 4);
  copy_device_to_host(host.data(), adjoint_.data(), adjoint_.nbytes());
  return host;
}

void Update::adjoint_rows(const int64_t* rows, int64_t n, float* out) const {
  const int64_t H = rollout_.config().hidden;
  DeviceScope scope(rollout_.lead_part().device);
  cuda_synchronize();
  for (int64_t i = 0; i < n;) {  // a run of consecutive rows a copy
    int64_t j = i + 1;
    while (j < n && rows[j] == rows[j - 1] + 1) ++j;
    if (rows[i] < 0 || rows[j - 1] >= rows_ || (i > 0 && rows[i] <= rows[i - 1])) throw std::runtime_error("update: adjoint_rows takes ascending rows of the trajectory");
    copy_device_to_host(out + i * H, static_cast<const float*>(adjoint_.data()) + rows[i] * H, static_cast<size_t>((j - i) * H) * 4);
    i = j;
  }
}

void Update::set_adjoint(const std::vector<float>& host) {
  if (host.size() * 4 != adjoint_.nbytes()) throw std::runtime_error("update: an adjoint of another size than the trajectory's");
  DeviceScope scope(rollout_.lead_part().device);
  copy_host_to_device(adjoint_.data(), host.data(), adjoint_.nbytes());
}

// ---- the forward ---------------------------------------------------------------------------------------------

bool Update::mix_kept(int64_t layer) const {
  const Config& c = rollout_.config();
  // (with the boundaries in host memory an array each the copies cost the forward more than they save; in the memory
  // file, laid out as the file's, they are kept as there)
  if (!keep_mix_ || !mixer_last_ || stride_ == 0 || (boundary_fd_ < 0 && !memory_store_) || layer + 1 >= c.layers || !c.full_attention[static_cast<size_t>(layer)])
    return false;
  return (layer + 1) % stride_ == 0;  // the last layer of its span
}

void Update::mix_add(int64_t layer, const float* x, float* mid) {
  const int64_t T = rows_, H = rollout_.config().hidden, row_bytes = H * 2;
  const int64_t unit = kAlign / std::gcd(row_bytes, kAlign), per_piece = std::max<int64_t>(unit, kBoundaryStage / row_bytes / unit * unit);
  if (mix_stage_.nbytes() < static_cast<size_t>(per_piece * row_bytes)) mix_stage_ = DeviceBuffer(static_cast<size_t>(per_piece * row_bytes));
  if (mix_at_[static_cast<size_t>(layer)] >= 0) flush_writes();
  const int slot = prefetched_mix_[0] == layer ? 0 : prefetched_mix_[1] == layer ? 1 : -1;
  for (int64_t first = 0; first < T; first += per_piece) {
    const int64_t n = std::min(per_piece, T - first);
    if (slot >= 0) {  // read with the span's input while the span before was computed
      copy_host_to_device(mix_stage_.data(), static_cast<const char*>(prefetch_mix_[slot].data()) + first * row_bytes, static_cast<size_t>(n * row_bytes));
    } else if (mix_at_[static_cast<size_t>(layer)] >= 0) {
      io(false, boundary_stage_.data(), aligned(n * row_bytes), mix_at_[static_cast<size_t>(layer)] + first * row_bytes);
      copy_host_to_device(mix_stage_.data(), boundary_stage_.data(), static_cast<size_t>(n * row_bytes));
    } else {
      copy_host_to_device(mix_stage_.data(), host_mix_[static_cast<size_t>(layer)].get() + first * H, static_cast<size_t>(n * row_bytes));
    }
    kernels::add_f32_bf16(x + first * H, static_cast<const uint16_t*>(mix_stage_.data()), mid + first * H, n * H);
  }
  if (slot >= 0) prefetched_mix_[slot] = -1;
}

bool Update::derived(int64_t boundary) const {
  if (!from_mix_ || stride_ != 1 || boundary % 2 != 0 || boundary < 2) return false;
  return mix_kept(boundary / 2 - 1);
}

bool Update::kept(int64_t boundary) const {
  const int64_t L = rollout_.config().layers;
  if (boundary == 0 || boundary == 2 * L) return true;
  if (derived(boundary)) return false;
  return boundary % 2 == 0 && (boundary / 2) % stride_ == 0;
}

float* Update::tape(int64_t boundary) const {
  void* p = tape_.at(static_cast<size_t>(boundary)).data();
  if (p == nullptr) throw std::runtime_error("update: boundary " + std::to_string(boundary) + " of the stream is not on the device (span() first)");
  return static_cast<float*>(p);
}

void Update::hold(int64_t boundary) {
  DeviceBuffer& b = tape_[static_cast<size_t>(boundary)];
  if (b.data() != nullptr) return;
  const size_t bytes = static_cast<size_t>(rows_ * rollout_.config().hidden) * 4;
  if (!tape_spare_.empty() && tape_spare_.back().nbytes() == bytes) {
    b = std::move(tape_spare_.back());
    tape_spare_.pop_back();
  } else {
    b = DeviceBuffer(bytes);
  }
}

void Update::forward(const SessionRows& rows, const std::vector<int64_t>& targets, std::vector<float>* log_probs, const std::vector<int64_t>* at_ids,
                     int64_t per_row, std::vector<float>* at_log_probs) {
  const Config& c = rollout_.config();
  const auto forward_began = std::chrono::steady_clock::now();
  double waited_before = 0.0, busy_before = 0.0;
  int64_t written_before = 0;
  {
    std::lock_guard<std::mutex> lock(write_mu_);
    waited_before = write_waited_;
    busy_before = write_busy_;
    written_before = written_bytes_;
  }
  const int64_t T = rows.count, H = c.hidden, L = c.layers;
  if (T <= 0 || static_cast<int64_t>(targets.size()) != T) throw std::runtime_error("update: one target per row of the trajectory");
  if (at_ids != nullptr && (per_row <= 0 || static_cast<int64_t>(at_ids->size()) != T * per_row)) throw std::runtime_error("update: per_row tokens for every row");
  Part& lead = rollout_.lead_part();
  rows_ = T;
  session_ = rows.session;
  input_ids_.assign(rows.ids, rows.ids + T);
  input_pos_.assign(rows.pos, rows.pos + 3 * T);
  ids_.assign(rows.ids, rows.ids + T);
  pos_.resize(static_cast<size_t>(T));
  for (int64_t r = 0; r < T; ++r) {
    pos_[static_cast<size_t>(r)] = {rows.pos[r], rows.pos[T + r], rows.pos[2 * T + r]};
    if (rows.embed_at != nullptr && rows.embed_at[r] >= 0) ids_[static_cast<size_t>(r)] = -1;
  }
  const size_t boundary_bytes = static_cast<size_t>(T * H) * 4;
  if (adjoint_.nbytes() != boundary_bytes) release_rows();
  {
    DeviceScope scope(lead.device);
    tape_.clear();
    tape_spare_.clear();
    tape_.resize(static_cast<size_t>(2 * L + 1));
    host_tape_.clear();
    host_tape_.resize(static_cast<size_t>(2 * L + 1));
    span_first_ = span_last_ = -1;
    boundary_at_.assign(static_cast<size_t>(2 * L + 1), -1);
    mix_at_.assign(static_cast<size_t>(L), -1);
    host_mix_.clear();
    host_mix_.resize(static_cast<size_t>(L));
    flush_writes();  // the last trajectory's, before its file changes size or its memory goes
    if (prefetch_.joinable()) prefetch_.join();
    memory_file_.reset();
    if (stride_ == 0) {
      for (int64_t b = 0; b < 2 * L + 1; ++b) hold(b);
    } else if (boundary_fd_ >= 0 || memory_store_) {  // a place in the file for every kept boundary, each padded to 4 KiB
      if (prefetch_.joinable()) prefetch_.join();
      prefetch_error_ = nullptr;
      prefetched_ = held_in_ = -1;
      prefetched_mix_[0] = prefetched_mix_[1] = -1;
      int64_t at = 0;
      for (int64_t b = 0; b < 2 * L + 1; ++b)
        if (kept(b)) {
          boundary_at_[static_cast<size_t>(b)] = at;
          at += aligned(T * H * 4) + kAlign;  // the room a write of a chunk's rows may take past the rows
        }
      for (int64_t i = 0; i < L; ++i)
        if (mix_kept(i)) {
          mix_at_[static_cast<size_t>(i)] = at;
          at += aligned(T * H * 2) + kAlign;
        }
      if (boundary_fd_ < 0) {
        memory_file_.reset(static_cast<size_t>(at));
      } else if (::ftruncate(boundary_fd_, at) != 0) {
        throw std::runtime_error(std::string("update: cannot size the boundaries' file: ") + std::strerror(errno));
      }
      if (boundary_stage_.data() == nullptr) boundary_stage_ = PinnedBuffer(static_cast<size_t>(kBoundaryStage + kAlign));
    } else {
      for (int64_t b = 0; b < 2 * L + 1; ++b)
        if (kept(b)) host_tape_[static_cast<size_t>(b)].reset(new float[static_cast<size_t>(T * H)]);
      for (int64_t i = 0; i < L; ++i)
        if (mix_kept(i)) host_mix_[static_cast<size_t>(i)].reset(new uint16_t[static_cast<size_t>(T * H)]);
    }
    adjoint_ = DeviceBuffer(boundary_bytes);
    spare_ = DeviceBuffer(boundary_bytes);
    zero_device(adjoint_.data(), adjoint_.nbytes());
  }
  lanes(T);
  if (log_probs != nullptr) log_probs->assign(static_cast<size_t>(T), 0.0f);
  if (at_log_probs != nullptr) at_log_probs->assign(static_cast<size_t>(T * std::max<int64_t>(per_row, 0)), 0.0f);

  int64_t first = 0, count = 0;  // the chunk the tap is called for
  // a boundary's rows of the chunk, as the forward gives them: on the device (stride 0) or into the kept host copy
  auto store = [&](int64_t boundary, const void* data) {
    const size_t at = static_cast<size_t>(first * H), bytes = static_cast<size_t>(count * H) * 4;
    if (stride_ == 0) {
      copy_device_to_device(tape(boundary) + at, data, bytes);
    } else if (kept(boundary) && filed()) {
      boundary_write(boundary, first, data, count);
    } else if (kept(boundary)) {
      copy_device_to_host(host_tape_[static_cast<size_t>(boundary)].get() + at, data, bytes);
    }
  };
  rollout_.tap = [&](const std::string& name, const void* data, DType dtype, int64_t tap_rows, int64_t dim) {
    if (name == "final" || name == "logits") return;
    if (tap_rows != count || dim != H) throw std::runtime_error("update: a boundary of another shape than the chunk's");
    DeviceScope scope(lead.device);
    if (name == "embed") {
      if (dtype != DType::F32) throw std::runtime_error("update: the stream is not fp32");
      store(0, data);
    } else if (name.rfind("mix_", 0) == 0) {  // the stream between the layer's halves: its input + the mixer's output
      const int64_t i = std::stoll(name.substr(4));
      if (stride_ != 0) {  // with a stride, a span computes it again, or the span's last attention layer reads it kept
        if (!mix_kept(i)) return;
        if (dtype != DType::BF16) throw std::runtime_error("update: a mixer output that is not bf16");
        if (mix_at_[static_cast<size_t>(i)] >= 0) {
          file_write(mix_at_[static_cast<size_t>(i)], first, data, count, H * 2);
        } else {
          copy_device_to_host(host_mix_[static_cast<size_t>(i)].get() + first * H, data, static_cast<size_t>(count * H) * 2);
        }
        return;
      }
      const size_t at = static_cast<size_t>(first * H);
      kernels::add_f32_bf16(layer_input(i) + at, static_cast<const uint16_t*>(data), tape(1 + 2 * i) + at, count * H);
    } else if (name.rfind("layer_", 0) == 0) {
      store(2 + 2 * std::stoll(name.substr(6)), data);
    }
  };
  // FRT_TRAIN_LM_FORWARD_INJECT=<dir> (a diagnosis): the stream after layer l (boundary 2 l + 2) replaced on every
  // share by <dir>/stream_<boundary>.f32's rows where there is one (a reference's forward, fp32 [rows, hidden])
  if (const char* inject_dir = std::getenv("FRT_TRAIN_LM_FORWARD_INJECT"); inject_dir != nullptr) {
    rollout_.stream_inject = [&, inject_dir](int64_t share, int64_t layer, float* stream, int64_t r) {
      const std::string path = std::string(inject_dir) + "/stream_" + std::to_string(2 * layer + 2) + ".f32";
      FILE* f = std::fopen(path.c_str(), "rb");
      if (f == nullptr) return;
      std::vector<float> host(static_cast<size_t>(r * H));
      const bool read = std::fseek(f, static_cast<long>(first * H * 4), SEEK_SET) == 0 && std::fread(host.data(), 4, host.size(), f) == host.size();
      std::fclose(f);
      if (!read) throw std::runtime_error("update: " + path + " is not the trajectory's stream");
      DeviceScope scope(rollout_.parts_[static_cast<size_t>(share)]->device);
      cuda_synchronize();
      copy_host_to_device(stream, host.data(), host.size() * 4);
      cuda_synchronize();
    };
  }
  struct Untap {
    Rollout& r;
    ~Untap() {
      r.tap = nullptr;
      r.stream_inject = nullptr;
    }
  } untap{rollout_};

  rollout_.reset(rows.session);
  // FRT_TRAIN_LM_FORWARD_PHASES=1 (a diagnosis): the rollout's phases timed through the forward, printed at its end
  // (every phase synchronized: the shares are the reading, not the total)
  const bool phases = std::getenv("FRT_TRAIN_LM_FORWARD_PHASES") != nullptr;
  if (phases) {
    rollout_.time_phases = true;
    rollout_.profile_seconds.clear();
  }
  const size_t given_bytes = static_cast<size_t>(H) * 4;
  // the forward's calls: a row's bits do not depend on its call's rows (the scores against the rollout's records, the
  // gradients against the chunk's calls: the same bits), larger calls take more device memory (the head's rows): 1024
  // rows, but with the kept boundaries in a file (a long trajectory's) only where every share's device has room for
  // their arena and kForwardRoom more, else the chunk (FRT_TRAIN_LM_FORWARD_ROWS: so many; 0: the chunk). The arena
  // there: the first call a chunk, its arena's high-water mark a row and an eighth more for the calls after it (every
  // array of a call is the call's rows wide, the draft head's in an arena of its own; the bound call_bytes takes from
  // the widest arrays is the vocabulary's twelve times over)
  const int64_t wide_rows = forward_rows_ > 0 ? forward_rows_ : forward_rows_ == 0 ? chunk_ : std::max<int64_t>(chunk_, 1024);
  auto room_for = [&](int64_t r) {
    for (auto& part : rollout_.parts_) {
      DeviceScope scope(part->device);
      const size_t need = rollout_.call_bytes(*part, r), have = part->arena->capacity();
      if (cuda_free_bytes() < (need > have ? need - have : 0) + kForwardRoom) return false;
    }
    return true;
  };
  const bool by_room = forward_rows_ < 0 && boundary_fd_ >= 0 && wide_rows > chunk_;
  const bool measure = by_room && forward_measure_ && T > chunk_;
  struct Unmeasure {
    Rollout& r;
    ~Unmeasure() {
      for (auto& part : r.parts_) part->row_bytes = 0;
    }
  } unmeasure{rollout_};
  int64_t call_rows = wide_rows;
  if (measure) {
    call_rows = chunk_;
    for (auto& part : rollout_.parts_) {  // (nothing queued: the calls before were synchronized)
      DeviceScope scope(part->device);
      cuda_synchronize();
      part->arena->release(0);
      part->arena->reset_peak();
    }
  } else if (by_room && !room_for(wide_rows)) {
    call_rows = chunk_;
  }
  forward_call_rows_ = call_rows;
  forward_row_bytes_ = 0;
  for (first = 0; first < T; first += count) {
    count = std::min(call_rows, T - first);
    std::vector<int64_t> pos(static_cast<size_t>(3 * count));
    for (int axis = 0; axis < 3; ++axis) std::copy_n(rows.pos + axis * T + first, count, pos.begin() + axis * count);
    SessionRows piece{rows.session, count, rows.ids + first, pos.data()};
    std::vector<int32_t> at;
    if (rows.embed_at != nullptr) {
      int32_t low = INT32_MAX;
      for (int64_t r = 0; r < count; ++r)
        if (rows.embed_at[first + r] >= 0) low = std::min(low, rows.embed_at[first + r]);
      if (low != INT32_MAX) {
        at.resize(static_cast<size_t>(count));
        for (int64_t r = 0; r < count; ++r) at[static_cast<size_t>(r)] = rows.embed_at[first + r] >= 0 ? rows.embed_at[first + r] - low : -1;
        piece.embeds = static_cast<const char*>(rows.embeds) + static_cast<size_t>(low) * given_bytes;
        piece.embed_at = at.data();
      }
    }
    rollout_.append({piece});
    if (log_probs != nullptr) {
      const std::vector<float> lp = rollout_.log_probs(std::vector<int64_t>(targets.begin() + first, targets.begin() + first + count));
      std::copy(lp.begin(), lp.end(), log_probs->begin() + first);
    }
    if (at_ids != nullptr && at_log_probs != nullptr) {
      const std::vector<float> lp = rollout_.log_probs_at(std::vector<int64_t>(at_ids->begin() + first * per_row, at_ids->begin() + (first + count) * per_row), per_row);
      std::copy(lp.begin(), lp.end(), at_log_probs->begin() + first * per_row);
    }
    if (measure && first == 0) {
      for (auto& part : rollout_.parts_) {
        const size_t peak = part->arena->peak();
        part->row_bytes = (peak + peak / 8) / static_cast<size_t>(count) + 1;
      }
      forward_row_bytes_ = rollout_.parts_[0]->row_bytes;
      if (room_for(wide_rows)) call_rows = wide_rows;
      forward_call_rows_ = call_rows;
    }
  }
  // the calls' arenas as small as they began: grown for the forward's calls, they grow again to the span's (a
  // chunk's), so the forward's larger calls leave the backward the device memory they took
  for (auto& part : rollout_.parts_) {
    DeviceScope scope(part->device);
    cuda_synchronize();
    part->arena->release(0);
    part->arena->resize(1 << 20);
  }
  DeviceScope scope(lead.device);
  cuda_synchronize();
  if (std::getenv("FRT_TRAIN_LM_UPDATE_REPORT") != nullptr && filed() && stride_ != 0) {  // its writes to the file (or memory) so far
    std::lock_guard<std::mutex> lock(write_mu_);
    std::fprintf(stderr, "update forward: %lld rows, %.2f s; the kept rows to the %s: %.1f GB written by %zu writers busy %.2f s, at most %.1f GB still queued; the forward waited %.2f s for a stage\n",
                 static_cast<long long>(T), std::chrono::duration<double>(std::chrono::steady_clock::now() - forward_began).count(),
                 boundary_fd_ >= 0 ? "file" : "host memory", static_cast<double>(written_bytes_ - written_before) / 1e9, writers_.size(), write_busy_ - busy_before,
                 static_cast<double>(writes_pending_) * static_cast<double>(kWriteStage) / 1e9, write_waited_ - waited_before);
  }
  // FRT_TRAIN_LM_DUMP_STREAM=<dir> (a diagnosis; stride 0): the forward's residual stream at every boundary (a layer's
  // input, its middle; the final norm's input), fp32 [rows, hidden] in <dir>/stream_<boundary>.f32 (the adjoint
  // dump's numbering)
  if (const char* stream_dir = std::getenv("FRT_TRAIN_LM_DUMP_STREAM"); stream_dir != nullptr && stride_ == 0) {
    std::vector<float> host(static_cast<size_t>(T * H));
    for (int64_t b = 0; b <= 2 * L; ++b) {
      copy_device_to_host(host.data(), tape(b), host.size() * 4);
      const std::string path = std::string(stream_dir) + "/stream_" + std::to_string(b) + ".f32";
      FILE* f = std::fopen(path.c_str(), "wb");
      if (f == nullptr || std::fwrite(host.data(), 4, host.size(), f) != host.size()) throw std::runtime_error("update: writing " + path);
      std::fclose(f);
    }
  }
  if (phases) {
    rollout_.time_phases = false;
    std::fprintf(stderr, "update forward: %lld rows, the rollout's phases:", static_cast<long long>(T));
    for (const auto& [name, sec] : rollout_.profile_seconds) std::fprintf(stderr, " [%s] %.2f", name.c_str(), sec);
    std::fprintf(stderr, "\n");
  }
}

// The boundaries of the layers first .. last - 1 on the device: with a stride, computed again from the kept input of
// the span's first layer by the rollout's span of those layers over the trajectory's rows, chunk by chunk, into a
// session reset for it.
void Update::span(int64_t first, int64_t last) {
  const Config& c = rollout_.config();
  const int64_t T = rows_, H = c.hidden, L = c.layers;
  if (first < 0 || last <= first || last > L) throw std::runtime_error("update: a span of no layers or past the model's");
  if (stride_ == 0 || (span_first_ == first && span_last_ == last)) return;
  if (first % stride_ != 0) throw std::runtime_error("update: a span that does not start at a kept boundary");
  Part& lead = rollout_.lead_part();
  DeviceScope scope(lead.device);
  cuda_synchronize();
  using Clock = std::chrono::steady_clock;
  const auto t_start = Clock::now();
  for (DeviceBuffer& b : tape_)  // (the devices are done with them: their memory for this span's)
    if (b.data() != nullptr) {
      if (b.nbytes() == static_cast<size_t>(T * H) * 4) tape_spare_.push_back(std::move(b));
      b.reset();
    }
  span_first_ = span_last_ = -1;
  // a span whose input is not kept (after an attention layer with its mixer output kept, FRT_TRAIN_LM_SPAN_FROM_MIX)
  // is computed from that layer's input and mixer output: the layer's MLP half again, then the span's layers (the
  // same kernels on the same rows: the forward's bits). Its input and that output go to the device a call's rows at a
  // time; the attention layer's span after it reads the same two.
  const bool resumed = derived(2 * first);
  const int64_t from = resumed ? first - 1 : first, in = from == 0 ? 0 : 2 * from;
  if (!resumed) hold(in);
  const auto t_held = Clock::now();
  auto t_read = t_held;
  // the layers the rollout computes again: the span's, but an attention layer that ends it with its mixer output kept
  // (its middle boundary is its input plus that output, the add the tap makes; the layer before is computed whole)
  const bool mixed = mix_kept(last - 1);
  const int64_t computed = mixed ? last - 1 : last;
  const int64_t own_mix = resumed ? from : mixed ? last - 1 : -1;  // the kept mixer output this span reads
  const size_t bytes = static_cast<size_t>(aligned(T * H * 4) + kAlign), mix_bytes = static_cast<size_t>(aligned(T * H * 2) + kAlign);
  const float* held = nullptr;  // the span's input read ahead into page-locked memory, not on the device yet
  const uint16_t* given = nullptr;  // a resumed span's kept mixer output, in page-locked memory
  if (filed()) {
    // the two kept arrays a span reads (its input; a resumed span's or a mixed span's kept mixer output), and those of
    // the span after it, which a resumed span holds for its next
    auto input_of = [&](int64_t f) {
      const int64_t s = derived(2 * f) ? f - 1 : f;
      return s == 0 ? int64_t{0} : 2 * s;
    };
    auto mix_of = [&](int64_t f) -> int64_t {
      if (derived(2 * f)) return f - 1;
      const int64_t l = std::min(L, f + stride_) - 1;
      return mix_kept(l) && mix_at_[static_cast<size_t>(l)] >= 0 ? l : -1;
    };
    const bool again = held_in_ == in;  // the span before read them (a resumed span's): its read ahead goes on
    if (!again && prefetch_.joinable()) prefetch_.join();
    if (prefetch_error_) std::rethrow_exception(std::exchange(prefetch_error_, nullptr));
    t_read = Clock::now();
    if (again) {
      held = static_cast<const float*>(prefetch_held_.data());
    } else if (prefetched_ == in) {  // read while the span before was computed: to the device below (the thread reads the other buffer)
      std::swap(prefetch_buffer_, prefetch_held_);
      held = static_cast<const float*>(prefetch_held_.data());
      held_in_ = in;
    } else if (resumed) {
      if (prefetch_held_.nbytes() < bytes) prefetch_held_ = PinnedBuffer(bytes);
      io(false, prefetch_held_.data(), aligned(T * H * 4), boundary_at_[static_cast<size_t>(in)]);
      held = static_cast<const float*>(prefetch_held_.data());
      held_in_ = in;
    } else {
      boundary_read(in, tape(in));
      held_in_ = -1;
    }
    if (resumed) {  // its kept mixer output: read ahead with the input, or now into a slot
      int slot = prefetched_mix_[0] == from ? 0 : prefetched_mix_[1] == from ? 1 : -1;
      if (slot < 0) {
        slot = prefetched_mix_[mix_turn_] == -1 ? mix_turn_ : 1 - mix_turn_;
        if (prefetch_mix_[slot].nbytes() < mix_bytes) prefetch_mix_[slot] = PinnedBuffer(mix_bytes);
        io(false, prefetch_mix_[slot].data(), aligned(T * H * 2), mix_at_[static_cast<size_t>(from)]);
        prefetched_mix_[slot] = from;
      }
      given = static_cast<const uint16_t*>(prefetch_mix_[slot].data());
    }
    if (!again) prefetched_ = -1;
    // the next span's input (the spans go from the last), read from the file while this one is computed: the one after
    // when the next reads what this one holds
    int64_t ahead = first - stride_;
    if (ahead >= 0 && input_of(ahead) == in && (mix_of(ahead) == own_mix || mix_of(ahead) < 0)) ahead -= stride_;
    if (!again && prefetch_on_ && ahead >= 0) {
      const int64_t next = input_of(ahead);
      if (prefetch_buffer_.nbytes() < bytes) prefetch_buffer_ = PinnedBuffer(bytes);
      prefetched_ = next;
      // and the kept mixer output that span reads (the spans go from the last: one that ends at this one's first, or a
      // resumed span's)
      const int64_t mix_layer = mix_of(ahead);
      int turn = -1;
      if (mix_layer >= 0) {  // the slot that does not hold this span's own
        turn = prefetched_mix_[mix_turn_] == own_mix ? 1 - mix_turn_ : mix_turn_;
        mix_turn_ = 1 - turn;
        if (prefetch_mix_[turn].nbytes() < mix_bytes) prefetch_mix_[turn] = PinnedBuffer(mix_bytes);
        prefetched_mix_[turn] = mix_layer;
        flush_writes();
      }
      prefetch_ = std::thread([this, next, T, H, mix_layer, turn] {
        try {
          io(false, prefetch_buffer_.data(), aligned(T * H * 4), boundary_at_[static_cast<size_t>(next)]);
          if (mix_layer >= 0) io(false, prefetch_mix_[turn].data(), aligned(T * H * 2), mix_at_[static_cast<size_t>(mix_layer)]);
        } catch (...) {
          prefetch_error_ = std::current_exception();
        }
      });
    }
  } else {
    copy_host_to_device(tape(in), host_tape_[static_cast<size_t>(in)].get(), static_cast<size_t>(T * H) * 4);
  }
  const auto t_next = Clock::now();
  // the input read ahead goes to the device beside the calls when there are calls (each waits for its own rows: they
  // read nothing else of it), else at once
  const bool by_calls = !resumed && held != nullptr && input_async_ && computed > first;
  if (held != nullptr && !by_calls && !resumed) copy_host_to_device(tape(in), held, static_cast<size_t>(T * H) * 4);
  const auto t_copied = Clock::now();
  if (resumed) hold(2 * first);  // the span's input, the given layer's output
  for (int64_t i = first; i < last; ++i) {
    hold(1 + 2 * i);
    if (i + 1 < last || last == L) hold(2 + 2 * i);  // the next layer's input in the span, or the model's output
  }
  const auto t_holds = Clock::now();
  tape_spare_.clear();  // what this span does not hold is not kept for later (the last span holds one more)
  int64_t row = 0, count = 0;  // the chunk the tap is called for
  rollout_.tap = [&](const std::string& name, const void* data, DType dtype, int64_t tap_rows, int64_t dim) {
    if (tap_rows != count || dim != H) throw std::runtime_error("update: a boundary of another shape than the chunk's");
    DeviceScope tap_scope(lead.device);
    const size_t at = static_cast<size_t>(row * H);
    if (name.rfind("mix_", 0) == 0) {
      const int64_t i = std::stoll(name.substr(4));
      if (i < first) return;  // the given layer's (its middle boundary is the next span's)
      kernels::add_f32_bf16(layer_input(i) + at, static_cast<const uint16_t*>(data), tape(1 + 2 * i) + at, count * H);
    } else if (name.rfind("layer_", 0) == 0) {
      const int64_t b = 2 + 2 * std::stoll(name.substr(6));
      if (tape_[static_cast<size_t>(b)].data() != nullptr) {
        if (dtype != DType::F32) throw std::runtime_error("update: the stream is not fp32");
        copy_device_to_device(tape(b) + at, data, static_cast<size_t>(count * H) * 4);
      }
    }
  };
  // the span's Gated DeltaNet layers whose states before every call and rows are taken for their backward (which then
  // has no pass over the calls of its own: the same kernels on the same rows and states, the same bits), from the
  // last (the first the backward reaches) while they fit
  const int64_t chunks = (T + chunk_ - 1) / chunk_, W = c.conv_width;
  std::vector<char> taking(static_cast<size_t>(L), 0);
  if (span_take_ && !plain_delta_) {
    auto bytes = [&](const Part& part) {
      return static_cast<int64_t>(chunks * part.value_heads * 128 * 128 * 4 + chunks * part.conv_channels() * (W - 1) * 2 +
                                  gdn_region(part.conv_channels(), part.value_dim(), part.value_heads, 3, T) * 2);
    };
    int64_t budget = kTakeBytes, used = 0;
    for (auto& owned : rollout_.parts_) {
      DeviceScope free_scope(owned->device);
      const Lanes& l = lanes_[static_cast<size_t>(owned->index)];
      int64_t spare = 0;  // the spare arrays of this trajectory's sizes are taken again
      for (const Lanes::Taken& t : l.spare) spare += static_cast<int64_t>(t.states.nbytes() + t.carried.nbytes() + t.rows.nbytes());
      budget = std::min(budget, static_cast<int64_t>(cuda_free_bytes()) + spare - kTakeMargin);
    }
    int64_t wanted = 0;
    for (int64_t i = first; i < last; ++i) wanted += c.full_attention[static_cast<size_t>(i)] ? 0 : 1;
    take_wanted_ += wanted;
    if (wanted > 0 && (take_budget_ < 0 || budget < take_budget_)) take_budget_ = budget;  // (of the spans with any to take)
    for (int64_t i = last - 1; i >= first; --i) {
      if (c.full_attention[static_cast<size_t>(i)]) continue;
      int64_t need = 0;
      for (auto& owned : rollout_.parts_) need = std::max(need, bytes(*owned));
      take_need_ = need;
      if (used + need > budget) break;
      ++take_layers_;
      used += need;
      taking[static_cast<size_t>(i)] = 1;
      for (auto& owned : rollout_.parts_) {
        Part& part = *owned;
        DeviceScope take_scope(part.device);
        Lanes& l = lanes_[static_cast<size_t>(part.index)];
        const size_t states = static_cast<size_t>(chunks * part.value_heads * 128 * 128) * 4, carried = static_cast<size_t>(chunks * part.conv_channels() * (W - 1)) * 2,
                     rows = static_cast<size_t>(gdn_region(part.conv_channels(), part.value_dim(), part.value_heads, 3, T)) * 2;
        Lanes::Taken t;
        for (size_t k = 0; k < l.spare.size(); ++k) {
          if (l.spare[k].states.nbytes() == states && l.spare[k].carried.nbytes() == carried && l.spare[k].rows.nbytes() == rows) {
            t = std::move(l.spare[k]);  // (its last readers are queued before this span's copies on the compute stream)
            l.spare.erase(l.spare.begin() + static_cast<std::ptrdiff_t>(k));
            break;
          }
        }
        if (t.rows.nbytes() == 0) {
          l.spare.clear();  // another trajectory's sizes
          t.states = DeviceBuffer(states);
          t.carried = DeviceBuffer(carried);
          t.rows = DeviceBuffer(rows);
        }
        l.taken[i] = std::move(t);
      }
    }
  }
  struct Restore {
    Rollout& r;
    ~Restore() {
      r.tap = nullptr;
      r.span_stream = nullptr;
      r.span_mixer_last = false;
      r.span_given_mix = nullptr;
      r.delta_tap_ = nullptr;
    }
  } restore{rollout_};
  if (std::find(taking.begin(), taking.end(), 1) != taking.end()) {
    rollout_.delta_tap_ = [&](Part& part, const Rollout::DeltaTap& t) {
      if (!taking[static_cast<size_t>(t.layer)]) return;
      Lanes::Taken& into = lanes_[static_cast<size_t>(part.index)].taken.at(t.layer);
      DeviceScope take_scope(part.device);
      const int64_t index = row / chunk_, S = part.value_heads * 128 * 128, Cc = part.conv_channels() * (W - 1);
      if (t.stacked == nullptr) {  // the session's state and carried inputs before the call
        copy_device_to_device(static_cast<float*>(into.states.data()) + index * S, t.states + static_cast<int64_t>(session_) * S, static_cast<size_t>(S) * 4);
        copy_device_to_device(static_cast<uint16_t*>(into.carried.data()) + index * Cc, t.carried + static_cast<int64_t>(session_) * Cc, static_cast<size_t>(Cc) * 2);
      } else {
        const int64_t C = part.conv_channels(), vd = part.value_dim(), VH = part.value_heads, pitch = C + vd + 2 * VH;
        uint16_t* base = static_cast<uint16_t*>(into.rows.data());
        copy_device_to_device(base + row * pitch, t.stacked, static_cast<size_t>(count * pitch) * 2);
        copy_device_to_device(base + gdn_region(C, vd, VH, 1, T) + row * C, t.mixed, static_cast<size_t>(count * C) * 2);
        copy_device_to_device(base + gdn_region(C, vd, VH, 2, T) + row * vd, t.core, static_cast<size_t>(count * vd) * 2);
      }
    };
  }
  rollout_.span_first = from;
  rollout_.span_last = computed;
  rollout_.span_mixer_last = !mixed && mixer_last_ && last < L;  // the last layer's output is the next span's kept input
  if (computed > first) rollout_.reset(session_);
  const auto t_taken = Clock::now();
  if (report_) cuda_synchronize();
  const auto t_input = Clock::now();
  const double prep_before = rollout_.span_prep_seconds, wait_before = rollout_.span_wait_seconds;
  if (by_calls) {  // every call's rows queued on the copy stream, an event after each (complete at the span's end: it synchronizes the device)
    const int64_t calls = (T + chunk_ - 1) / chunk_;
    if (input_stream_ == nullptr) input_stream_ = stream_create_nonblocking();
    while (static_cast<int64_t>(input_events_.size()) < calls) input_events_.push_back(event_create());
    void* compute = compute_stream();
    set_compute_stream(input_stream_);
    for (int64_t k = 0; k < calls; ++k) {
      const int64_t r0 = k * chunk_, n = std::min(chunk_, T - r0);
      copy_host_to_device_async(tape(in) + r0 * H, held + r0 * H, static_cast<size_t>(n * H) * 4);
      event_record(input_events_[static_cast<size_t>(k)]);
    }
    set_compute_stream(compute);
  }
  if (resumed) {  // a call's rows of the input and of the given output to one of two stages, on the copy stream
    if (input_stream_ == nullptr) input_stream_ = stream_create_nonblocking();
    while (input_events_.size() < 2) input_events_.push_back(event_create());
    while (call_events_.size() < 2) call_events_.push_back(event_create());
    for (int s = 0; s < 2; ++s) {
      if (resume_stage_[s].nbytes() < static_cast<size_t>(chunk_ * H) * 4) resume_stage_[s] = DeviceBuffer(static_cast<size_t>(chunk_ * H) * 4);
      if (resume_mix_[s].nbytes() < static_cast<size_t>(chunk_ * H) * 2) resume_mix_[s] = DeviceBuffer(static_cast<size_t>(chunk_ * H) * 2);
    }
  }
  for (row = 0; computed > first && row < T; row += chunk_) {
    count = std::min(chunk_, T - row);
    std::vector<int64_t> pos(static_cast<size_t>(3 * count));
    for (int axis = 0; axis < 3; ++axis) std::copy_n(input_pos_.begin() + axis * T + row, count, pos.begin() + axis * count);
    if (by_calls) stream_wait_event(input_events_[static_cast<size_t>(row / chunk_)]);
    if (resumed) {  // the stage is written again once the call before last, which read it, is over
      const int64_t k = row / chunk_;
      const size_t s = static_cast<size_t>(k % 2);
      void* compute = compute_stream();
      set_compute_stream(input_stream_);
      if (k >= 2) stream_wait_event(call_events_[s]);
      copy_host_to_device_async(resume_stage_[s].data(), held + row * H, static_cast<size_t>(count * H) * 4);
      copy_host_to_device_async(resume_mix_[s].data(), given + row * H, static_cast<size_t>(count * H) * 2);
      event_record(input_events_[s]);
      set_compute_stream(compute);
      stream_wait_event(input_events_[s]);
      rollout_.span_stream = static_cast<const float*>(resume_stage_[s].data());
      rollout_.span_given_mix = static_cast<const uint16_t*>(resume_mix_[s].data());
      rollout_.append({SessionRows{session_, count, input_ids_.data() + row, pos.data()}});
      event_record(call_events_[s]);
      continue;
    }
    rollout_.span_stream = tape(in) + row * H;
    rollout_.append({SessionRows{session_, count, input_ids_.data() + row, pos.data()}});
  }
  if (mixed) mix_add(last - 1, layer_input(last - 1), tape(1 + 2 * (last - 1)));
  const auto t_queued = Clock::now();
  rollout_.span_done();  // (the calls queued without waits: every device synchronized, the shares' waits checked)
  cuda_synchronize();
  if (report_) {  // the span's input (read, copied), its calls' host queueing and their whole time, by the last layer's kind
    auto sec = [](Clock::time_point a, Clock::time_point b) { return std::chrono::duration<double>(b - a).count(); };
    const std::string kind = c.full_attention[static_cast<size_t>(last - 1)] ? "span_att" : "span_delta";
    report_parts_["span_input"] += sec(t_start, t_input);
    report_parts_["span_input_hold"] += sec(t_start, t_held);
    report_parts_["span_input_wait"] += sec(t_held, t_read);
    // its parts: the next span's read started (its page-locked memory, the file's writes flushed first), the input
    // to the device (from memory without a file: in the part before), the boundaries' device memory, the layers
    // taken from the span and the session reset, the device's work queued before
    report_parts_["span_input_next"] += sec(t_read, t_next);
    report_parts_["span_input_copy"] += sec(t_next, t_copied);
    report_parts_["span_input_holds"] += sec(t_copied, t_holds);
    report_parts_["span_input_take"] += sec(t_holds, t_taken);
    report_parts_["span_input_sync"] += sec(t_taken, t_input);
    report_parts_[kind + "_queue"] += sec(t_input, t_queued);
    report_parts_[kind + "_calls"] += sec(t_input, Clock::now());
    report_parts_[kind + "_prep"] += rollout_.span_prep_seconds - prep_before;
    report_parts_[kind + "_wait"] += rollout_.span_wait_seconds - wait_before;
  }
  span_first_ = first;
  span_last_ = last;
}

// ---- pieces shared by the halves -------------------------------------------------------------------------------

void Update::zero_async(void* p, size_t nbytes) {
  if (nbytes) check_cuda(cudaMemsetAsync(p, 0, nbytes, static_cast<cudaStream_t>(compute_stream())), "cudaMemsetAsync");
}

void Update::release_rows() {
  for (auto& owned : rollout_.parts_) {
    if (static_cast<size_t>(owned->index) >= lanes_.size()) break;
    DeviceScope scope(owned->device);
    Lanes& l = lanes_[static_cast<size_t>(owned->index)];
    for (DeviceBuffer* b : {&l.h, &l.gy, &l.dh, &l.peer, &l.keys, &l.values, &l.d_keys, &l.d_values, &l.states, &l.carried, &l.gdn_rows}) b->reset();
    l.taken.clear();
    l.spare.clear();
  }
  DeviceScope scope(rollout_.lead_part().device);
  adjoint_.reset();
  spare_.reset();
}

void Update::lanes(int64_t rows) {
  const Config& c = rollout_.config();
  const int64_t T = rows, H = c.hidden, W = c.conv_width, rot = c.rotary_dim(), hd = c.head_dim;
  const int64_t chunks = (T + chunk_ - 1) / chunk_, last = T - (chunks - 1) * chunk_;
  std::vector<float> c32, s32;
  rollout_.rotary_tables(pos_, nullptr, nullptr, &c32, &s32);
  std::vector<int32_t> index(static_cast<size_t>(chunk_));
  for (int64_t r = 0; r < chunk_; ++r) index[static_cast<size_t>(r)] = static_cast<int32_t>(r);
  // row_session [R] zeros | slot 0 | row_begin 0, R | commit R
  auto small = [](int64_t R) {
    std::vector<int32_t> v(static_cast<size_t>(R) + 4, 0);
    v[static_cast<size_t>(R) + 2] = static_cast<int32_t>(R);
    v[static_cast<size_t>(R) + 3] = static_cast<int32_t>(R);
    return v;
  };
  const std::vector<int32_t> small_full = small(chunk_), small_last = small(last);
  auto upload = [](const auto& v) {
    DeviceBuffer b(v.size() * sizeof(v[0]));
    copy_host_to_device(b.data(), v.data(), b.nbytes());
    return b;
  };
  lanes_.resize(rollout_.parts_.size());
  for (auto& owned : rollout_.parts_) {
    Part& part = *owned;
    Lanes& l = lanes_[static_cast<size_t>(part.index)];
    DeviceScope scope(part.device);
    const size_t bf16_rows = static_cast<size_t>(T * H) * 2, f32_rows = static_cast<size_t>(T * H) * 4;
    if (l.h.nbytes() != bf16_rows) {
      l.h = DeviceBuffer(bf16_rows);
      l.gy = DeviceBuffer(bf16_rows);
      l.dh = DeviceBuffer(f32_rows);
      const bool by_columns = dh_columns_ && rollout_.direct_ && kernels::share_columns_fit(H, static_cast<int>(rollout_.parts_.size()));
      l.peer = part.index == 0 && rollout_.parts_.size() > 1 && !by_columns ? DeviceBuffer(f32_rows) : DeviceBuffer();  // (summed in columns: none)
      const size_t kv = static_cast<size_t>(part.kv_heads * T * hd);
      l.keys = DeviceBuffer(kv * 2);
      l.values = DeviceBuffer(kv * 2);
      l.d_keys = DeviceBuffer(kv * 4);
      l.d_values = DeviceBuffer(kv * 4);
      const size_t state = static_cast<size_t>(part.value_heads) * 128 * 128, carry = static_cast<size_t>(part.conv_channels() * (W - 1));
      l.states = DeviceBuffer(static_cast<size_t>(chunks) * state * 4);
      l.carried = DeviceBuffer(static_cast<size_t>(chunks) * carry * 2);
      l.state = DeviceBuffer(state * 4);
      l.carry = DeviceBuffer(carry * 2);
      l.adjoint = DeviceBuffer(state * 4);
      l.tail = DeviceBuffer(static_cast<size_t>((W - 1) * part.conv_channels()) * 4);
      l.tail_next = DeviceBuffer(l.tail.nbytes());
    }
    l.cos = upload(c32);
    l.sin = upload(s32);
    l.index = upload(index);
    l.small_full = upload(small_full);
    l.small_last = upload(small_last);
    if (l.ready == nullptr) {
      l.ready = event_create();
      l.copied = event_create();
      l.finished = event_create();
      l.summed = event_create();
      l.scattered = event_create();
    }
    if (delta_overlap_ && !plain_delta_ && l.side == nullptr) {
      l.side = stream_create_nonblocking();
      for (int k = 0; k < 2; ++k) {
        l.side_in[k] = event_create();
        l.side_out[k] = event_create();
      }
    }
  }
  (void)rot;
}

void Update::begin_half(const std::string& norm, const float* x, const float* g) {
  const Config& c = rollout_.config();
  const int64_t T = rows_, H = c.hidden;
  Part& lead = rollout_.lead_part();
  Lanes& l0 = lanes_[0];
  {
    DeviceScope scope(lead.device);
    for (size_t p = 1; p < lanes_.size(); ++p) stream_wait_event(lanes_[p].copied);  // the last half's copies are made
    const size_t mark = arena(lead).mark();
    float* inv = floats(lead, T);
    kernels::row_inv_rms_f32(x, inv, c.norm_eps, T, H);
    kernels::rms_norm_from_inv_f32_to_bf16(x, inv, static_cast<const float*>(lead.param(norm + ".f32").data.data()), static_cast<uint16_t*>(l0.h.data()), T, H);
    kernels::cast_f32_to_bf16(g, static_cast<uint16_t*>(l0.gy.data()), T * H);
    arena(lead).release(mark);
    event_record(l0.ready);
  }
  const size_t P = lanes_.size();
  if (P > 2 && spread_halves_ && rollout_.direct_) {
    // the rows in P pieces: piece p to share p from the first share, then every share the other pieces from their keepers
    auto piece = [&](size_t q) {
      const size_t row = static_cast<size_t>(H) * 2, first = static_cast<size_t>(T) * q / P, last = static_cast<size_t>(T) * (q + 1) / P;
      return std::make_pair(first * row, (last - first) * row);
    };
    for (size_t p = 1; p < P; ++p) {
      Part& part = *rollout_.parts_[p];
      Lanes& l = lanes_[p];
      DeviceScope scope(part.device);
      stream_wait_event(l0.ready);  // h and gy are computed, and the last half's dh of this share was taken
      for (DeviceBuffer* b : {&l.h, &l.gy}) {
        const DeviceBuffer& from = b == &l.h ? l0.h : l0.gy;
        const auto [at, bytes] = piece(p);
        copy_peer_async(static_cast<char*>(b->data()) + at, part.device, static_cast<const char*>(from.data()) + at, lead.device, bytes);
      }
      event_record(l.scattered);
    }
    for (size_t p = 1; p < P; ++p) {
      Part& part = *rollout_.parts_[p];
      Lanes& l = lanes_[p];
      DeviceScope scope(part.device);
      for (size_t q = 0; q < P; ++q) {
        if (q == p) continue;
        if (q != 0) stream_wait_event(lanes_[q].scattered);
        const Lanes& keeper = lanes_[q];
        const int keeper_device = rollout_.parts_[q]->device;
        for (DeviceBuffer* b : {&l.h, &l.gy}) {
          const DeviceBuffer& from = b == &l.h ? keeper.h : keeper.gy;
          const auto [at, bytes] = piece(q);
          copy_peer_async(static_cast<char*>(b->data()) + at, part.device, static_cast<const char*>(from.data()) + at, keeper_device, bytes);
        }
      }
      event_record(l.copied);
    }
    return;
  }
  for (size_t p = 1; p < P; ++p) {
    Part& part = *rollout_.parts_[p];
    Lanes& l = lanes_[p];
    DeviceScope scope(part.device);
    stream_wait_event(l0.ready);  // h and gy are computed, and the last half's dh of this share was taken
    copy_peer_async(l.h.data(), part.device, l0.h.data(), lead.device, l.h.nbytes());
    copy_peer_async(l.gy.data(), part.device, l0.gy.data(), lead.device, l.gy.nbytes());
    event_record(l.copied);
  }
}

void Update::end_half(const std::string& norm, const float* x, const float* g_through, float* g_x) {
  const Config& c = rollout_.config();
  const int64_t T = rows_, H = c.hidden;
  Part& lead = rollout_.lead_part();
  for (size_t p = 1; p < lanes_.size(); ++p) {
    DeviceScope scope(rollout_.parts_[p]->device);
    event_record(lanes_[p].finished);
  }
  float* dh = static_cast<float*>(lanes_[0].dh.data());
  const size_t P = lanes_.size();
  if (P > 1 && dh_columns_ && rollout_.direct_ && kernels::share_columns_fit(H, static_cast<int>(P))) {
    // every share sums its columns of the shares' dh into the first share's, in share order, once every dh is complete
    {
      DeviceScope scope(lead.device);
      event_record(lanes_[0].finished);
    }
    kernels::ShareTerms t;
    t.terms = static_cast<int>(P);
    for (size_t p = 0; p < P; ++p) t.term[p] = static_cast<const float*>(lanes_[p].dh.data());
    for (size_t q = 0; q < P; ++q) {
      DeviceScope scope(rollout_.parts_[q]->device);
      for (size_t p = 0; p < P; ++p)
        if (p != q) stream_wait_event(lanes_[p].finished);
      kernels::sum_columns_f32(t, static_cast<int>(q), dh, T, H);
      event_record(lanes_[q].summed);
    }
    DeviceScope scope(lead.device);
    for (size_t q = 1; q < P; ++q) stream_wait_event(lanes_[q].summed);
  } else {
    DeviceScope scope(lead.device);
    for (size_t p = 1; p < P; ++p) {
      stream_wait_event(lanes_[p].finished);
      copy_peer_async(lanes_[0].peer.data(), lead.device, lanes_[p].dh.data(), rollout_.parts_[p]->device, lanes_[0].peer.nbytes());
      kernels::add_f32(dh, static_cast<const float*>(lanes_[0].peer.data()), dh, T * H);
    }
  }
  DeviceScope scope(lead.device);
  // the next half's h and gy go out behind this event: the shares' dh have been read by then
  // (begin_half records lanes_[0].ready after this point on the same stream)
  const size_t mark = arena(lead).mark();
  float* inv = floats(lead, T);
  kernels::row_inv_rms_f32(x, inv, c.norm_eps, T, H);
  float* norm_scratch = floats(lead, kernels::rms_norm_backward_scratch_floats(T, H));
  kernels::rms_norm_backward_f32(x, inv, static_cast<const float*>(lead.param(norm + ".f32").data.data()), dh, g_x, grad_buffer(lead, norm), T, H, true, norm_scratch);
  kernels::add_f32(g_x, g_through, g_x, T * H);
  arena(lead).release(mark);
}

void Update::add_from(Part& part, float* dh, float*& total, int64_t rows) {
  const int64_t n = rows * rollout_.config().hidden;
  Part& lead = rollout_.lead_part();
  if (part.index == 0) {
    total = dh;
    return;
  }
  float* here = floats(lead, n);
  carry(part, dh, lead, here, static_cast<size_t>(n) * 4);
  DeviceScope scope(lead.device);
  kernels::add_f32(total, here, total, n);
}

// The norm out = bf16(x inv (1 + w)) over the fp32 stream: g_x = g_through + the norm's input adjoint for g_out, the
// adjoint of its output.
void Update::norm_backward(const std::string& weight, const float* x, const float* g_out, const float* g_through, float* g_x, int64_t rows) {
  const Config& c = rollout_.config();
  const int64_t H = c.hidden;
  Part& lead = rollout_.lead_part();
  DeviceScope scope(lead.device);
  float* inv = floats(lead, rows);
  float* dx = floats(lead, rows * H);
  float* norm_scratch = floats(lead, kernels::rms_norm_backward_scratch_floats(rows, H));
  kernels::row_inv_rms_f32(x, inv, c.norm_eps, rows, H);
  kernels::rms_norm_backward_f32(x, inv, static_cast<const float*>(lead.param(weight + ".f32").data.data()), g_out, dx, grad_buffer(lead, weight), rows, H, true,
                                 norm_scratch);
  if (g_through != nullptr) {
    kernels::add_f32(g_through, dx, g_x, rows * H);
  } else {
    copy_device_to_device(g_x, dx, static_cast<size_t>(rows * H) * 4);
  }
}

// ---- the head and the final norm -------------------------------------------------------------------------------

void Update::head(const std::vector<float>& dense, const std::vector<int32_t>& rows, const std::vector<int64_t>& tokens, const std::vector<float>& values) {
  const Config& c = rollout_.config();
  const int64_t T = rows_, H = c.hidden, L = c.layers;
  const size_t P = rollout_.parts_.size();
  if (static_cast<int64_t>(dense.size()) != T || rows.size() != tokens.size() || rows.size() != values.size()) throw std::runtime_error("update: the head's arguments do not fit the trajectory");
  Part& lead = rollout_.lead_part();
  const int64_t wide = std::max(chunk_, wide_chunk);  // the head's rows are independent of each other: calls of many
  // the listed places by call
  std::vector<std::vector<size_t>> places(static_cast<size_t>((T + wide - 1) / wide));
  for (size_t i = 0; i < rows.size(); ++i) places.at(static_cast<size_t>(rows[i] / wide)).push_back(i);
  int64_t widest = 0;
  for (auto& owned : rollout_.parts_) widest = std::max(widest, owned->vocab);
  for (auto& owned : rollout_.parts_) reserve(*owned, wide * (widest * 6 + H * 24) + (int64_t{8} << 20));
  const float* x_last = tape(2 * L);
  float* g = static_cast<float*>(adjoint_.data());
  for (int64_t first = 0; first < T; first += wide) {
    const int64_t R = std::min(wide, T - first);
    std::vector<size_t> marks;
    for (auto& owned : rollout_.parts_) marks.push_back(arena(*owned).mark());
    // the final states again (the forward's bits), the shares' logits, every row's log sum exp over the shares
    uint16_t* final = nullptr;
    {
      DeviceScope scope(lead.device);
      float* inv = floats(lead, R);
      final = halves(lead, R * H);
      kernels::row_inv_rms_f32(x_last + first * H, inv, c.norm_eps, R, H);
      kernels::rms_norm_from_inv_f32_to_bf16(x_last + first * H, inv, static_cast<const float*>(lead.param("norm.weight.f32").data.data()), final, R, H);
    }
    std::vector<const uint16_t*> finals(P);
    std::vector<float*> logits(P);
    std::vector<std::vector<float>> stats(P, std::vector<float>(static_cast<size_t>(2 * R)));
    for (auto& owned : rollout_.parts_) {
      Part& part = *owned;
      const size_t p = static_cast<size_t>(part.index);
      finals[p] = final;
      if (part.index != 0) {
        uint16_t* here = halves(part, R * H);
        carry(lead, final, part, here, static_cast<size_t>(R * H) * 2);
        finals[p] = here;
      }
      DeviceScope scope(part.device);
      logits[p] = floats(part, R * part.vocab);
      rollout_.product(part, finals[p], part.w("lm_head.weight"), logits[p], R, H, part.vocab, true);
      float* o = floats(part, 2 * R);
      kernels::max_sum_exp_rows_f32(logits[p], o, o + R, R, part.vocab);
      cuda_synchronize();
      copy_device_to_host(stats[p].data(), o, static_cast<size_t>(2 * R) * 4);
    }
    std::vector<float> lse(static_cast<size_t>(R));
    for (int64_t r = 0; r < R; ++r) {
      double top = -INFINITY, sum = 0.0;
      for (const auto& s : stats) top = std::max(top, static_cast<double>(s[static_cast<size_t>(r)]));
      for (const auto& s : stats) sum += static_cast<double>(s[static_cast<size_t>(R + r)]) * std::exp(static_cast<double>(s[static_cast<size_t>(r)]) - top);
      lse[static_cast<size_t>(r)] = static_cast<float>(top + std::log(sum));
    }
    // the gradient at the logits, rounded to bf16 as the adjoint of a bf16 product is; lm_head's gradient and the
    // final states' adjoint
    float* g_final = nullptr;
    for (auto& owned : rollout_.parts_) {
      Part& part = *owned;
      const size_t p = static_cast<size_t>(part.index);
      DeviceScope scope(part.device);
      float* lse_d = floats(part, R);
      float* coef = floats(part, R);
      copy_host_to_device(lse_d, lse.data(), static_cast<size_t>(R) * 4);
      copy_host_to_device(coef, dense.data() + first, static_cast<size_t>(R) * 4);
      uint16_t* dz = halves(part, R * part.vocab);
      kernels::scaled_softmax_rows_f32_to_bf16(logits[p], lse_d, coef, dz, R, part.vocab);
      std::vector<int64_t> at;
      std::vector<uint16_t> put;
      for (const size_t i : places[static_cast<size_t>(first / wide)]) {
        const int64_t t = tokens[i] - part.vocab_first;
        if (t < 0 || t >= part.vocab) continue;
        at.push_back((static_cast<int64_t>(rows[i]) - first) * part.vocab + t);
        put.push_back(to_bf16(values[i]));
      }
      if (!at.empty()) {
        int64_t* at_d = static_cast<int64_t*>(arena(part).alloc(at.size() * 8));
        uint16_t* put_d = halves(part, static_cast<int64_t>(put.size()));
        copy_host_to_device(at_d, at.data(), at.size() * 8);
        copy_host_to_device(put_d, put.data(), put.size() * 2);
        kernels::put_values_bf16(dz, at_d, put_d, static_cast<int64_t>(put.size()));
      }
      weight_grad(blas(part), dz, part.vocab, finals[p], H, R, grad_buffer(part, "lm_head.weight"));
      float* dh = floats(part, R * H);
      input_grad(blas(part), dz, part.w("lm_head.weight"), dh, R, H, part.vocab, false);
      add_from(part, dh, g_final, R);
    }
    norm_backward("norm.weight", x_last + first * H, g_final, nullptr, g + first * H, R);
    for (auto& owned : rollout_.parts_) {
      DeviceScope scope(owned->device);
      cuda_synchronize();
      arena(*owned).release(marks[static_cast<size_t>(owned->index)]);
    }
  }
}

// ---- the MLP half ----------------------------------------------------------------------------------------------

void Update::mlp(int64_t layer) {
  const Config& c = rollout_.config();
  const int64_t T = rows_, H = c.hidden;
  const std::string norm = layer_name(layer, "post_attention_layernorm.weight");
  const float* x_mid = tape(1 + 2 * layer);
  const float* g_out = static_cast<const float*>(adjoint_.data());
  float* g_mid = static_cast<float*>(spare_.data());
  const int64_t wide = std::max(chunk_, wide_chunk);  // the MLP's rows are independent of each other: calls of many
  for (auto& owned : rollout_.parts_) reserve(*owned, wide * (owned->intermediate * 10 + H * 8) + T * (H / 16 + 16) + (int64_t{8} << 20));
  begin_half(norm, x_mid, g_out);
  for (int64_t first = 0; first < T; first += wide) {
    const int64_t R = std::min(wide, T - first);
    for (auto& owned : rollout_.parts_) {
      Part& part = *owned;
      Lanes& l = lanes_[static_cast<size_t>(part.index)];
      const int64_t I = part.intermediate;
      DeviceScope scope(part.device);
      const size_t mark = arena(part).mark();
      const uint16_t* h = static_cast<const uint16_t*>(l.h.data()) + first * H;
      const uint16_t* gy = static_cast<const uint16_t*>(l.gy.data()) + first * H;
      // the half again: gate, up, act = bf16(bf16(silu(gate)) up)
      const uint16_t* wg = part.w(layer_name(layer, "mlp.gate_proj.weight"));
      const uint16_t* wu = part.w(layer_name(layer, "mlp.up_proj.weight"));
      const uint16_t* wd = part.w(layer_name(layer, "mlp.down_proj.weight"));
      uint16_t* gate = halves(part, R * I);
      uint16_t* up = halves(part, R * I);
      uint16_t* act = halves(part, R * I);
      rollout_.product(part, h, wg, gate, R, H, I, false);
      rollout_.product(part, h, wu, up, R, H, I, false);
      kernels::silu_mul_bf16(gate, up, act, R * I);
      // down [H, I]: its gradient, and the adjoint of act
      weight_grad(blas(part), gy, H, act, I, R, grad_buffer(part, layer_name(layer, "mlp.down_proj.weight")));
      uint16_t* d_act = act;  // act is read no more after the gradient above is queued
      blas(part).linear_input_grad(DType::BF16, gy, wd, d_act, R, I, H);
      // act = s up with s = bf16(silu(gate)): d_up = d_act s, d_gate = silu'(gate) (d_act up)
      uint16_t* sg = halves(part, R * I);
      kernels::silu_bf16(gate, sg, R * I);
      uint16_t* d_up = sg;
      kernels::mul_bf16(d_act, sg, d_up, R * I);
      uint16_t* d_gate = up;
      kernels::mul_bf16(d_act, up, d_gate, R * I);
      kernels::silu_backward_bf16(gate, d_gate, d_gate, R * I);
      weight_grad(blas(part), d_gate, I, h, H, R, grad_buffer(part, layer_name(layer, "mlp.gate_proj.weight")));
      weight_grad(blas(part), d_up, I, h, H, R, grad_buffer(part, layer_name(layer, "mlp.up_proj.weight")));
      float* dh = static_cast<float*>(l.dh.data()) + first * H;
      input_grad(blas(part), d_gate, wg, dh, R, H, I, false);
      input_grad(blas(part), d_up, wu, dh, R, H, I, true);
      arena(part).release(mark);  // the next call's work is queued behind this one's on the device
    }
  }
  end_half(norm, x_mid, g_out, g_mid);
  flip();
}

void Update::mixer(int64_t layer) {
  if (rollout_.config().full_attention[static_cast<size_t>(layer)]) {
    attention(layer);
  } else {
    delta(layer);
  }
  flip();
}

// ---- the attention half ----------------------------------------------------------------------------------------

// The queries of an attention call in the backward: the update's chunk, halved until a call's probabilities against
// every key of the trajectory ([heads, rows, keys] fp32 and bf16, and their adjoints) fit kAttentionBytes, 32 at least.
// The gradients' bits depend on it (the keys' and values' adjoints are summed over the calls); a trajectory's rows
// decide it.
int64_t Update::attention_rows(int64_t rows, int64_t heads) const {
  const int64_t budget = attention_bytes_ > 0 ? attention_bytes_ : kAttentionBytes;  // FRT_TRAIN_LM_ATTENTION_BYTES (tests)
  int64_t q = chunk_;
  while (q / 2 >= 32 && q * heads * rows * 12 > budget) q /= 2;
  return q;
}

void Update::attention(int64_t layer) {
  const Config& c = rollout_.config();
  const int64_t T = rows_, H = c.hidden, hd = c.head_dim, rot = c.rotary_dim();
  const std::string norm = layer_name(layer, "input_layernorm.weight");
  const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
  const float* x_in = layer_input(layer);
  const float* g_mid = static_cast<const float*>(adjoint_.data());
  float* g_in = static_cast<float*>(spare_.data());
  for (auto& owned : rollout_.parts_) {
    Part& part = *owned;
    Lanes& l = lanes_[static_cast<size_t>(part.index)];
    const int64_t Hq = part.heads, pitch = 2 * Hq * hd + 2 * part.kv_heads * hd;
    DeviceScope scope(part.device);
    const int64_t quadratic = fused_attention_ ? 3 * T * Hq * hd * 2 + 2 * Hq * T * 4 + Hq * std::min(T, kFusedQueryRows) * hd * 4 : attention_rows(T, Hq) * Hq * T * 12;
    reserve(part, chunk_ * (H * 4 + pitch * 8 + Hq * hd * 64) + quadratic + T * (H / 16 + 16) + (int64_t{8} << 20));
    zero_async(l.d_keys.data(), l.d_keys.nbytes());
    zero_async(l.d_values.data(), l.d_values.nbytes());
  }
  // with the report on: events on the first share's stream at the half's parts (the second share's run alongside)
  std::vector<std::pair<std::string, std::array<void*, 2>>> marks;
  auto mark = [&](Part& part, const char* name, int edge) {
    if (!report_ || part.index != 0) return;
    if (edge == 0) marks.push_back({name, {event_timed_create(), nullptr}});
    else marks.back().second[1] = event_timed_create();
    event_record(marks.back().second[static_cast<size_t>(edge)]);
  };
  {
    Part& lead = rollout_.lead_part();
    DeviceScope scope(lead.device);
    mark(lead, "att_halves", 0);
    begin_half(norm, x_in, g_mid);
    mark(lead, "att_halves", 1);
  }
  // a call's rows of a share: the stacked projections and, normalized and rotated, its queries, keys and values
  struct Rows {
    uint16_t* stacked = nullptr;
    uint16_t* q = nullptr;
    uint16_t* k = nullptr;
    uint16_t* v = nullptr;
    const float* cos = nullptr;
    const float* sin = nullptr;
  };
  auto rows_of = [&](Part& part, const uint16_t* h, int64_t first, int64_t R) {
    const Lanes& l = lanes_[static_cast<size_t>(part.index)];
    const int64_t Hq = part.heads, Hk = part.kv_heads, q_row = Hq * hd, kv_row = Hk * hd, pitch = 2 * q_row + 2 * kv_row;
    Rows out;
    out.stacked = halves(part, R * pitch);
    rollout_.product(part, h, part.w(layer_name(layer, "self_attn.in_proj")), out.stacked, R, H, pitch, false);
    out.q = halves(part, R * q_row);
    out.k = halves(part, R * kv_row);
    out.v = halves(part, R * kv_row);
    out.cos = static_cast<const float*>(l.cos.data()) + first * rot;
    out.sin = static_cast<const float*>(l.sin.data()) + first * rot;
    kernels::AttentionRows rows;
    rows.stacked = out.stacked;
    rows.pitch = pitch;
    rows.q_offset = 0;
    rows.k_offset = 2 * q_row;
    rows.v_offset = 2 * q_row + kv_row;
    rows.rows = R;
    rows.heads = Hq;
    rows.kv_heads = Hk;
    rows.head_dim = hd;
    rows.rot = rot;
    rows.q_weight = part.w(layer_name(layer, "self_attn.q_norm.weight"));
    rows.k_weight = part.w(layer_name(layer, "self_attn.k_norm.weight"));
    rows.cos = out.cos;
    rows.sin = out.sin;
    rows.eps = c.norm_eps;
    rows.q_out = out.q;
    rows.keys = out.k;
    rows.values = out.v;
    rows.cache_at = static_cast<const int32_t*>(l.index.data());
    kernels::attention_rows_bf16(rows);
    return out;
  };
  // the fused path's arrays of the whole trajectory, a share's (the arena, for the half): the queries and the
  // adjoint of the attention's output head-major, the output, the rows' lse and delta, d_q of a group of rows
  struct Whole {
    uint16_t* q = nullptr;
    uint16_t* d_o = nullptr;
    uint16_t* out = nullptr;
    float* lse = nullptr;
    float* delta = nullptr;
    float* d_q = nullptr;
  };
  std::vector<Whole> whole(rollout_.parts_.size());
  std::vector<size_t> whole_marks(rollout_.parts_.size());
  if (fused_attention_) {
    for (auto& owned : rollout_.parts_) {
      Part& part = *owned;
      DeviceScope scope(part.device);
      const int64_t Hq = part.heads;
      Whole& w = whole[static_cast<size_t>(part.index)];
      whole_marks[static_cast<size_t>(part.index)] = arena(part).mark();
      w.q = halves(part, Hq * T * hd);
      w.d_o = halves(part, Hq * T * hd);
      w.out = halves(part, T * Hq * hd);
      w.lse = floats(part, Hq * T);
      w.delta = floats(part, Hq * T);
      w.d_q = floats(part, Hq * std::min(T, kFusedQueryRows) * hd);
    }
  }
  // the keys and values of every row, head-major (and for the fused path the queries and the output's adjoint: the
  // gate's backward reads the gate and the projection's input adjoint only)
  for (int64_t first = 0; first < T; first += chunk_) {
    const int64_t R = std::min(chunk_, T - first);
    for (auto& owned : rollout_.parts_) {
      Part& part = *owned;
      Lanes& l = lanes_[static_cast<size_t>(part.index)];
      DeviceScope scope(part.device);
      const size_t mark_at = arena(part).mark();
      mark(part, "att_kv", 0);
      const Rows rows = rows_of(part, static_cast<const uint16_t*>(l.h.data()) + first * H, first, R);
      kernels::rows_to_heads_bf16(rows.k, static_cast<uint16_t*>(l.keys.data()), T, first, R, part.kv_heads, hd);
      kernels::rows_to_heads_bf16(rows.v, static_cast<uint16_t*>(l.values.data()), T, first, R, part.kv_heads, hd);
      if (fused_attention_) {
        const int64_t Hq = part.heads, q_row = Hq * hd, pitch = 2 * q_row + 2 * part.kv_heads * hd;
        Whole& w = whole[static_cast<size_t>(part.index)];
        kernels::rows_to_heads_bf16(rows.q, w.q, T, first, R, Hq, hd);
        uint16_t* d_gated = halves(part, R * q_row);
        blas(part).linear_input_grad(DType::BF16, static_cast<const uint16_t*>(l.gy.data()) + first * H, part.w(layer_name(layer, "self_attn.o_proj.weight")), d_gated,
                                     R, q_row, H);
        float* d_att = floats(part, R * q_row);
        float* unused = floats(part, R * q_row);
        // d_att = d_gated s, s the gate's rounded sigmoid (the first argument, the attention's output, only enters d_gate)
        kernels::mul_sigmoid_backward_bf16(d_gated, rows.stacked + q_row, pitch, d_gated, d_att, unused, R, q_row);
        uint16_t* d_att_b = halves(part, R * q_row);
        kernels::cast_f32_to_bf16(d_att, d_att_b, R * q_row);
        kernels::rows_to_heads_bf16(d_att_b, w.d_o, T, first, R, Hq, hd);
      }
      mark(part, "att_kv", 1);
      arena(part).release(mark_at);
    }
  }
  // the back of a call (either path): d_q (head-major fp32 [heads][tokens][hd], the call's rows from `at`), the
  // trajectory's d_k and d_v (complete for the call's rows: the calls after it are done, or the fused backward), back
  // to rows, the rotation's transpose, the norms of the raw queries and keys, the stacked projections' adjoint
  // [query | gate | key | value] rounded to bf16 as their output is, the input projection's gradients
  // with wide gradients (the fused path): the projections' gradients over a group of calls (wide_chunk rows): the
  // calls' stacked adjoints and gated outputs gathered, the products when the group's last call is done
  int64_t wide_first = -1, wide_end = -1;  // the group of the call in hand (-1: a call at a time)
  bool wide_done = false;                  // the call in hand ends its group
  auto back_rows = [&](Part& part, const Rows& rows, int64_t first, int64_t R, const float* dq_heads, int64_t tokens, int64_t at, const float* d_gate) {
    Lanes& l = lanes_[static_cast<size_t>(part.index)];
    const int64_t Hq = part.heads, Hk = part.kv_heads, q_row = Hq * hd, kv_row = Hk * hd, pitch = 2 * q_row + 2 * kv_row;
    Blas& blas = this->blas(part);
    const uint16_t* h = static_cast<const uint16_t*>(l.h.data()) + first * H;
    float* dq = floats(part, R * q_row);
    float* dk = floats(part, R * kv_row);
    float* dv = floats(part, R * kv_row);
    kernels::heads_to_rows_range_f32(dq_heads, dq, tokens, at, R, Hq, hd);
    kernels::heads_to_rows_range_f32(static_cast<const float*>(l.d_keys.data()), dk, T, first, R, Hk, hd);
    kernels::heads_to_rows_range_f32(static_cast<const float*>(l.d_values.data()), dv, T, first, R, Hk, hd);
    kernels::partial_rotary_backward_f32(dq, rows.cos, rows.sin, R, Hq, hd, rot);
    kernels::partial_rotary_backward_f32(dk, rows.cos, rows.sin, R, Hk, hd, rot);
    auto head_norm_backward = [&](const std::string& weight, int64_t offset, int64_t heads, float* grad_out) {
      float* raw = floats(part, R * heads * hd);
      float* inv_h = floats(part, R * heads);
      float* w32 = floats(part, hd);
      float* out = floats(part, R * heads * hd);
      kernels::cast_rows_bf16_to_f32(rows.stacked + offset, pitch, raw, heads * hd, R, heads * hd);
      kernels::row_inv_rms_f32(raw, inv_h, c.norm_eps, R * heads, hd);
      kernels::cast_bf16_to_f32(part.w(weight), w32, hd);
      float* norm_scratch = floats(part, kernels::rms_norm_backward_scratch_floats(R * heads, hd));
      kernels::rms_norm_backward_f32(raw, inv_h, w32, grad_out, out, grad_buffer(part, weight), R * heads, hd, true, norm_scratch);
      return out;
    };
    const float* dq_raw = head_norm_backward(layer_name(layer, "self_attn.q_norm.weight"), 0, Hq, dq);
    const float* dk_raw = head_norm_backward(layer_name(layer, "self_attn.k_norm.weight"), 2 * q_row, Hk, dk);
    uint16_t* d_stacked = wide_first >= 0 ? static_cast<uint16_t*>(l.wide_stacked.data()) + (first - wide_first) * pitch : halves(part, R * pitch);
    kernels::cast_f32_to_bf16_rows(dq_raw, q_row, d_stacked, pitch, R, q_row);
    kernels::cast_f32_to_bf16_rows(d_gate, q_row, d_stacked + q_row, pitch, R, q_row);
    kernels::cast_f32_to_bf16_rows(dk_raw, kv_row, d_stacked + 2 * q_row, pitch, R, kv_row);
    kernels::cast_f32_to_bf16_rows(dv, kv_row, d_stacked + 2 * q_row + kv_row, pitch, R, kv_row);
    if (wide_first < 0) {
      weight_grad(blas, d_stacked, pitch, h, H, R, grad_buffer(part, layer_name(layer, "self_attn.in_proj")));
    } else if (wide_done) {
      weight_grad(blas, static_cast<const uint16_t*>(l.wide_stacked.data()), pitch, static_cast<const uint16_t*>(l.h.data()) + wide_first * H, H, wide_end - wide_first,
                  grad_buffer(part, layer_name(layer, "self_attn.in_proj")));
    }
    input_grad(blas, d_stacked, part.w(layer_name(layer, "self_attn.in_proj")), static_cast<float*>(l.dh.data()) + first * H, R, H, pitch, false);
  };
  // the gate of a call and the output projection [H, q_row]: the projection's gradient, the gate's adjoint (d_gate)
  auto gate_back = [&](Part& part, const Rows& rows, int64_t first, int64_t R, const uint16_t* att, float* d_att, float* d_gate) {
    Lanes& l = lanes_[static_cast<size_t>(part.index)];
    const int64_t Hq = part.heads, q_row = Hq * hd, pitch = 2 * q_row + 2 * part.kv_heads * hd;
    Blas& blas = this->blas(part);
    const uint16_t* gy = static_cast<const uint16_t*>(l.gy.data()) + first * H;
    const uint16_t* gate = rows.stacked + q_row;
    uint16_t* gated = wide_first >= 0 ? static_cast<uint16_t*>(l.wide_gated.data()) + (first - wide_first) * q_row : halves(part, R * q_row);
    kernels::mul_sigmoid_rows_bf16(att, gate, pitch, gated, R, q_row);
    const uint16_t* wo = part.w(layer_name(layer, "self_attn.o_proj.weight"));
    uint16_t* d_gated = gated;
    if (wide_first < 0) {
      weight_grad(blas, gy, H, gated, q_row, R, grad_buffer(part, layer_name(layer, "self_attn.o_proj.weight")));
    } else {
      if (wide_done)  // the group's gated outputs whole: its gradient, then this call's adjoint in a place of its own
        weight_grad(blas, static_cast<const uint16_t*>(l.gy.data()) + wide_first * H, H, static_cast<const uint16_t*>(l.wide_gated.data()), q_row, wide_end - wide_first,
                    grad_buffer(part, layer_name(layer, "self_attn.o_proj.weight")));
      d_gated = halves(part, R * q_row);
    }
    blas.linear_input_grad(DType::BF16, gy, wo, d_gated, R, q_row, H);
    kernels::mul_sigmoid_backward_bf16(att, gate, pitch, d_gated, d_att, d_gate, R, q_row);
  };
  if (fused_attention_ && wide_grads_ && wide_chunk > chunk_) {
    for (auto& owned : rollout_.parts_) {
      Lanes& l = lanes_[static_cast<size_t>(owned->index)];
      DeviceScope scope(owned->device);
      const int64_t q_row = owned->heads * hd, pitch = 2 * q_row + 2 * owned->kv_heads * hd;
      const int64_t rows = wide_chunk / chunk_ * chunk_;
      if (l.wide_stacked.nbytes() < static_cast<size_t>(rows * pitch) * 2) l.wide_stacked = DeviceBuffer(static_cast<size_t>(rows * pitch) * 2);
      if (l.wide_gated.nbytes() < static_cast<size_t>(rows * q_row) * 2) l.wide_gated = DeviceBuffer(static_cast<size_t>(rows * q_row) * 2);
    }
  }
  if (fused_attention_) {
    // the attention of every row in three launches a share: the forward (the output, lse, delta), the keys' and
    // values' adjoints, then a group of rows' query adjoints and the back of their calls, from the last group
    for (auto& owned : rollout_.parts_) {
      Part& part = *owned;
      Lanes& l = lanes_[static_cast<size_t>(part.index)];
      DeviceScope scope(part.device);
      const Whole& w = whole[static_cast<size_t>(part.index)];
      kernels::CausalAttention fa;
      fa.q = w.q;
      fa.k = static_cast<const uint16_t*>(l.keys.data());
      fa.v = static_cast<const uint16_t*>(l.values.data());
      fa.d_o = w.d_o;
      fa.rows = T;
      fa.q_heads = part.heads;
      fa.kv_heads = part.kv_heads;
      fa.scale = scale;
      fa.out = w.out;
      fa.lse = w.lse;
      fa.delta = w.delta;
      fa.d_k = static_cast<float*>(l.d_keys.data());
      fa.d_v = static_cast<float*>(l.d_values.data());
      mark(part, "att_fused_forward", 0);
      kernels::causal_attention_forward_bf16(fa);
      mark(part, "att_fused_forward", 1);
      mark(part, "att_fused_kv", 0);
      kernels::causal_attention_backward_kv_bf16(fa);
      mark(part, "att_fused_kv", 1);
    }
    const int64_t group_rows = std::min(T, kFusedQueryRows), groups = (T + group_rows - 1) / group_rows;
    for (int64_t gi = groups - 1; gi >= 0; --gi) {
      const int64_t g0 = gi * group_rows, gn = std::min(group_rows, T - g0);
      for (auto& owned : rollout_.parts_) {
        Part& part = *owned;
        Lanes& l = lanes_[static_cast<size_t>(part.index)];
        DeviceScope scope(part.device);
        const Whole& w = whole[static_cast<size_t>(part.index)];
        kernels::CausalAttention fa;
        fa.q = w.q;
        fa.k = static_cast<const uint16_t*>(l.keys.data());
        fa.v = static_cast<const uint16_t*>(l.values.data());
        fa.d_o = w.d_o;
        fa.rows = T;
        fa.q_heads = part.heads;
        fa.kv_heads = part.kv_heads;
        fa.scale = scale;
        fa.lse = w.lse;
        fa.delta = w.delta;
        fa.d_q = w.d_q;
        fa.q_first = g0;
        fa.q_count = gn;
        mark(part, "att_fused_q", 0);
        kernels::causal_attention_backward_q_bf16(fa);
        mark(part, "att_fused_q", 1);
      }
      for (int64_t first = g0 + ((gn - 1) / chunk_) * chunk_; first >= g0; first -= chunk_) {  // the group's calls from the last
        const int64_t R = std::min(chunk_, g0 + gn - first);
        if (wide_grads_ && wide_chunk > chunk_) {  // groups of calls (a group may straddle two of d_q's: its calls still go from the last)
          const int64_t calls = wide_chunk / chunk_;
          wide_first = first / chunk_ / calls * calls * chunk_;
          wide_end = std::min(T, wide_first + calls * chunk_);
          wide_done = first == wide_first;
        }
        for (auto& owned : rollout_.parts_) {
          Part& part = *owned;
          Lanes& l = lanes_[static_cast<size_t>(part.index)];
          DeviceScope scope(part.device);
          const size_t mark_at = arena(part).mark();
          const int64_t q_row = part.heads * hd;
          const Whole& w = whole[static_cast<size_t>(part.index)];
          mark(part, "att_rows", 0);
          const Rows rows = rows_of(part, static_cast<const uint16_t*>(l.h.data()) + first * H, first, R);
          mark(part, "att_rows", 1);
          mark(part, "att_gate", 0);
          float* d_att = floats(part, R * q_row);
          float* d_gate = floats(part, R * q_row);
          gate_back(part, rows, first, R, w.out + first * q_row, d_att, d_gate);
          mark(part, "att_gate", 1);
          mark(part, "att_back_rows", 0);
          back_rows(part, rows, first, R, w.d_q, gn, first - g0, d_gate);
          mark(part, "att_back_rows", 1);
          arena(part).release(mark_at);
        }
      }
    }
    for (auto& owned : rollout_.parts_) {
      DeviceScope scope(owned->device);
      arena(*owned).release(whole_marks[static_cast<size_t>(owned->index)]);
    }
  } else {
    // the calls from the last: a call's queries see every key up to its own rows (a long trajectory's calls take fewer
    // queries: their probabilities against every key are the half's largest array)
    const int64_t q_rows = attention_rows(T, rollout_.lead_part().heads);
    const int64_t chunks = (T + q_rows - 1) / q_rows;
    for (int64_t index = chunks - 1; index >= 0; --index) {
      const int64_t first = index * q_rows, R = std::min(q_rows, T - first), seen = first + R;
      for (auto& owned : rollout_.parts_) {
        Part& part = *owned;
        Lanes& l = lanes_[static_cast<size_t>(part.index)];
        const int64_t Hq = part.heads, Hk = part.kv_heads, group = Hq / Hk, q_row = Hq * hd;
        const int64_t gR = group * R;  // a key head's queries: its query heads' rows, one head after the other
        DeviceScope scope(part.device);
        const size_t mark_at = arena(part).mark();
        Blas& blas = this->blas(part);
        const uint16_t* h = static_cast<const uint16_t*>(l.h.data()) + first * H;
        mark(part, "att_rows", 0);
        const Rows rows = rows_of(part, h, first, R);
        const uint16_t* K = static_cast<const uint16_t*>(l.keys.data());
        const uint16_t* V = static_cast<const uint16_t*>(l.values.data());
        float* dK = static_cast<float*>(l.d_keys.data());
        float* dV = static_cast<float*>(l.d_values.data());
        // P = softmax(scale q K^T) over the keys a row sees; the attention's output P V
        uint16_t* qh = halves(part, R * q_row);
        kernels::rows_to_heads_bf16(rows.q, qh, R, 0, R, Hq, hd);
        mark(part, "att_rows", 1);
        mark(part, "att_logits", 0);
        float* probs = floats(part, Hq * R * seen);
        products(blas, false, qh, gR, hd, gR * hd, true, K, seen, hd, T * hd, probs, seen, gR * seen, Hk);
        mark(part, "att_logits", 1);
        mark(part, "att_softmax", 0);
        uint16_t* probs_b = halves(part, Hq * R * seen);
        if (fused_softmax_) {
          kernels::softmax_rows_causal_f32_bf16(probs, probs_b, scale, Hq * R, R, seen, first);
        } else {
          kernels::softmax_rows_causal_f32(probs, scale, Hq * R, R, seen, first);
          kernels::cast_f32_to_bf16(probs, probs_b, Hq * R * seen);
        }
        mark(part, "att_softmax", 1);
        mark(part, "att_values", 0);
        float* att_h = floats(part, R * q_row);
        products(blas, false, probs_b, gR, seen, gR * seen, false, V, seen, hd, T * hd, att_h, hd, gR * hd, Hk);
        float* att_r = floats(part, R * q_row);
        kernels::heads_to_rows_range_f32(att_h, att_r, R, 0, R, Hq, hd);
        uint16_t* att = halves(part, R * q_row);
        kernels::cast_f32_to_bf16(att_r, att, R * q_row);
        mark(part, "att_values", 1);
        mark(part, "att_gate", 0);
        float* d_att = floats(part, R * q_row);
        float* d_gate = floats(part, R * q_row);
        gate_back(part, rows, first, R, att, d_att, d_gate);
        // the attention's backward: the adjoint of P, of the logits, then of the queries, the keys and the values
        uint16_t* d_att_b = halves(part, R * q_row);
        kernels::cast_f32_to_bf16(d_att, d_att_b, R * q_row);
        uint16_t* d_att_h = halves(part, R * q_row);
        kernels::rows_to_heads_bf16(d_att_b, d_att_h, R, 0, R, Hq, hd);
        mark(part, "att_gate", 1);
        mark(part, "att_dlogits", 0);
        float* d_logits = floats(part, Hq * R * seen);
        products(blas, false, d_att_h, gR, hd, gR * hd, true, V, seen, hd, T * hd, d_logits, seen, gR * seen, Hk);
        mark(part, "att_dlogits", 1);
        mark(part, "att_softmax_back", 0);
        uint16_t* d_logits_b = halves(part, Hq * R * seen);
        if (fused_softmax_) {
          kernels::softmax_backward_rows_f32_bf16(probs, d_logits, d_logits_b, Hq * R, seen);
        } else {
          kernels::softmax_backward_rows_f32(probs, d_logits, Hq * R, seen);
          kernels::cast_f32_to_bf16(d_logits, d_logits_b, Hq * R * seen);
        }
        mark(part, "att_softmax_back", 1);
        mark(part, "att_dq", 0);
        float* dq_h = floats(part, R * q_row);
        products(blas, false, d_logits_b, gR, seen, gR * seen, false, K, seen, hd, T * hd, dq_h, hd, gR * hd, Hk, scale);
        mark(part, "att_dq", 1);
        mark(part, "att_dk", 0);
        products(blas, true, d_logits_b, gR, seen, gR * seen, false, qh, gR, hd, gR * hd, dK, hd, T * hd, Hk, scale, 1.0f);
        mark(part, "att_dk", 1);
        mark(part, "att_dv", 0);
        products(blas, true, probs_b, gR, seen, gR * seen, false, d_att_h, gR, hd, gR * hd, dV, hd, T * hd, Hk, 1.0f, 1.0f);
        mark(part, "att_dv", 1);
        mark(part, "att_back_rows", 0);
        back_rows(part, rows, first, R, dq_h, R, 0, d_gate);
        mark(part, "att_back_rows", 1);
        arena(part).release(mark_at);
      }
    }
  }
  Part& lead = rollout_.lead_part();
  DeviceScope scope(lead.device);
  mark(lead, "att_halves", 0);
  end_half(norm, x_in, g_mid, g_in);
  mark(lead, "att_halves", 1);
  if (report_) {  // the parts' times on the first device, summed by part
    synchronize_device(lead.device);
    for (auto& [name, ev] : marks) {
      report_parts_[name] += event_elapsed_ms(ev[0], ev[1]) / 1000.0;
      event_destroy(ev[0]);
      event_destroy(ev[1]);
    }
  }
}

// ---- the Gated DeltaNet half -----------------------------------------------------------------------------------

void Update::delta(int64_t layer) {
  const Config& c = rollout_.config();
  const int64_t T = rows_, H = c.hidden, W = c.conv_width;
  const std::string norm = layer_name(layer, "input_layernorm.weight");
  const float* x_in = layer_input(layer);
  const float* g_mid = static_cast<const float*>(adjoint_.data());
  float* g_in = static_cast<float*>(spare_.data());
  const int64_t chunks = (T + chunk_ - 1) / chunk_;
  for (auto& owned : rollout_.parts_) {
    Part& part = *owned;
    Lanes& l = lanes_[static_cast<size_t>(part.index)];
    const int64_t VH = part.value_heads, C = part.conv_channels(), pitch = C + part.value_dim() + 2 * VH;
    DeviceScope scope(part.device);
    reserve(part, chunk_ * (H * 4 + pitch * 8 + C * 24 + part.value_dim() * 24 + VH * 64) + T * (H / 16 + 16) + static_cast<int64_t>(l.state.nbytes() + l.carry.nbytes()) +
                      (delta_overlap_ && !plain_delta_ ? 0 : kernels::gated_delta_backward_scratch_floats(chunk_, part.key_heads, VH) * 4) + (int64_t{8} << 20));
    for (DeviceBuffer* b : {&l.state, &l.carry, &l.adjoint, &l.tail}) zero_async(b->data(), b->nbytes());
  }
  // with the report on: events on the first share's stream at the half's parts (the second share's run alongside)
  std::vector<std::pair<std::string, std::array<void*, 2>>> marks;
  auto mark = [&](Part& part, const char* name, int edge) {
    if (!report_ || part.index != 0) return;
    if (edge == 0) marks.push_back({name, {event_timed_create(), nullptr}});
    else marks.back().second[1] = event_timed_create();
    event_record(marks.back().second[static_cast<size_t>(edge)]);
  };
  {
    Part& lead = rollout_.lead_part();
    DeviceScope scope(lead.device);
    mark(lead, "halves", 0);
    begin_half(norm, x_in, g_mid);
    mark(lead, "halves", 1);
  }
  // a call's rows of a share from the session's state and carried inputs before it: the stacked projections, the
  // convolution's output and the rule's (the forward's kernels; `state` and `carry` are advanced)
  struct Rows {
    uint16_t* stacked = nullptr;
    uint16_t* mixed = nullptr;
    uint16_t* core = nullptr;
    const float* a_log = nullptr;
    const float* dt_bias = nullptr;
    const uint16_t* norm_w = nullptr;
  };
  // where a call's rows go: [rows][pitch] stacked, then [rows][C] mixed, then [rows][vd] core, each part's start
  // aligned to 128 elements (the products' operands stay aligned whatever the rows), in an array of `rows` rows
  auto region = [&](const Part& part, int which, int64_t rows) { return gdn_region(part.conv_channels(), part.value_dim(), part.value_heads, which, rows); };
  auto placed = [&](const Part& part, uint16_t* base, int64_t rows, int64_t first) {  // a call's places in such an array
    const int64_t C = part.conv_channels(), vd = part.value_dim(), pitch = C + vd + 2 * part.value_heads;
    Rows at;
    at.stacked = base + first * pitch;
    at.mixed = base + region(part, 1, rows) + first * C;
    at.core = base + region(part, 2, rows) + first * vd;
    return at;
  };
  // into: where the rows go (null: the arena)
  auto rows_of = [&](Part& part, const uint16_t* h, int64_t R, float* state, uint16_t* carry, const Rows* into = nullptr) {
    const Lanes& l = lanes_[static_cast<size_t>(part.index)];
    const int64_t KH = part.key_heads, VH = part.value_heads, vd = part.value_dim(), C = part.conv_channels(), pitch = C + vd + 2 * VH;
    Rows out;
    out.stacked = into != nullptr ? into->stacked : halves(part, R * pitch);
    rollout_.product(part, h, part.w(layer_name(layer, "linear_attn.in_proj")), out.stacked, R, H, pitch, false);
    const int32_t* small = static_cast<const int32_t*>((R == chunk_ ? l.small_full : l.small_last).data());  // row_session | slot | row_begin | commit
    out.mixed = into != nullptr ? into->mixed : halves(part, R * C);
    kernels::CausalConv conv;
    conv.x = out.stacked;
    conv.x_pitch = pitch;
    conv.weight = part.w(layer_name(layer, "linear_attn.conv1d.weight"));
    conv.carried = carry;
    conv.slot = small + R;
    conv.row_session = small;
    conv.row_begin = small + R + 1;
    conv.commit = small + R + 3;
    conv.out = out.mixed;
    conv.sessions = 1;
    conv.rows = R;
    conv.channels = C;
    conv.width = W;
    kernels::causal_conv_silu_bf16(conv);
    out.a_log = static_cast<const float*>(part.param(layer_name(layer, "linear_attn.A_log")).data.data());
    out.dt_bias = static_cast<const float*>(part.param(layer_name(layer, "linear_attn.dt_bias")).data.data());
    out.norm_w = part.w(layer_name(layer, "linear_attn.norm.weight"));
    out.core = into != nullptr ? into->core : halves(part, R * vd);
    kernels::GatedDeltaScan scan;
    scan.qkv = out.mixed;
    scan.z = out.stacked + C;
    scan.b = scan.z + vd;
    scan.a = scan.b + VH;
    scan.z_pitch = pitch;
    scan.gate_pitch = pitch;
    scan.a_log = out.a_log;
    scan.dt_bias = out.dt_bias;
    scan.norm_weight = out.norm_w;
    scan.state = state;
    scan.slot = small + R;
    scan.row_begin = small + R + 1;
    scan.commit = small + R + 3;
    scan.out = out.core;
    scan.sessions = 1;
    scan.key_heads = KH;
    scan.value_heads = VH;
    scan.norm_eps = c.norm_eps;
    scan.rows = R;
    kernels::gated_delta_scan_bf16(scan);
    return out;
  };
  // the mixer over the calls, the state and the carried inputs before each kept; and, when they fit, every call's
  // rows (the stacked projections, the convolution's output and the rule's), which the calls' backward would
  // otherwise compute again from the same state: the same bits
  // (or, taken from the span that computed the layer again, the states, the carried inputs and the rows are there)
  bool taken = true;
  for (auto& owned : rollout_.parts_) taken = taken && lanes_[static_cast<size_t>(owned->index)].taken.count(layer) > 0;
  auto swap_taken = [&]() {
    for (auto& owned : rollout_.parts_) {
      Lanes& l = lanes_[static_cast<size_t>(owned->index)];
      Lanes::Taken& t = l.taken.at(layer);
      std::swap(l.states, t.states);
      std::swap(l.carried, t.carried);
      std::swap(l.gdn_rows, t.rows);
    }
  };
  if (taken) swap_taken();
  const int64_t kept_bytes = region(rollout_.lead_part(), 3, rows_) * 2;
  const bool keep_rows = taken || (keep_rows_ && kept_bytes <= kKeptRowsBytes);  // FRT_TRAIN_LM_DELTA_KEEP_ROWS=0: computed again
  for (int64_t index = 0; index < (taken ? 0 : chunks); ++index) {
    const int64_t first = index * chunk_, R = std::min(chunk_, T - first);
    for (auto& owned : rollout_.parts_) {
      Part& part = *owned;
      Lanes& l = lanes_[static_cast<size_t>(part.index)];
      DeviceScope scope(part.device);
      if (keep_rows && l.gdn_rows.nbytes() != static_cast<size_t>(kept_bytes)) l.gdn_rows = DeviceBuffer(static_cast<size_t>(kept_bytes));
      mark(part, "states", 0);
      const size_t mark_at = arena(part).mark();
      copy_device_to_device(static_cast<char*>(l.states.data()) + static_cast<size_t>(index) * l.state.nbytes(), l.state.data(), l.state.nbytes());
      copy_device_to_device(static_cast<char*>(l.carried.data()) + static_cast<size_t>(index) * l.carry.nbytes(), l.carry.data(), l.carry.nbytes());
      const Rows into = keep_rows ? placed(part, static_cast<uint16_t*>(l.gdn_rows.data()), rows_, first) : Rows{};
      rows_of(part, static_cast<const uint16_t*>(l.h.data()) + first * H, R, static_cast<float*>(l.state.data()), static_cast<uint16_t*>(l.carry.data()),
              keep_rows ? &into : nullptr);
      arena(part).release(mark_at);
      mark(part, "states", 1);
    }
  }
  // the calls from the last. With the overlap (the column form): a call's history phase (the launches that read
  // only its rows and its state before) is queued on the share's side stream a call ahead, so that it runs while
  // the call after it computes its rule phase on the compute stream; it writes the scratch of the call's parity,
  // and rows that are not kept are computed again (on the compute stream, a call ahead) into the buffers of the
  // call's parity. The same launches with the same arguments: the same bits.
  const bool overlap = delta_overlap_ && !plain_delta_;
  auto call_rows = [&](Part& part, int64_t index, bool ring) {
    Lanes& l = lanes_[static_cast<size_t>(part.index)];
    const int64_t first = index * chunk_, R = std::min(chunk_, T - first), C = part.conv_channels(), VH = part.value_heads;
    if (keep_rows) {  // the pass over the calls computed them
      Rows rows = placed(part, static_cast<uint16_t*>(l.gdn_rows.data()), rows_, first);
      rows.a_log = static_cast<const float*>(part.param(layer_name(layer, "linear_attn.A_log")).data.data());
      rows.dt_bias = static_cast<const float*>(part.param(layer_name(layer, "linear_attn.dt_bias")).data.data());
      rows.norm_w = part.w(layer_name(layer, "linear_attn.norm.weight"));
      return rows;
    }
    float* state = floats(part, VH * 128 * 128);
    uint16_t* carry = halves(part, C * (W - 1));
    copy_device_to_device(state, static_cast<const float*>(l.states.data()) + index * VH * 128 * 128, l.state.nbytes());
    copy_device_to_device(carry, static_cast<const uint16_t*>(l.carried.data()) + index * C * (W - 1), l.carry.nbytes());
    const uint16_t* h = static_cast<const uint16_t*>(l.h.data()) + first * H;
    if (!ring) return rows_of(part, h, R, state, carry);
    const Rows into = placed(part, static_cast<uint16_t*>(l.delta_rows[index % 2].data()), chunk_, 0);
    return rows_of(part, h, R, state, carry, &into);
  };
  auto arguments = [&](Part& part, const Rows& rows, int64_t index, int64_t R) {  // a call's arguments of either phase
    const int64_t KH = part.key_heads, VH = part.value_heads, vd = part.value_dim(), C = part.conv_channels(), pitch = C + vd + 2 * VH;
    kernels::GatedDeltaBackward back;
    back.plain = plain_delta_;
    back.history_every = history_every_ > 0 ? history_every_ : delta_staged_ ? 4 : 1;
    back.ahead = rule_ahead_;
    back.staged = delta_staged_;
    back.qkv = rows.mixed;
    back.z = rows.stacked + C;
    back.b = back.z + vd;
    back.a = back.b + VH;
    back.z_pitch = pitch;
    back.gate_pitch = pitch;
    back.a_log = rows.a_log;
    back.dt_bias = rows.dt_bias;
    back.norm_weight = rows.norm_w;
    back.initial = static_cast<const float*>(lanes_[static_cast<size_t>(part.index)].states.data()) + index * VH * 128 * 128;
    back.rows = R;
    back.key_heads = KH;
    back.value_heads = VH;
    back.norm_eps = c.norm_eps;
    return back;
  };
  std::vector<Rows> ahead(rollout_.parts_.size());  // with the overlap: the next call's rows, its history phase queued
  auto queue_history = [&](Part& part, int64_t index) {
    Lanes& l = lanes_[static_cast<size_t>(part.index)];
    const int64_t R = std::min(chunk_, T - index * chunk_);
    const Rows rows = call_rows(part, index, true);
    event_record(l.side_in[index % 2]);  // the rows are computed and the call two later is done with the parity's scratch
    kernels::GatedDeltaBackward back = arguments(part, rows, index, R);
    back.scratch = static_cast<float*>(l.delta_scratch[index % 2].data());
    back.phase = 1;
    void* compute = compute_stream();
    set_compute_stream(l.side);
    stream_wait_event(l.side_in[index % 2]);
    kernels::gated_delta_backward_bf16(back);
    event_record(l.side_out[index % 2]);
    set_compute_stream(compute);
    ahead[static_cast<size_t>(part.index)] = rows;
  };
  if (overlap) {
    for (auto& owned : rollout_.parts_) {
      Part& part = *owned;
      Lanes& l = lanes_[static_cast<size_t>(part.index)];
      DeviceScope scope(part.device);
      const size_t scratch = static_cast<size_t>(kernels::gated_delta_backward_scratch_floats(chunk_, part.key_heads, part.value_heads)) * 4;
      const size_t ring = keep_rows ? 0 : static_cast<size_t>(region(part, 3, chunk_)) * 2;
      for (int k = 0; k < 2; ++k) {
        if (l.delta_scratch[k].nbytes() != scratch) l.delta_scratch[k] = DeviceBuffer(scratch);
        if (l.delta_rows[k].nbytes() != ring) l.delta_rows[k] = ring > 0 ? DeviceBuffer(ring) : DeviceBuffer();
      }
      const size_t mark_at = arena(part).mark();
      queue_history(part, chunks - 1);
      arena(part).release(mark_at);  // (the arena serves the compute stream only: the side stream reads the kept or the parity's buffers)
    }
  }
  // with wide gradients the projections' gradients take a group of calls at a time (their sums over more rows a
  // product: the fp32 gradient read and written once a group, not once a call): the output projection's when the
  // group's first call (its last rows) begins, from the kept rows, or, when the rows are computed again, when its
  // last call is done, from the rule's outputs of its calls gathered (the same product: the same bits whether the
  // layer was taken from its span or not, which hangs on the device's free memory); the input projection's when its
  // last call is done
  const int64_t group_calls = wide_grads_ ? std::max<int64_t>(1, wide_chunk / chunk_) : 1;
  for (auto& owned : rollout_.parts_) {
    Lanes& l = lanes_[static_cast<size_t>(owned->index)];
    const size_t need = static_cast<size_t>(group_calls * chunk_ * (owned->conv_channels() + owned->value_dim() + 2 * owned->value_heads)) * 2,
                 core = static_cast<size_t>(group_calls * chunk_ * owned->value_dim()) * 2;
    DeviceScope scope(owned->device);
    if (group_calls > 1 && l.wide_stacked.nbytes() < need) l.wide_stacked = DeviceBuffer(need);
    if (group_calls > 1 && !keep_rows && l.wide_core.nbytes() < core) l.wide_core = DeviceBuffer(core);
  }
  for (int64_t index = chunks - 1; index >= 0; --index) {
    const int64_t first = index * chunk_, R = std::min(chunk_, T - first);
    const int64_t group = index / group_calls, g0 = group * group_calls * chunk_, g_end = std::min(T, g0 + group_calls * chunk_);
    const bool group_begins = index == std::min(chunks - 1, (group + 1) * group_calls - 1), group_ends = index == group * group_calls;
    for (auto& owned : rollout_.parts_) {
      Part& part = *owned;
      Lanes& l = lanes_[static_cast<size_t>(part.index)];
      const int64_t KH = part.key_heads, VH = part.value_heads, vd = part.value_dim(), C = part.conv_channels(), pitch = C + vd + 2 * VH;
      DeviceScope scope(part.device);
      const size_t mark_at = arena(part).mark();
      Blas& blas = this->blas(part);
      const uint16_t* h = static_cast<const uint16_t*>(l.h.data()) + first * H;
      const uint16_t* gy = static_cast<const uint16_t*>(l.gy.data()) + first * H;
      const float* initial = static_cast<const float*>(l.states.data()) + index * VH * 128 * 128;
      const uint16_t* before = static_cast<const uint16_t*>(l.carried.data()) + index * C * (W - 1);
      mark(part, "recompute", 0);
      Rows rows;
      if (overlap) {
        rows = ahead[static_cast<size_t>(part.index)];
        if (index > 0) queue_history(part, index - 1);
      } else {
        rows = call_rows(part, index, false);
      }
      mark(part, "recompute", 1);
      // the output projection [H, vd]
      mark(part, "out_proj", 0);
      const uint16_t* w_out = part.w(layer_name(layer, "linear_attn.out_proj.weight"));
      if (group_calls > 1 && keep_rows) {
        if (group_begins) {  // the group's rows of the kept output of the rule, before any of them is overwritten below
          const Rows at = placed(part, static_cast<uint16_t*>(l.gdn_rows.data()), rows_, g0);
          weight_grad(blas, static_cast<const uint16_t*>(l.gy.data()) + g0 * H, H, at.core, vd, g_end - g0, grad_buffer(part, layer_name(layer, "linear_attn.out_proj.weight")));
        }
      } else if (group_calls > 1) {  // the call's rows of the rule's output, before the adjoint overwrites them below
        uint16_t* core = static_cast<uint16_t*>(l.wide_core.data());
        copy_device_to_device(core + (first - g0) * vd, rows.core, static_cast<size_t>(R * vd) * 2);
        if (group_ends)
          weight_grad(blas, static_cast<const uint16_t*>(l.gy.data()) + g0 * H, H, core, vd, g_end - g0, grad_buffer(part, layer_name(layer, "linear_attn.out_proj.weight")));
      } else {
        weight_grad(blas, gy, H, rows.core, vd, R, grad_buffer(part, layer_name(layer, "linear_attn.out_proj.weight")));
      }
      uint16_t* d_core = rows.core;
      blas.linear_input_grad(DType::BF16, gy, w_out, d_core, R, vd, H);
      mark(part, "out_proj", 1);
      mark(part, "rule", 0);
      // the rule back through the call's rows (FRT_TRAIN_LM_DELTA_BACKWARD=plain: the plain kernels, the reference)
      kernels::GatedDeltaBackward back = arguments(part, rows, index, R);
      if (back.plain) {
        float* history = floats(part, kernels::gated_delta_history_floats(R, VH));
        kernels::gated_delta_history_bf16(rows.mixed, back.a, back.b, pitch, rows.a_log, rows.dt_bias, initial, history, R, KH, VH);
        back.history = history;
        back.d_q = floats(part, R * VH * 128);
        back.d_k = floats(part, R * VH * 128);
        back.d_v = floats(part, R * vd);
      } else if (overlap) {
        back.scratch = static_cast<float*>(l.delta_scratch[index % 2].data());
        back.phase = 2;
        stream_wait_event(l.side_out[index % 2]);
      } else {
        back.scratch = floats(part, kernels::gated_delta_backward_scratch_floats(R, KH, VH));
      }
      back.adjoint = static_cast<float*>(l.adjoint.data());
      back.d_out = d_core;
      back.d_mixed = floats(part, R * C);
      back.d_z = floats(part, R * vd);
      back.d_b = floats(part, R * VH);
      back.d_a = floats(part, R * VH);
      back.d_norm = floats(part, VH * 128);
      back.d_a_log = floats(part, VH);
      back.d_dt_bias = floats(part, VH);
      kernels::gated_delta_backward_bf16(back);
      float* g_norm = grad_buffer(part, layer_name(layer, "linear_attn.norm.weight"));
      kernels::add_rows_f32(g_norm, back.d_norm, VH, 128);  // the heads' parts in order
      float* g_a_log = grad_buffer(part, layer_name(layer, "linear_attn.A_log"));
      float* g_dt_bias = grad_buffer(part, layer_name(layer, "linear_attn.dt_bias"));
      kernels::add_f32(g_a_log, back.d_a_log, g_a_log, VH);
      kernels::add_f32(g_dt_bias, back.d_dt_bias, g_dt_bias, VH);
      mark(part, "rule", 1);
      mark(part, "conv", 0);
      // the convolution, with the adjoints the call after this one left for the rows it reads
      float* d_conv_in = floats(part, R * C);
      kernels::CausalConvBackward conv;
      conv.x = rows.stacked;
      conv.x_pitch = pitch;
      conv.weight = part.w(layer_name(layer, "linear_attn.conv1d.weight"));
      conv.before = before;
      conv.d_out = back.d_mixed;
      conv.d_after = static_cast<const float*>(l.tail.data());
      conv.d_x = d_conv_in;
      conv.d_weight = grad_buffer(part, layer_name(layer, "linear_attn.conv1d.weight"));
      conv.d_head = static_cast<float*>(l.tail_next.data());
      conv.rows = R;
      conv.channels = C;
      conv.width = W;
      conv.window = conv_window_;
      kernels::causal_conv_silu_backward_bf16(conv);
      std::swap(l.tail, l.tail_next);
      // the stacked projections' adjoint [qkv | z | b | a], rounded to bf16 as their output is
      uint16_t* d_stacked = group_calls > 1 ? static_cast<uint16_t*>(l.wide_stacked.data()) + (first - g0) * pitch : halves(part, R * pitch);
      kernels::cast_f32_to_bf16_rows(d_conv_in, C, d_stacked, pitch, R, C);
      kernels::cast_f32_to_bf16_rows(back.d_z, vd, d_stacked + C, pitch, R, vd);
      kernels::cast_f32_to_bf16_rows(back.d_b, VH, d_stacked + C + vd, pitch, R, VH);
      kernels::cast_f32_to_bf16_rows(back.d_a, VH, d_stacked + C + vd + VH, pitch, R, VH);
      mark(part, "conv", 1);
      mark(part, "in_proj", 0);
      if (group_calls == 1) {
        weight_grad(blas, d_stacked, pitch, h, H, R, grad_buffer(part, layer_name(layer, "linear_attn.in_proj")));
      } else if (group_ends) {
        weight_grad(blas, static_cast<const uint16_t*>(l.wide_stacked.data()), pitch, static_cast<const uint16_t*>(l.h.data()) + g0 * H, H, g_end - g0,
                    grad_buffer(part, layer_name(layer, "linear_attn.in_proj")));
      }
      input_grad(blas, d_stacked, part.w(layer_name(layer, "linear_attn.in_proj")), static_cast<float*>(l.dh.data()) + first * H, R, H, pitch, false);
      mark(part, "in_proj", 1);
      arena(part).release(mark_at);
    }
  }
  if (taken) {  // the taken arrays to the spares: the next span's copies queue behind the calls that read them
    swap_taken();
    for (auto& owned : rollout_.parts_) {
      Lanes& l = lanes_[static_cast<size_t>(owned->index)];
      l.spare.push_back(std::move(l.taken.at(layer)));
      l.taken.erase(layer);
    }
  }
  {
    Part& lead = rollout_.lead_part();
    DeviceScope scope(lead.device);
    mark(lead, "halves", 0);
    end_half(norm, x_in, g_mid, g_in);
    mark(lead, "halves", 1);
    if (report_) {  // the parts' times on the first device, summed by part
      synchronize_device(lead.device);
      for (auto& [name, ev] : marks) {
        report_parts_[name] += event_elapsed_ms(ev[0], ev[1]) / 1000.0;
        event_destroy(ev[0]);
        event_destroy(ev[1]);
      }
    }
  }
}

// ---- the token embeddings and the whole --------------------------------------------------------------------------

void Update::embeddings() {
  const Config& c = rollout_.config();
  const int64_t T = rows_;
  // the rows by token, a token's rows in row order
  std::vector<int64_t> order;
  for (int64_t r = 0; r < T; ++r)
    if (ids_[static_cast<size_t>(r)] >= 0) order.push_back(r);
  std::stable_sort(order.begin(), order.end(), [&](int64_t a, int64_t b) { return ids_[static_cast<size_t>(a)] < ids_[static_cast<size_t>(b)]; });
  std::vector<int64_t> unique, offsets;
  for (size_t i = 0; i < order.size(); ++i) {
    const int64_t token = ids_[static_cast<size_t>(order[i])];
    if (unique.empty() || unique.back() != token) {
      unique.push_back(token);
      offsets.push_back(static_cast<int64_t>(i));
    }
  }
  embed_rows_ = unique;
  if (unique.empty()) return;
  offsets.push_back(static_cast<int64_t>(order.size()));
  const int64_t count = static_cast<int64_t>(unique.size());
  Part& lead = rollout_.lead_part();
  reserve(lead, static_cast<int64_t>(order.size() + unique.size() + offsets.size() + 1) * 8 + (int64_t{1} << 20));
  DeviceScope scope(lead.device);
  const size_t mark = arena(lead).mark();
  auto put = [&](const std::vector<int64_t>& v) {
    int64_t* d = static_cast<int64_t*>(arena(lead).alloc(v.size() * 8));
    copy_host_to_device(d, v.data(), v.size() * 8);
    return d;
  };
  const int64_t* unique_d = put(unique);
  const int64_t* offsets_d = put(offsets);
  const int64_t* order_d = put(order);
  const int64_t* count_d = put({count});
  kernels::embedding_backward_accumulate_f32(static_cast<const float*>(adjoint_.data()), unique_d, offsets_d, order_d, grad_buffer(lead, "embed_tokens.weight"), count_d, count,
                                             c.hidden);
  cuda_synchronize();
  arena(lead).release(mark);
}

// The gradients `wanted` takes: their squares counted, and without keep handed over and their memory put back in
// the pool. A gradient's sum of squares is the sum of its slices' (2^20 elements, one block a slice, each in fp64),
// added on the host in order; the gradients' of a group by share then name (fold_squares, at the end of the
// backward: no wait for the device here): the same bits whatever the launch's shape and the settles a group took.
// With the handover on a stream of its own the copies wait there for the compute stream's work so far, and the
// buffers' next users on the compute stream for the copies (take_buffer).
void Update::settle(const std::function<bool(const std::string&)>& wanted, int64_t group) {
  constexpr int64_t kSlice = int64_t{1} << 20;
  release_later();
  for (auto& owned : rollout_.parts_) {
    Part& part = *owned;
    const size_t p = static_cast<size_t>(part.index);
    auto& grads = grads_[p];
    std::vector<std::string> names;
    for (const auto& [name, buffer] : grads)
      if (wanted(name)) names.push_back(name);
    if (names.empty()) continue;
    std::sort(names.begin(), names.end());
    DeviceScope scope(part.device);
    auto& slots = sum_slots_[p];
    if (slots.empty()) {  // every parameter's tasks, once (by name: the same places whatever the order of the settles)
      std::vector<std::string> all;
      for (const auto& [name, param] : part.params) all.push_back(name);
      std::sort(all.begin(), all.end());
      std::vector<int64_t> begin, end;
      for (const std::string& name : all) {
        const int64_t n = numel(part.params.at(name).shape);
        SumSlot& slot = slots[name];
        slot.first = static_cast<int64_t>(begin.size());
        for (int64_t at = 0; at < n; at += kSlice) {
          begin.push_back(at);
          end.push_back(std::min(n, at + kSlice));
        }
        slot.count = static_cast<int64_t>(begin.size()) - slot.first;
      }
      const int64_t tasks = static_cast<int64_t>(begin.size());
      begin.insert(begin.end(), end.begin(), end.end());
      sum_ranges_[p] = DeviceBuffer(static_cast<size_t>(std::max<int64_t>(tasks, 1)) * 16);
      copy_host_to_device(sum_ranges_[p].data(), begin.data(), begin.size() * 8);
      sums_[p] = DeviceBuffer(static_cast<size_t>(std::max<int64_t>(tasks, 1)) * 8);
      sum_tasks_[p] = tasks;
    }
    const int64_t* begin_d = static_cast<const int64_t*>(sum_ranges_[p].data());
    const int64_t* end_d = begin_d + sum_tasks_[p];
    double* sums = static_cast<double*>(sums_[p].data());
    for (const std::string& name : names) {
      const SumSlot& slot = slots.at(name);
      if (static_cast<int64_t>(grads.at(name).nbytes() / 4) != numel(part.params.at(name).shape)) throw std::runtime_error("update: a gradient of another size than " + name);
      kernels::range_sum_squares_f32(static_cast<const float*>(grads.at(name).data()), begin_d + slot.first, end_d + slot.first, sums + slot.first, slot.count);
      settled_.push_back(Settled{group, part.index, name});
    }
    // FRT_TRAIN_LM_DUMP_GRADS=<dir> (a diagnosis): a layer's settled gradients, of the layers
    // FRT_TRAIN_LM_DUMP_GRADS_LAYERS lists (comma separated; unset: every layer), the share's slices fp32 in
    // <dir>/<share>.<name>.f32
    if (const char* grads_dir = std::getenv("FRT_TRAIN_LM_DUMP_GRADS"); grads_dir != nullptr && group >= 0) {
      const char* listed = std::getenv("FRT_TRAIN_LM_DUMP_GRADS_LAYERS");
      bool dumped = listed == nullptr;
      for (const char* at = listed; at != nullptr && *at != '\0' && !dumped;) {
        char* end = nullptr;
        const long layer = std::strtol(at, &end, 10);
        if (end == at) break;
        dumped = group == layer;
        at = *end == ',' ? end + 1 : end;
      }
      if (dumped) {
        cuda_synchronize();
        for (const std::string& name : names) {
          DeviceBuffer& buffer = grads.at(name);
          std::vector<float> host(buffer.nbytes() / 4);
          copy_device_to_host(host.data(), buffer.data(), buffer.nbytes());
          const std::string path = std::string(grads_dir) + "/" + std::to_string(part.index) + "." + name + ".f32";
          FILE* f = std::fopen(path.c_str(), "wb");
          if (f == nullptr || std::fwrite(host.data(), 4, host.size(), f) != host.size()) throw std::runtime_error("update: writing " + path);
          std::fclose(f);
        }
      }
    }
    if (keep) continue;
    const bool side = handover_side_ && taken != nullptr;
    if (side) {  // the copies on the share's stream for them, behind what the compute stream has queued so far
      if (handover_streams_[p] == nullptr) {
        handover_streams_[p] = stream_create_nonblocking();
        handover_ready_[p] = event_create();
      }
      event_record(handover_ready_[p]);
    }
    for (const std::string& name : names) {
      auto it = grads.find(name);
      void* copied = nullptr;
      if (name == "embed_tokens.weight" && taken_rows && !embed_rows_.empty()) {  // its tokens' rows gathered: the others are zero
        const int64_t width = rollout_.config().hidden, n = static_cast<int64_t>(embed_rows_.size());
        DeviceBuffer ids(static_cast<size_t>(n) * 8), gathered(static_cast<size_t>(n * width) * 4);
        copy_host_to_device(ids.data(), embed_rows_.data(), static_cast<size_t>(n) * 8);
        kernels::embedding_gather_f32(static_cast<const float*>(it->second.data()), static_cast<const int64_t*>(ids.data()), static_cast<float*>(gathered.data()), n,
                                      width);
        taken_rows(part.index, name, static_cast<const float*>(gathered.data()), width, embed_rows_);  // (complete on return)
      } else if (side) {
        void* const compute = compute_stream();
        set_compute_stream(handover_streams_[p]);
        try {
          stream_wait_event(handover_ready_[p]);
          taken(part.index, name, static_cast<const float*>(it->second.data()), static_cast<int64_t>(it->second.nbytes() / 4));
          auto& events = copied_events_[p];
          if (events.empty()) {
            copied = event_create();
          } else {
            copied = events.back();
            events.pop_back();
          }
          event_record(copied);
        } catch (...) {
          set_compute_stream(compute);
          throw;
        }
        set_compute_stream(compute);
      } else if (taken) {
        taken(part.index, name, static_cast<const float*>(it->second.data()), static_cast<int64_t>(it->second.nbytes() / 4));
      }
      // (the head's and the embeddings' are of sizes of their own, asked for once a trajectory: freed, not kept in
      // the pool, where they would hold the device's memory through the next trajectory's spans; with their copies
      // on their way, at the next settle)
      Pooled pooled{std::move(it->second), copied};
      grads.erase(it);
      if (name != "lm_head.weight" && name != "embed_tokens.weight") {
        pool_[p].emplace(pooled.buffer.nbytes(), std::move(pooled));
      } else if (copied != nullptr) {
        later_[p].push_back(std::move(pooled));
      }
    }
  }
  if (!keep && settled_group) settled_group();
}

void Update::release_later() {
  for (auto& owned : rollout_.parts_) {
    const size_t p = static_cast<size_t>(owned->index);
    if (later_[p].empty()) continue;
    DeviceScope scope(owned->device);
    for (Pooled& pooled : later_[p]) {
      event_synchronize(pooled.copied);
      copied_events_[p].push_back(pooled.copied);
      pooled.buffer.reset();
    }
    later_[p].clear();
  }
}

void Update::fold_squares() {
  std::vector<std::vector<double>> host(rollout_.parts_.size());
  for (auto& owned : rollout_.parts_) {
    const size_t p = static_cast<size_t>(owned->index);
    if (sum_tasks_[p] == 0) continue;
    DeviceScope scope(owned->device);
    host[p].resize(static_cast<size_t>(sum_tasks_[p]));
    copy_device_to_host(host[p].data(), sums_[p].data(), host[p].size() * 8);  // waits for the sums
  }
  // a group's (consecutive) by share then name, as one settle of the whole group adds them
  for (size_t at = 0; at < settled_.size();) {
    size_t end = at + 1;
    while (end < settled_.size() && settled_[end].group == settled_[at].group) ++end;
    std::stable_sort(settled_.begin() + static_cast<std::ptrdiff_t>(at), settled_.begin() + static_cast<std::ptrdiff_t>(end),
                     [](const Settled& x, const Settled& y) { return x.share != y.share ? x.share < y.share : x.name < y.name; });
    for (size_t k = at; k < end; ++k) {
      const Settled& r = settled_[k];
      const SumSlot& slot = sum_slots_[static_cast<size_t>(r.share)].at(r.name);
      double sum = 0.0;
      for (int64_t t = slot.first; t < slot.first + slot.count; ++t) sum += host[static_cast<size_t>(r.share)][static_cast<size_t>(t)];
      squares_ += sum;
    }
    at = end;
  }
  settled_.clear();
}

void Update::backward(const std::vector<float>& dense, const std::vector<int32_t>& rows, const std::vector<int64_t>& tokens, const std::vector<float>& values) {
  // FRT_TRAIN_LM_UPDATE_REPORT=1: where the backward's time goes, by kind of piece (every piece ends synchronized)
  const bool report = std::getenv("FRT_TRAIN_LM_UPDATE_REPORT") != nullptr;
  report_ = report;
  report_parts_.clear();
  std::map<std::string, double> seconds;
  // (with the report on, every piece ends with the devices synchronized: a piece's time is its devices', at the
  // cost of the overlap of one piece's end with the next one's start)
  // and each device's least free memory after a piece (what the pieces keep: the arrays they free are not seen)
  std::vector<size_t> least(rollout_.parts_.size(), SIZE_MAX);
  auto timed = [&](const char* kind, const std::function<void()>& piece) {
    const auto t0 = std::chrono::steady_clock::now();
    piece();
    if (report) rollout_.sync();
    seconds[kind] += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (report)
      for (auto& owned : rollout_.parts_) {
        DeviceScope scope(owned->device);
        least[static_cast<size_t>(owned->index)] = std::min(least[static_cast<size_t>(owned->index)], cuda_free_bytes());
      }
  };
  const Config& c = rollout_.config();
  const int64_t L = c.layers, k = stride_ == 0 ? L : stride_, spans = (L + k - 1) / k;
  // FRT_TRAIN_LM_DUMP_ADJOINT=<dir> (a diagnosis): the stream's adjoint at every boundary as the backward reaches it,
  // fp32 [rows, hidden] in <dir>/adjoint_<boundary>.f32 (0: the embeddings' rows, 1 + 2 l: layer l's middle, 2 + 2 l:
  // its output; 2 L the final norm's input)
  const char* dump_dir = std::getenv("FRT_TRAIN_LM_DUMP_ADJOINT");
  auto dump = [&](int64_t boundary) {
    if (dump_dir == nullptr) return;
    DeviceScope scope(rollout_.lead_part().device);
    cuda_synchronize();
    std::vector<float> host(adjoint_.nbytes() / 4);
    copy_device_to_host(host.data(), adjoint_.data(), adjoint_.nbytes());
    const std::string path = std::string(dump_dir) + "/adjoint_" + std::to_string(boundary) + ".f32";
    FILE* f = std::fopen(path.c_str(), "wb");
    if (f == nullptr || std::fwrite(host.data(), 4, host.size(), f) != host.size()) throw std::runtime_error("update: writing " + path);
    std::fclose(f);
  };
  // FRT_TRAIN_LM_INJECT_ADJOINT=<dir> (with the dump, a diagnosis): before each half's backward, the stream's adjoint
  // at its output (the layer's output, the layer's middle) replaced by <dir>/adjoint_<boundary>.f32 when there is one
  // (a host's): each dump is then that half's backward of that adjoint, its own error apart from the layers' above
  const char* inject_dir = std::getenv("FRT_TRAIN_LM_INJECT_ADJOINT");
  auto inject = [&](int64_t boundary) {
    if (inject_dir == nullptr) return;
    const std::string path = std::string(inject_dir) + "/adjoint_" + std::to_string(boundary) + ".f32";
    FILE* f = std::fopen(path.c_str(), "rb");
    if (f == nullptr) return;
    std::vector<float> host(adjoint_.nbytes() / 4);
    const size_t got = std::fread(host.data(), 4, host.size(), f);
    std::fclose(f);
    if (got != host.size()) throw std::runtime_error("update: " + path + " is not the trajectory's adjoint");
    DeviceScope scope(rollout_.lead_part().device);
    cuda_synchronize();
    copy_host_to_device(adjoint_.data(), host.data(), adjoint_.nbytes());
  };
  take_wanted_ = take_layers_ = take_need_ = 0;
  take_budget_ = -1;
  settled_.clear();
  handover_waits_ = 0;
  // the settles' groups (a layer's: its index) and whether a layer's MLP half is settled on its own
  constexpr int64_t kGroupHead = -1, kGroupNorm = -2, kGroupEmbeddings = -3;
  const bool split = handover_side_ && !keep && taken != nullptr;
  // the head's gradients made before the first span takes its layers' arrays (which leave the margin alone free);
  // they are freed when settled (see settle)
  for (auto& owned : rollout_.parts_) {
    DeviceScope scope(owned->device);
    grad_buffer(*owned, "lm_head.weight");
  }
  for (int64_t s = spans - 1; s >= 0; --s) {
    const int64_t first = s * k, last = std::min(L, first + k);
    timed("span", [&] { span(first, last); });
    if (last == L) {
      timed("head", [&] { head(dense, rows, tokens, values); });
      dump(2 * L);
      timed("settle", [&] {
        settle("lm_head.weight", kGroupHead);
        settle("norm.weight", kGroupNorm);
      });
    }
    for (int64_t layer = last - 1; layer >= first; --layer) {
      inject(2 * layer + 2);
      timed("mlp", [&] { mlp(layer); });
      const std::string mlp_part = layer_name(layer, "mlp."), mlp_norm = layer_name(layer, "post_attention_layernorm.weight");
      auto in_mlp = [&](const std::string& name) { return name.rfind(mlp_part, 0) == 0 || name == mlp_norm; };
      if (split) timed("settle", [&] { settle(in_mlp, layer); });  // (its copies beside the mixer's work)
      dump(1 + 2 * layer);
      inject(1 + 2 * layer);
      timed(c.full_attention[static_cast<size_t>(layer)] ? "attention" : "delta", [&] { mixer(layer); });
      dump(2 * layer);
      const std::string prefix = layer_name(layer, "");
      timed("settle", [&] { settle([&](const std::string& name) { return name.rfind(prefix, 0) == 0 && !(split && in_mlp(name)); }, layer); });
    }
  }
  // (before the embeddings' gradient is made: its memory)
  if (stride_ != 0) {  // the span's boundaries are of no more use
    DeviceScope scope(rollout_.lead_part().device);
    for (DeviceBuffer& b : tape_) b.reset();
    tape_spare_.clear();
    span_first_ = span_last_ = -1;
  }
  for (auto& owned : rollout_.parts_) {  // nor the Gated DeltaNet layers' taken arrays (the next trajectory's forward has their memory)
    DeviceScope scope(owned->device);
    Lanes& l = lanes_[static_cast<size_t>(owned->index)];
    l.taken.clear();
    l.spare.clear();
  }
  timed("embeddings", [&] {
    embeddings();
    settle("embed_tokens.weight", kGroupEmbeddings);
  });
  release_later();
  fold_squares();
  if (memory_file_.get() != nullptr) {  // the trajectory's kept boundaries in host memory: done with them
    if (prefetch_.joinable()) prefetch_.join();
    prefetched_ = held_in_ = -1;
    memory_file_.reset();
  }
  if (report) {
    double total = 0.0;
    for (const auto& [kind, sec] : seconds) total += sec;
    std::fprintf(stderr, "update backward: %lld rows, stride %lld, %.2f s:", static_cast<long long>(rows_), static_cast<long long>(stride_), total);
    for (const auto& [kind, sec] : seconds) std::fprintf(stderr, " %s %.2f", kind.c_str(), sec);
    if (!report_parts_.empty()) {  // inside the Gated DeltaNet halves, the first share's device's time by part
      std::fprintf(stderr, " | the halves' parts on the first device:");
      for (const auto& [kind, sec] : report_parts_) std::fprintf(stderr, " %s %.2f", kind.c_str(), sec);
    }
    std::fprintf(stderr, " | the forward's calls of %lld rows", static_cast<long long>(forward_call_rows_));
    if (forward_row_bytes_ > 0) std::fprintf(stderr, " (an arena of %.3f MB a row, measured)", static_cast<double>(forward_row_bytes_) / 1e6);
    std::fprintf(stderr, " | the least free memory a share's device:");
    for (const size_t bytes : least) std::fprintf(stderr, " %.2f", static_cast<double>(bytes) / (1 << 30));
    std::fprintf(stderr, " GiB");
    if (handover_side_ && taken != nullptr && !keep)
      std::fprintf(stderr, " | buffers taken again before their handover's copies were over: %lld", static_cast<long long>(handover_waits_));
    if (take_wanted_ > 0)
      std::fprintf(stderr, " | Gated DeltaNet layers taken from their spans: %lld of %lld (the least budget %.2f GiB, a layer %.2f GiB)",
                   static_cast<long long>(take_layers_), static_cast<long long>(take_wanted_), static_cast<double>(take_budget_) / (1 << 30),
                   static_cast<double>(take_need_) / (1 << 30));
    std::fprintf(stderr, "\n");
  }
}

}  // namespace flashrt_train::qwen3_5
