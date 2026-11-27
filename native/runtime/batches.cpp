#include "runtime/batches.h"

#include <stdexcept>

#include "api/flashrt_train.h"
#include "runtime/json.h"

namespace flashrt_train {
namespace runtime {

namespace {
const char* const kFormat = "flashrt_train.batches/1";
const char* const kFiles[] = {"images.bin", "tokens.bin", "masks.bin", "actions.bin", "noise.bin", "time.bin", "image_masks.bin"};

void* pinned(size_t nbytes) {
  void* p = nullptr;
  if (frt_host_alloc(nbytes, &p) != 0) throw std::runtime_error(std::string("page-locked memory: ") + frt_last_error());
  return p;
}

void read_at(FILE* f, const std::string& name, int64_t record, size_t nbytes, void* dst) {
  if (fseeko(f, static_cast<off_t>(record) * static_cast<off_t>(nbytes), SEEK_SET) != 0 || std::fread(dst, 1, nbytes, f) != nbytes) {
    throw std::runtime_error("batch " + std::to_string(record) + ": " + name + " is short");
  }
}
}  // namespace

size_t BatchSet::image_bytes() const {
  const size_t pixels = static_cast<size_t>(cameras * batch * height * width * 3);
  return images_u8 ? pixels : pixels * 2;
}

BatchSet BatchSet::open(const std::string& directory) {
  const Json meta = Json::read_file(directory + "/batches.json");
  if (meta.at("format").as_string() != kFormat) throw std::runtime_error(directory + ": not a batch set of format " + kFormat);
  BatchSet s;
  s.directory = directory;
  s.batches = meta.at("batches").as_int();
  s.batch = meta.at("batch").as_int();
  s.cameras = meta.at("cameras").as_int();
  s.height = meta.at("height").as_int();
  s.width = meta.at("width").as_int();
  s.text_tokens = meta.at("text_tokens").as_int();
  s.horizon = meta.at("horizon").as_int();
  s.action_dim = meta.at("action_dim").as_int();
  const std::string images = meta.at("images").as_string();
  if (images != "u8" && images != "bf16") throw std::runtime_error(directory + ": images are u8 or bf16");
  s.images_u8 = images == "u8";
  if (s.batches <= 0 || s.batch <= 0 || s.cameras <= 0 || s.cameras > 3 || s.height <= 0 || s.width <= 0 || s.text_tokens <= 0 || s.horizon <= 0 ||
      s.action_dim <= 0) {
    throw std::runtime_error(directory + ": a batch set's sizes must be positive (and at most three cameras)");
  }
  if (FILE* f = std::fopen((directory + "/" + kFiles[6]).c_str(), "rb")) {
    s.has_image_masks = true;
    std::fclose(f);
  }
  return s;
}

BatchReader::BatchReader(const BatchSet& set, int64_t first) : set_(set), next_index_(((first % set.batches) + set.batches) % set.batches) {
  for (int i = 0; i < 7; ++i) {
    if (i == 6 && !set_.has_image_masks) {
      files_.push_back(nullptr);
      continue;
    }
    FILE* f = std::fopen((set_.directory + "/" + kFiles[i]).c_str(), "rb");
    if (!f) throw std::runtime_error("cannot read " + set_.directory + "/" + kFiles[i]);
    files_.push_back(f);
  }
  allocate(slots_[0]);
  allocate(slots_[1]);
  thread_ = std::thread([this] { run(); });
}

BatchReader::~BatchReader() {
  {
    std::lock_guard<std::mutex> lock(mutex_);
    stop_ = true;
  }
  taken_.notify_all();
  if (thread_.joinable()) thread_.join();
  release(slots_[0]);
  release(slots_[1]);
  for (FILE* f : files_)
    if (f) std::fclose(f);
}

void BatchReader::allocate(Batch& b) {
  b.images = static_cast<uint8_t*>(pinned(set_.image_bytes()));
  b.tokens = static_cast<int64_t*>(pinned(set_.token_bytes()));
  b.masks = static_cast<uint8_t*>(pinned(set_.mask_bytes()));
  b.actions = static_cast<float*>(pinned(set_.action_bytes()));
  b.noise = static_cast<float*>(pinned(set_.action_bytes()));
  b.time = static_cast<float*>(pinned(set_.time_bytes()));
  if (set_.has_image_masks) b.image_masks = static_cast<uint8_t*>(pinned(set_.camera_mask_bytes()));
}

void BatchReader::release(Batch& b) {
  for (void* p : {static_cast<void*>(b.images), static_cast<void*>(b.tokens), static_cast<void*>(b.masks), static_cast<void*>(b.actions),
                  static_cast<void*>(b.noise), static_cast<void*>(b.time), static_cast<void*>(b.image_masks)}) {
    frt_host_free(p);
  }
  b = Batch{};
}

void BatchReader::fill(Batch& b, int64_t index) {
  read_at(files_[0], kFiles[0], index, set_.image_bytes(), b.images);
  read_at(files_[1], kFiles[1], index, set_.token_bytes(), b.tokens);
  read_at(files_[2], kFiles[2], index, set_.mask_bytes(), b.masks);
  read_at(files_[3], kFiles[3], index, set_.action_bytes(), b.actions);
  read_at(files_[4], kFiles[4], index, set_.action_bytes(), b.noise);
  read_at(files_[5], kFiles[5], index, set_.time_bytes(), b.time);
  if (set_.has_image_masks) read_at(files_[6], kFiles[6], index, set_.camera_mask_bytes(), b.image_masks);
  b.index = index;
}

void BatchReader::run() {
  for (;;) {
    int slot;
    int64_t index;
    {
      std::unique_lock<std::mutex> lock(mutex_);
      taken_.wait(lock, [this] { return stop_ || ready_ < 0; });  // one batch ahead: wait until the last one was taken
      if (stop_) return;
      slot = reading_ == 0 ? 1 : 0;
      index = next_index_;
      next_index_ = (next_index_ + 1) % set_.batches;
    }
    std::string error;
    try {
      fill(slots_[slot], index);
    } catch (const std::exception& e) {
      error = e.what();
    }
    {
      std::lock_guard<std::mutex> lock(mutex_);
      ready_ = slot;
      error_ = error;
    }
    filled_.notify_all();
    if (!error.empty()) return;
  }
}

const Batch& BatchReader::next() {
  std::unique_lock<std::mutex> lock(mutex_);
  filled_.wait(lock, [this] { return ready_ >= 0; });
  if (!error_.empty()) throw std::runtime_error(error_);
  reading_ = ready_;
  ready_ = -1;
  lock.unlock();
  taken_.notify_all();
  return slots_[reading_];
}

}  // namespace runtime
}  // namespace flashrt_train
