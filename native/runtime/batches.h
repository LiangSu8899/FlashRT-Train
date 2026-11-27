// A set of pre-processed batches on disk and its reader: what the framework-free runtime trains from.
//
// The runtime owns no data pipeline. A host prepares batches the way it prepares them for its own trainer (decoding,
// augmentation, tokenization, the noise and the times of its objective) and writes them once; the runtime reads them
// back in order. A set is a directory:
//
//   batches.json   {"format": "flashrt_train.batches/1", "batches": N, "batch": B, "cameras": C, "height": H,
//                   "width": W, "text_tokens": T, "horizon": S, "action_dim": A, "images": "u8" | "bf16"}
//   images.bin     per batch [C, B, H, W, 3] uint8 (the engine maps the pixels, frt_images_to_model), or
//                  [C, B, 3, H, W] bf16 in [-1, 1] (what the step takes as it is: a host that augments on its side)
//   tokens.bin     per batch [B, T] int64          masks.bin   per batch [B, T] uint8, 1 = a valid token
//   actions.bin    per batch [B, S, A] fp32        noise.bin   per batch [B, S, A] fp32
//   time.bin       per batch [B] fp32
//   image_masks.bin (optional) per batch [B, C] uint8, 1 = the camera is present
//
// every file the batches back to back. flashrt_train/batches.py writes and reads the same layout.
#pragma once

#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace flashrt_train {
namespace runtime {

struct BatchSet {
  std::string directory;
  int64_t batches = 0, batch = 0, cameras = 0, height = 0, width = 0, text_tokens = 0, horizon = 0, action_dim = 0;
  bool images_u8 = true, has_image_masks = false;

  static BatchSet open(const std::string& directory);
  size_t image_bytes() const;  // one batch's images, all cameras
  size_t camera_bytes() const { return image_bytes() / static_cast<size_t>(cameras); }
  size_t token_bytes() const { return static_cast<size_t>(batch * text_tokens) * sizeof(int64_t); }
  size_t mask_bytes() const { return static_cast<size_t>(batch * text_tokens); }
  size_t action_bytes() const { return static_cast<size_t>(batch * horizon * action_dim) * sizeof(float); }
  size_t time_bytes() const { return static_cast<size_t>(batch) * sizeof(float); }
  size_t camera_mask_bytes() const { return static_cast<size_t>(batch * cameras); }
};

// One batch in host memory. The buffers are page-locked (frt_host_alloc): the copies to the device do not stall it.
struct Batch {
  uint8_t* images = nullptr;
  int64_t* tokens = nullptr;
  uint8_t* masks = nullptr;
  float* actions = nullptr;
  float* noise = nullptr;
  float* time = nullptr;
  uint8_t* image_masks = nullptr;  // null without the file
  int64_t index = -1;
};

// Reads the set's batches in order from `first`, wrapping at the end, one batch ahead of the caller: a thread fills
// the buffer the caller is not reading while the step runs.
class BatchReader {
 public:
  BatchReader(const BatchSet& set, int64_t first);
  ~BatchReader();
  BatchReader(const BatchReader&) = delete;
  BatchReader& operator=(const BatchReader&) = delete;

  // The next batch; valid until the next call.
  const Batch& next();

 private:
  void allocate(Batch& b);
  void release(Batch& b);
  void fill(Batch& b, int64_t index);
  void run();

  BatchSet set_;
  std::vector<FILE*> files_;  // images, tokens, masks, actions, noise, time, image_masks
  Batch slots_[2];
  int ready_ = -1;        // the slot the thread has filled and the caller has not taken
  int reading_ = -1;      // the slot the caller holds
  int64_t next_index_ = 0;
  bool stop_ = false;
  std::string error_;
  std::mutex mutex_;
  std::condition_variable filled_, taken_;
  std::thread thread_;
};

}  // namespace runtime
}  // namespace flashrt_train
