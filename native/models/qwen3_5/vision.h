#pragma once

#include <atomic>
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "core/arena.h"
#include "core/blas.h"
#include "core/cuda_buffer.h"
#include "models/qwen3_5/config.h"

// The Qwen3.5 family's image tower: an image's patches to the rows the decoder takes in place of its image tokens'
// embeddings (frt_lm_rows.embeds).
//
// Arithmetic: fp32 throughout, as the family's hosts keep the tower (out of autocast, fp32 weights): fp32 products
// with fp32 accumulation, norms and the softmax in a fixed order. An image's rows depend on the image alone: the
// products run one algorithm whatever the number of images of a call (Blas's width invariance, pinned at one image),
// and every other kernel computes a row from that row or an image from that image.
//
// Layout (the family's processor): an image of h x w patches arrives as rows [h * w, channels * temporal * patch *
// patch] with the patches of every merge x merge block together, blocks in raster order; the tower keeps that order,
// so the merger joins consecutive rows.
namespace flashrt_train::qwen3_5 {

class Vision {
 public:
  // dir: config.json (vision_config) and model*.safetensors (model.visual.*, fp32). The tower lives on `device`.
  Vision(const std::string& dir, int device);
  ~Vision();
  Vision(const Vision&) = delete;
  Vision& operator=(const Vision&) = delete;

  const VisionConfig& config() const { return config_; }
  int device() const { return device_; }
  // Helpers: towers of the same parameters on other devices (or this one; they are read from the directory again and
  // take this tower's parameters whenever those have changed) that share encode()'s images and backward()'s groups
  // with this one, a thread each. The bits do not change: an image's rows are the image's alone, and a backward's
  // groups of images are the ones made without helpers, a helper's group's gradients computed by themselves and added
  // to this tower's in the groups' order (what a group does to them on one device is that sum: each product, sum of
  // rows or of images over the group first, then the add).
  void set_helpers(const std::vector<int>& devices);
  // Rows an image of h x w patches gives the decoder.
  int64_t tokens(int64_t h, int64_t w) const { return h * w / (config_.merge * config_.merge); }

  // `images` single-frame images: grid [images][3] = (1, h, w) in patches (h and w multiples of merge), pixels fp32
  // [sum of h * w, patch_inputs] image after image; out fp32 [sum of tokens(h, w), out_hidden], on the host.
  void encode(const float* pixels, const int64_t* grid, int64_t images, float* out);

  // The backward of encode() for the same images: d_out [sum of tokens(h, w), out_hidden] fp32 on the host, the
  // adjoint of what encode gave; every parameter's gradient (fp32, on the tower's device) added to. The forward is
  // computed again with encode's kernels and products (the same bits), a few images at a time with the input of every
  // block kept, and each block's inside again in its backward; the backward's products run a Blas of their own
  // (fp32, not pinned: a gradient needs no rows invariance). The position table's gradient goes back through the
  // grid's bilinear weights; the images of a call are summed in order first.
  void backward(const float* pixels, const int64_t* grid, int64_t images, const float* d_out);
  // The work of either call is queued on a stream of the tower's own, a block at a time (the host waits for each): a
  // decoder on the same device, run by another thread, waits for a block at most where it synchronizes the device.
  void zero_grads();
  // A parameter's gradient (null: none since the last zero_grads), on the device.
  const float* grad(const std::string& name) const;
  // The parameters by the checkpoint's names without the model.visual. prefix (pos_embed.weight among them), with
  // their element counts, in name order.
  std::vector<std::pair<std::string, int64_t>> parameters() const;
  // A parameter's elements [first, first + n) from host values (an optimizer's step); the tables made from the
  // position table are made again when it changes.
  void set_parameter(const std::string& name, const float* host, int64_t first, int64_t n);
  std::vector<float> parameter_host(const std::string& name) const;
  // Every parameter from `from`, a tower of the same checkpoint on another device (or this one), over the link: the
  // weights another tower's optimizer step wrote. Complete on return.
  void copy_parameters_from(const Vision& from);

  // Tests: when set, every stage's output of the calls that follow is read back and appended, image after image:
  // [0] the patch embedding (before the position table), [1 + i] block i, on the host.
  std::vector<std::vector<float>>* taps = nullptr;

 private:
  struct Tables {  // of a grid: the position table interpolated to it and the rotary tables, in the tower's row order
    DeviceBuffer position, cos, sin;
    DeviceBuffer interpolation;  // [h * w, positions]: every row's bilinear weights (the position table's backward)
  };
  struct Group {  // consecutive images of one size that a call computes together
    int64_t images, h, w;
    const float* pixels;
    const float* d_out;
  };
  // The calling thread's work on this tower: its device the current one, its stream the compute stream.
  class Work {
   public:
    explicit Work(Vision& tower);
    ~Work();

   private:
    DeviceScope scope_;
    void* before_;
  };
  void settle();                // the host waits for the tower's stream
  void parameters_settled();    // what set_parameter queued on other streams is over
  void check_grid(const int64_t* grid, int64_t images) const;
  void encode_here(const float* pixels, const int64_t* grid, int64_t images, float* out);
  // a group's gradients alone, into group_grads_ (zeroed first); complete on return
  void backward_alone(const Group& g);
  // a helper's group_grads_ added to this tower's gradients, on this tower's device; complete on return
  void add_group_of(Vision& from);
  void ready_helpers();         // the helpers hold this tower's parameters
  const Tables& tables(int64_t h, int64_t w);
  const float* param(const std::string& name) const;
  float* floats(int64_t n) { return static_cast<float*>(arena_->alloc(static_cast<size_t>(n) * sizeof(float))); }
  void tap(size_t stage, const float* device, int64_t n);
  void group(const float* pixels, int64_t images, int64_t h, int64_t w, float* out);
  void block(int64_t layer, float* x, int64_t images, int64_t tokens, const Tables& t);
  void group_backward(const float* pixels, int64_t images, int64_t h, int64_t w, const float* d_out);
  // block `layer` computed again from its input x_in, then its backward: d_x, the adjoint of its output on entry, is
  // the adjoint of x_in on return
  void block_backward(int64_t layer, const float* x_in, float* d_x, int64_t images, int64_t tokens, const Tables& t);
  float* grad_of(const std::string& name);  // zeroed when first asked for; a group's alone: its place in group_grads_
  float* total_of(const std::string& name);  // the tower's gradient, zeroed when first asked for
  int64_t count_of(const std::string& name) const;
  // dW [out, in] += dy^T x and the bias's db [out] += the rows' sum of dy (a linear's weight gradients)
  void linear_grads(const std::string& weight, const std::string& bias, const float* dy, const float* x, int64_t rows, int64_t in, int64_t out, float* scratch);

  VisionConfig config_;
  int device_;
  std::map<std::string, DeviceBuffer> params_;
  std::vector<float> position_table_;  // [positions, hidden], on the host: interpolated per grid
  std::map<std::pair<int64_t, int64_t>, Tables> tables_;
  std::unique_ptr<Blas> blas_;
  std::unique_ptr<Arena> arena_;
  std::unique_ptr<Blas> backward_blas_;
  std::map<std::string, DeviceBuffer> grads_;

  std::string dir_;
  void* stream_ = nullptr;             // the tower's own (made at its first work)
  int64_t group_images_ = 0;           // the most images of a backward's group, 0: by the memory they take (FRT_TRAIN_LM_TOWER_GROUP, tests)
  std::atomic<int64_t> changes_{0};    // of the parameters
  int64_t settled_ = -1;               // the count of changes known to be over
  int64_t taken_ = -1;                 // a helper's: the count of its tower's changes when it took the parameters (-1: not yet)
  std::vector<std::unique_ptr<Vision>> helpers_;
  size_t turn_ = 0;                    // the tower (this one 0, a helper 1 + its index) that takes the next call's first images
  bool alone_ = false;                 // (a helper's) a group's gradients go to group_grads_
  DeviceBuffer group_grads_;           // every parameter's, one after the other (at group_at_)
  std::map<std::string, int64_t> group_at_;
  void* add_stream_ = nullptr;         // on the device the group's gradients are added on (its tower's), and the copies' stage there
  DeviceBuffer stage_;
};

}  // namespace flashrt_train::qwen3_5
