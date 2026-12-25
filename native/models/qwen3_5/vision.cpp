#include "models/qwen3_5/vision.h"

#include <algorithm>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <mutex>
#include <stdexcept>
#include <thread>

#include "core/safetensors.h"
#include "kernels/kernels.h"

namespace flashrt_train::qwen3_5 {
namespace {

const char* const kPrefix = "model.visual.";
constexpr int64_t kLogitsBytes = int64_t{512} << 20;     // of a group of images: bounds the images computed together
constexpr int64_t kBackwardBytes = int64_t{1} << 30;     // the same for the backward's group (its arrays, about)

std::string block_name(int64_t layer, const char* rest) { return "blocks." + std::to_string(layer) + "." + rest; }

// torch.linspace(0, last, steps) in fp32: from the start in the first half, from the end in the second.
std::vector<float> linspace(float last, int64_t steps) {
  std::vector<float> v(static_cast<size_t>(steps));
  if (steps == 1) {
    v[0] = 0.0f;
    return v;
  }
  const float step = last / static_cast<float>(steps - 1);
  const int64_t half = steps / 2;
  for (int64_t i = 0; i < steps; ++i) v[static_cast<size_t>(i)] = i < half ? static_cast<float>(i) * step : last - static_cast<float>(steps - i - 1) * step;
  return v;
}

DeviceBuffer upload(const std::vector<float>& host) {
  DeviceBuffer b(host.size() * sizeof(float));
  copy_host_to_device(b.data(), host.data(), b.nbytes());
  return b;
}

}  // namespace

Vision::Vision(const std::string& dir, int device) : config_(VisionConfig::load(dir)), device_(device), dir_(dir) {
  DeviceScope scope(device_);
  if (const char* most = std::getenv("FRT_TRAIN_LM_TOWER_GROUP")) group_images_ = std::max<int64_t>(0, std::atoll(most));
  std::vector<std::string> files;
  for (const auto& entry : std::filesystem::directory_iterator(dir)) {
    const std::string name = entry.path().filename().string();
    if (name.starts_with("model") && name.ends_with(".safetensors")) files.push_back(entry.path().string());
  }
  std::sort(files.begin(), files.end());
  const std::string prefix = kPrefix;
  for (const std::string& path : files) {
    SafetensorsFile file(path);
    for (const SafetensorsEntry& e : file.entries()) {
      if (!e.name.starts_with(prefix)) continue;
      if (e.dtype != DType::F32) throw std::runtime_error("vision: " + e.name + " is not fp32 (the tower computes from fp32 weights)");
      const std::string name = e.name.substr(prefix.size());
      const size_t nbytes = static_cast<size_t>(e.end - e.begin);
      if (name == "pos_embed.weight") {
        position_table_.resize(nbytes / sizeof(float));
        std::copy_n(reinterpret_cast<const float*>(file.data(e)), position_table_.size(), position_table_.begin());
        continue;
      }
      DeviceBuffer b(nbytes);
      copy_host_to_device(b.data(), file.data(e), nbytes);
      params_[name] = std::move(b);
    }
  }
  const VisionConfig& c = config_;
  auto expect = [&](const std::string& name, int64_t elements) {
    const auto it = params_.find(name);
    if (it == params_.end()) throw std::runtime_error("vision: " + name + " is missing from " + dir);
    if (static_cast<int64_t>(it->second.nbytes() / sizeof(float)) != elements) throw std::runtime_error("vision: unexpected size of " + name);
  };
  if (static_cast<int64_t>(position_table_.size()) != c.positions * c.hidden) throw std::runtime_error("vision: pos_embed.weight is missing or of an unexpected size");
  expect("patch_embed.proj.weight", c.hidden * c.patch_inputs());
  expect("patch_embed.proj.bias", c.hidden);
  for (int64_t i = 0; i < c.depth; ++i) {
    for (const char* norm : {"norm1", "norm2"}) {
      expect(block_name(i, norm) + ".weight", c.hidden);
      expect(block_name(i, norm) + ".bias", c.hidden);
    }
    expect(block_name(i, "attn.qkv.weight"), 3 * c.hidden * c.hidden);
    expect(block_name(i, "attn.qkv.bias"), 3 * c.hidden);
    expect(block_name(i, "attn.proj.weight"), c.hidden * c.hidden);
    expect(block_name(i, "attn.proj.bias"), c.hidden);
    expect(block_name(i, "mlp.linear_fc1.weight"), c.intermediate * c.hidden);
    expect(block_name(i, "mlp.linear_fc1.bias"), c.intermediate);
    expect(block_name(i, "mlp.linear_fc2.weight"), c.hidden * c.intermediate);
    expect(block_name(i, "mlp.linear_fc2.bias"), c.hidden);
  }
  const int64_t joined = c.hidden * c.merge * c.merge;
  expect("merger.norm.weight", c.hidden);
  expect("merger.norm.bias", c.hidden);
  expect("merger.linear_fc1.weight", joined * joined);
  expect("merger.linear_fc1.bias", joined);
  expect("merger.linear_fc2.weight", c.out_hidden * joined);
  expect("merger.linear_fc2.bias", c.out_hidden);

  blas_ = std::make_unique<Blas>();
  // one algorithm per operator whatever the images of a call: a linear's at one image's rows, the attention's
  // products at the reference rows with one image's heads
  blas_->set_invariant(true, Blas::kReferenceRows / 2, c.heads);
  blas_->set_reference_width(1);
  arena_ = std::make_unique<Arena>(size_t{64} << 20);
  backward_blas_ = std::make_unique<Blas>();
}

Vision::~Vision() {
  helpers_.clear();
  DeviceScope scope(device_);
  if (stream_ != nullptr) stream_synchronize(stream_);
  stage_ = DeviceBuffer();
  stream_destroy(add_stream_);
  stream_destroy(stream_);
  group_grads_ = DeviceBuffer();
  tables_.clear();
  params_.clear();
  grads_.clear();
  arena_.reset();
  blas_.reset();
  backward_blas_.reset();
}

const float* Vision::param(const std::string& name) const { return static_cast<const float*>(params_.at(name).data()); }

Vision::Work::Work(Vision& tower) : scope_(tower.device_), before_(compute_stream()) {
  if (tower.stream_ == nullptr) tower.stream_ = stream_create_nonblocking();
  set_compute_stream(tower.stream_);
}

Vision::Work::~Work() { set_compute_stream(before_); }

void Vision::settle() { stream_synchronize(compute_stream()); }

// The tower's stream waits for no other: the uploads of parameters made on the caller's (the constructor's,
// set_parameter's) are over before work that reads them is queued.
void Vision::parameters_settled() {
  const int64_t now = changes_.load();
  if (settled_ == now) return;
  cuda_synchronize();
  settled_ = now;
}

void Vision::set_helpers(const std::vector<int>& devices) {
  helpers_.clear();
  turn_ = 0;
  for (const int device : devices)
    if (!enable_peer_access(device_, device)) throw std::runtime_error("vision: a helper on a device that is no peer of the tower's");
  for (const int device : devices) helpers_.push_back(std::make_unique<Vision>(dir_, device));
}

void Vision::ready_helpers() {
  const int64_t now = changes_.load();
  for (auto& helper : helpers_) {
    if (helper->taken_ == now) continue;
    helper->copy_parameters_from(*this);
    helper->taken_ = now;
  }
}

void Vision::tap(size_t stage, const float* device, int64_t n) {
  if (taps == nullptr) return;
  if (taps->size() <= stage) taps->resize(stage + 1);
  std::vector<float>& v = (*taps)[stage];
  const size_t at = v.size();
  v.resize(at + static_cast<size_t>(n));
  cuda_synchronize();
  copy_device_to_host(v.data() + at, device, static_cast<size_t>(n) * sizeof(float));
}

const Vision::Tables& Vision::tables(int64_t h, int64_t w) {
  const auto found = tables_.find({h, w});
  if (found != tables_.end()) return found->second;
  const VisionConfig& c = config_;
  const int64_t D = c.hidden, HD = c.head_dim(), m = c.merge, side = c.side(), T = h * w;
  // the position table at the grid's points, bilinear between the table's four nearest (the family's
  // get_vision_bilinear_indices_and_weights, in fp32), and the (row, column) of every token, both in the tower's
  // order: the patches of a merge block together
  const std::vector<float> hg = linspace(static_cast<float>(side - 1), h), wg = linspace(static_cast<float>(side - 1), w);
  std::vector<float> position(static_cast<size_t>(T * D)), cos(static_cast<size_t>(T * HD)), sin(static_cast<size_t>(T * HD));
  std::vector<float> interpolation(static_cast<size_t>(T * c.positions), 0.0f);
  // rotary: head_dim / 2 angles per token, the first half from the row and the second from the column, repeated over
  // the two halves of a head (inv_freq[i] = theta^(-2 i / (head_dim / 2)))
  const int64_t quarter = HD / 4;
  std::vector<float> inv_freq(static_cast<size_t>(quarter));
  for (int64_t i = 0; i < quarter; ++i)
    inv_freq[static_cast<size_t>(i)] = 1.0f / std::pow(static_cast<float>(c.rope_theta), static_cast<float>(2 * i) / static_cast<float>(HD / 2));
  int64_t token = 0;
  for (int64_t bh = 0; bh < h / m; ++bh)
    for (int64_t bw = 0; bw < w / m; ++bw)
      for (int64_t ih = 0; ih < m; ++ih)
        for (int64_t iw = 0; iw < m; ++iw, ++token) {
          const int64_t row = bh * m + ih, col = bw * m + iw;
          const int64_t hf = static_cast<int64_t>(hg[static_cast<size_t>(row)]), wf = static_cast<int64_t>(wg[static_cast<size_t>(col)]);
          const int64_t hc = std::min(hf + 1, side - 1), wc = std::min(wf + 1, side - 1);
          const float hfrac = hg[static_cast<size_t>(row)] - static_cast<float>(hf), wfrac = wg[static_cast<size_t>(col)] - static_cast<float>(wf);
          const int64_t corner[4] = {hf * side + wf, hf * side + wc, hc * side + wf, hc * side + wc};
          const float weight[4] = {(1.0f - hfrac) * (1.0f - wfrac), (1.0f - hfrac) * wfrac, hfrac * (1.0f - wfrac), hfrac * wfrac};
          for (int k = 0; k < 4; ++k) interpolation[static_cast<size_t>(token * c.positions + corner[k])] += weight[k];
          float* p = position.data() + token * D;
          for (int64_t d = 0; d < D; ++d) {
            float sum = position_table_[static_cast<size_t>(corner[0] * D + d)] * weight[0];
            for (int k = 1; k < 4; ++k) sum += position_table_[static_cast<size_t>(corner[k] * D + d)] * weight[k];
            p[d] = sum;
          }
          for (int64_t e = 0; e < HD; ++e) {
            const int64_t at = e % (HD / 2);
            const float angle = static_cast<float>(at < quarter ? row : col) * inv_freq[static_cast<size_t>(at % quarter)];
            cos[static_cast<size_t>(token * HD + e)] = std::cos(angle);
            sin[static_cast<size_t>(token * HD + e)] = std::sin(angle);
          }
        }
  Tables t{upload(position), upload(cos), upload(sin), upload(interpolation)};
  cuda_synchronize();  // (made on the default stream; the tower's does not wait for it)
  return tables_.emplace(std::make_pair(h, w), std::move(t)).first->second;
}

void Vision::block(int64_t layer, float* x, int64_t images, int64_t tokens, const Tables& t) {
  const VisionConfig& c = config_;
  const int64_t D = c.hidden, H = c.heads, HD = c.head_dim(), I = c.intermediate, R = images * tokens;
  const size_t mark = arena_->mark();
  float* mean = floats(R);
  float* inv = floats(R);
  float* normed = floats(R * D);
  kernels::row_mean_inv_std_f32(x, mean, inv, c.norm_eps, R, D);
  kernels::layer_norm_from_stats_f32(x, mean, inv, param(block_name(layer, "norm1.weight")), param(block_name(layer, "norm1.bias")), normed, R, D);
  {
    const size_t inner = arena_->mark();
    float* qkv = floats(R * 3 * D);
    blas_->linear(DType::F32, normed, param(block_name(layer, "attn.qkv.weight")), param(block_name(layer, "attn.qkv.bias")), qkv, R, D, 3 * D);
    float* q = floats(R * D);
    float* k = floats(R * D);
    float* v = floats(R * D);
    kernels::rotary_heads_f32(qkv, static_cast<const float*>(t.cos.data()), static_cast<const float*>(t.sin.data()), q, k, v, images, tokens, H, HD);
    float* probs = floats(images * H * tokens * tokens);
    blas_->matmul(DType::F32, false, q, tokens, HD, true, k, tokens, HD, probs, images * H);
    kernels::softmax_rows_f32(probs, 1.0f / std::sqrt(static_cast<float>(HD)), images * H * tokens, tokens);
    blas_->matmul(DType::F32, false, probs, tokens, tokens, false, v, tokens, HD, q, images * H);  // q: free after the logits
    kernels::heads_to_rows_f32(q, k, images, tokens, H, HD);
    blas_->linear(DType::F32, k, param(block_name(layer, "attn.proj.weight")), param(block_name(layer, "attn.proj.bias")), v, R, D, D);
    kernels::add_f32(x, v, x, R * D);
    arena_->release(inner);
  }
  kernels::row_mean_inv_std_f32(x, mean, inv, c.norm_eps, R, D);
  kernels::layer_norm_from_stats_f32(x, mean, inv, param(block_name(layer, "norm2.weight")), param(block_name(layer, "norm2.bias")), normed, R, D);
  float* wide = floats(R * I);
  blas_->linear(DType::F32, normed, param(block_name(layer, "mlp.linear_fc1.weight")), param(block_name(layer, "mlp.linear_fc1.bias")), wide, R, D, I);
  kernels::gelu_tanh_f32(wide, wide, R * I);
  blas_->linear(DType::F32, wide, param(block_name(layer, "mlp.linear_fc2.weight")), param(block_name(layer, "mlp.linear_fc2.bias")), normed, R, I, D);
  kernels::add_f32(x, normed, x, R * D);
  arena_->release(mark);
}

void Vision::group(const float* pixels, int64_t images, int64_t h, int64_t w, float* out) {
  const VisionConfig& c = config_;
  const int64_t D = c.hidden, P = c.patch_inputs(), T = h * w, R = images * T, mm = c.merge * c.merge, joined = D * mm, O = c.out_hidden;
  const Tables& t = tables(h, w);
  const int64_t need = 4 * (R * (P + 13 * D + c.intermediate) + images * c.heads * T * T + (R / mm) * (2 * joined + O)) + (int64_t{4} << 20);
  if (static_cast<int64_t>(arena_->capacity()) < need) arena_->resize(static_cast<size_t>(need));
  const Blas::SampleScope samples(*blas_, images);
  const size_t mark = arena_->mark();
  float* x = floats(R * D);
  {
    const size_t inner = arena_->mark();
    float* px = floats(R * P);
    copy_host_to_device_async(px, pixels, static_cast<size_t>(R * P) * sizeof(float));
    // the patch convolution: its window is the patch, so a linear over the patch's values
    blas_->linear(DType::F32, px, param("patch_embed.proj.weight"), param("patch_embed.proj.bias"), x, R, P, D);
    arena_->release(inner);
  }
  tap(0, x, R * D);
  kernels::add_broadcast_rows_f32(x, static_cast<const float*>(t.position.data()), x, images, T, D);
  for (int64_t layer = 0; layer < c.depth; ++layer) {
    block(layer, x, images, T, t);
    settle();
    tap(static_cast<size_t>(1 + layer), x, R * D);
  }
  // the merger: the norm by patch, a merge block's patches (consecutive rows) joined, two linears around the exact GELU
  float* mean = floats(R);
  float* inv = floats(R);
  float* normed = floats(R * D);
  kernels::row_mean_inv_std_f32(x, mean, inv, c.norm_eps, R, D);
  kernels::layer_norm_from_stats_f32(x, mean, inv, param("merger.norm.weight"), param("merger.norm.bias"), normed, R, D);
  float* wide = floats((R / mm) * joined);
  blas_->linear(DType::F32, normed, param("merger.linear_fc1.weight"), param("merger.linear_fc1.bias"), wide, R / mm, joined, joined);
  kernels::gelu_erf_f32(wide, wide, (R / mm) * joined);
  float* rows = floats((R / mm) * O);
  blas_->linear(DType::F32, wide, param("merger.linear_fc2.weight"), param("merger.linear_fc2.bias"), rows, R / mm, joined, O);
  copy_device_to_host_async(out, rows, static_cast<size_t>((R / mm) * O) * sizeof(float));
  settle();
  arena_->release(mark);
}

void Vision::check_grid(const int64_t* grid, int64_t images) const {
  const int64_t m = config_.merge;
  for (int64_t i = 0; i < images; ++i) {
    const int64_t t = grid[3 * i], h = grid[3 * i + 1], w = grid[3 * i + 2];
    if (t != 1) throw std::runtime_error("vision: images only (a grid of one frame)");
    if (h <= 0 || w <= 0 || h % m != 0 || w % m != 0) throw std::runtime_error("vision: a grid's sides must be positive multiples of the merge size");
  }
}

void Vision::encode(const float* pixels, const int64_t* grid, int64_t images, float* out) {
  const VisionConfig& c = config_;
  check_grid(grid, images);
  if (helpers_.empty() || taps != nullptr || images == 0) {
    encode_here(pixels, grid, images, out);
    return;
  }
  {
    Work work(*this);
    parameters_settled();
  }
  ready_helpers();
  // the images in as many runs as there are towers to take one, the first run's tower after the last call's last
  const size_t towers = 1 + helpers_.size(), runs = std::min(static_cast<size_t>(images), towers);
  std::vector<std::exception_ptr> failed(runs);
  std::vector<std::thread> threads;
  int64_t from = 0;
  for (size_t r = 0; r < runs; ++r) {
    const int64_t to = images * static_cast<int64_t>(r + 1) / static_cast<int64_t>(runs);
    const size_t k = (turn_ + r) % towers;
    Vision* tower = k == 0 ? this : helpers_[k - 1].get();
    threads.emplace_back([=, &failed] {
      try {
        tower->encode_here(pixels, grid + 3 * from, to - from, out);
      } catch (...) {
        failed[r] = std::current_exception();
      }
    });
    for (int64_t i = from; i < to; ++i) {
      const int64_t h = grid[3 * i + 1], w = grid[3 * i + 2];
      pixels += h * w * c.patch_inputs();
      out += tokens(h, w) * c.out_hidden;
    }
    from = to;
  }
  turn_ = (turn_ + runs) % towers;
  for (std::thread& t : threads) t.join();
  for (const std::exception_ptr& e : failed)
    if (e) std::rethrow_exception(e);
}

void Vision::encode_here(const float* pixels, const int64_t* grid, int64_t images, float* out) {
  const VisionConfig& c = config_;
  Work work(*this);
  parameters_settled();
  for (int64_t first = 0; first < images;) {
    const int64_t h = grid[3 * first + 1], w = grid[3 * first + 2], T = h * w;
    const int64_t most = std::max<int64_t>(1, kLogitsBytes / (c.heads * T * T * 4));
    int64_t count = 1;
    while (first + count < images && count < most && grid[3 * (first + count) + 1] == h && grid[3 * (first + count) + 2] == w) ++count;
    group(pixels, count, h, w, out);
    pixels += count * T * c.patch_inputs();
    out += count * tokens(h, w) * c.out_hidden;
    first += count;
  }
}

// ---- the backward ----------------------------------------------------------------------------------------------

int64_t Vision::count_of(const std::string& name) const {
  if (name == "pos_embed.weight") return static_cast<int64_t>(position_table_.size());
  return static_cast<int64_t>(params_.at(name).nbytes() / sizeof(float));
}

float* Vision::grad_of(const std::string& name) {
  return alone_ ? static_cast<float*>(group_grads_.data()) + group_at_.at(name) : total_of(name);
}

float* Vision::total_of(const std::string& name) {
  auto it = grads_.find(name);
  if (it == grads_.end()) {
    DeviceBuffer b(static_cast<size_t>(count_of(name)) * sizeof(float));
    zero_device_async(b.data(), b.nbytes());
    it = grads_.emplace(name, std::move(b)).first;
  }
  return static_cast<float*>(it->second.data());
}

const float* Vision::grad(const std::string& name) const {
  const auto it = grads_.find(name);
  return it == grads_.end() ? nullptr : static_cast<const float*>(it->second.data());
}

void Vision::zero_grads() {
  for (auto& helper : helpers_) helper->zero_grads();
  DeviceScope scope(device_);
  grads_.clear();
  group_grads_ = DeviceBuffer();  // (as large as the parameters: not kept between the calls of an update)
}

std::vector<std::pair<std::string, int64_t>> Vision::parameters() const {
  std::vector<std::pair<std::string, int64_t>> out;
  for (const auto& [name, b] : params_) out.emplace_back(name, static_cast<int64_t>(b.nbytes() / sizeof(float)));
  out.emplace_back("pos_embed.weight", static_cast<int64_t>(position_table_.size()));
  std::sort(out.begin(), out.end());
  return out;
}

void Vision::set_parameter(const std::string& name, const float* host, int64_t first, int64_t n) {
  if (first < 0 || n < 0 || first + n > count_of(name)) throw std::runtime_error("vision: set_parameter out of " + name);
  ++changes_;
  if (name == "pos_embed.weight") {
    std::copy_n(host, n, position_table_.begin() + first);
    DeviceScope scope(device_);
    tables_.clear();  // made again from the new table when next asked for
    return;
  }
  DeviceScope scope(device_);
  copy_host_to_device(static_cast<float*>(params_.at(name).data()) + first, host, static_cast<size_t>(n) * sizeof(float));
}

void Vision::copy_parameters_from(const Vision& from) {
  if (&from == this) return;
  if (from.params_.size() != params_.size() || from.position_table_.size() != position_table_.size())
    throw std::runtime_error("vision: copy_parameters_from: a tower of other parameters");
  for (const auto& [name, buffer] : params_) {
    const auto it = from.params_.find(name);
    if (it == from.params_.end() || it->second.nbytes() != buffer.nbytes()) throw std::runtime_error("vision: copy_parameters_from: " + name + " is not the same parameter");
  }
  if (from.device_ != device_) enable_peer_access(device_, from.device_);
  DeviceScope scope(device_);
  for (auto& [name, buffer] : params_) {
    const DeviceBuffer& given = from.params_.at(name);
    if (from.device_ == device_) {
      copy_device_to_device(buffer.data(), given.data(), buffer.nbytes());
    } else {
      copy_peer_async(buffer.data(), device_, given.data(), from.device_, buffer.nbytes());
    }
  }
  stream_synchronize(compute_stream());
  ++changes_;
  position_table_ = from.position_table_;
  tables_.clear();  // made again from the new table when next asked for
}

std::vector<float> Vision::parameter_host(const std::string& name) const {
  if (name == "pos_embed.weight") return position_table_;
  std::vector<float> out(static_cast<size_t>(count_of(name)));
  DeviceScope scope(device_);
  copy_device_to_host(out.data(), params_.at(name).data(), out.size() * sizeof(float));
  return out;
}

void Vision::linear_grads(const std::string& weight, const std::string& bias, const float* dy, const float* x, int64_t rows, int64_t in, int64_t out,
                          float* scratch) {
  backward_blas_->matmul(DType::F32, true, dy, rows, out, false, x, rows, in, grad_of(weight), 1, 1.0f, 1.0f);
  kernels::column_sums_f32(dy, grad_of(bias), rows, out, scratch);
}

void Vision::block_backward(int64_t layer, const float* x_in, float* d_x, int64_t images, int64_t tokens, const Tables& t) {
  const VisionConfig& c = config_;
  const int64_t D = c.hidden, H = c.heads, HD = c.head_dim(), I = c.intermediate, T = tokens, R = images * tokens, B = images * H;
  const float scale = 1.0f / std::sqrt(static_cast<float>(HD));
  const float* cos = static_cast<const float*>(t.cos.data());
  const float* sin = static_cast<const float*>(t.sin.data());
  auto name = [&](const char* rest) { return block_name(layer, rest); };
  const size_t mark = arena_->mark();
  float* mean1 = floats(R);
  float* inv1 = floats(R);
  float* mean2 = floats(R);
  float* inv2 = floats(R);
  float* normed1 = floats(R * D);
  float* qkv = floats(R * 3 * D);
  float* q = floats(R * D);
  float* k = floats(R * D);
  float* v = floats(R * D);
  float* probs = floats(B * T * T);
  float* o = floats(R * D);
  float* mixed = floats(R * D);
  float* x_mid = floats(R * D);
  float* normed2 = floats(R * D);
  float* pre = floats(R * I);
  float* act = floats(R * I);
  float* scratch = floats(std::max(kernels::layer_norm_backward_scratch_floats(R, D), kernels::column_sums_scratch_floats(R, std::max(3 * D, I))));
  // the forward again: block()'s kernels and products, the inside kept
  kernels::row_mean_inv_std_f32(x_in, mean1, inv1, c.norm_eps, R, D);
  kernels::layer_norm_from_stats_f32(x_in, mean1, inv1, param(name("norm1.weight")), param(name("norm1.bias")), normed1, R, D);
  blas_->linear(DType::F32, normed1, param(name("attn.qkv.weight")), param(name("attn.qkv.bias")), qkv, R, D, 3 * D);
  kernels::rotary_heads_f32(qkv, cos, sin, q, k, v, images, T, H, HD);
  blas_->matmul(DType::F32, false, q, T, HD, true, k, T, HD, probs, B);
  kernels::softmax_rows_f32(probs, scale, B * T, T);
  blas_->matmul(DType::F32, false, probs, T, T, false, v, T, HD, o, B);
  kernels::heads_to_rows_f32(o, mixed, images, T, H, HD);
  blas_->linear(DType::F32, mixed, param(name("attn.proj.weight")), param(name("attn.proj.bias")), x_mid, R, D, D);
  kernels::add_f32(x_in, x_mid, x_mid, R * D);
  kernels::row_mean_inv_std_f32(x_mid, mean2, inv2, c.norm_eps, R, D);
  kernels::layer_norm_from_stats_f32(x_mid, mean2, inv2, param(name("norm2.weight")), param(name("norm2.bias")), normed2, R, D);
  blas_->linear(DType::F32, normed2, param(name("mlp.linear_fc1.weight")), param(name("mlp.linear_fc1.bias")), pre, R, D, I);
  kernels::gelu_tanh_f32(pre, act, R * I);
  // the MLP half: d_x is the adjoint of the block's output, the MLP's and (through the residual) x_mid's
  float* d_act = floats(R * I);
  float* d_n = floats(R * D);
  linear_grads(name("mlp.linear_fc2.weight"), name("mlp.linear_fc2.bias"), d_x, act, R, I, D, scratch);
  backward_blas_->linear_input_grad(DType::F32, d_x, param(name("mlp.linear_fc2.weight")), d_act, R, I, D);
  kernels::gelu_tanh_backward_f32(pre, d_act, d_act, R * I);
  linear_grads(name("mlp.linear_fc1.weight"), name("mlp.linear_fc1.bias"), d_act, normed2, R, D, I, scratch);
  backward_blas_->linear_input_grad(DType::F32, d_act, param(name("mlp.linear_fc1.weight")), d_n, R, D, I);
  kernels::layer_norm_backward_f32(x_mid, mean2, inv2, param(name("norm2.weight")), d_n, d_x, grad_of(name("norm2.weight")), grad_of(name("norm2.bias")), R, D, true,
                                   scratch);
  // the attention half: d_x is the adjoint of x_mid, the projection's and (through the residual) x_in's
  float* d_o = floats(R * D);
  float* d_probs = floats(B * T * T);
  float* d_q = floats(R * D);
  float* d_k = floats(R * D);
  float* d_v = floats(R * D);
  float* d_qkv = floats(R * 3 * D);
  linear_grads(name("attn.proj.weight"), name("attn.proj.bias"), d_x, mixed, R, D, D, scratch);
  backward_blas_->linear_input_grad(DType::F32, d_x, param(name("attn.proj.weight")), d_n, R, D, D);
  kernels::rows_to_heads_f32(d_n, d_o, images, T, H, HD);
  backward_blas_->matmul(DType::F32, false, d_o, T, HD, true, v, T, HD, d_probs, B);  // d_o v^T
  backward_blas_->matmul(DType::F32, true, probs, T, T, false, d_o, T, HD, d_v, B);   // p^T d_o
  kernels::softmax_backward_rows_f32(probs, d_probs, B * T, T);                      // the logits' adjoint, but for the scale
  backward_blas_->matmul(DType::F32, false, d_probs, T, T, false, k, T, HD, d_q, B, scale);
  backward_blas_->matmul(DType::F32, true, d_probs, T, T, false, q, T, HD, d_k, B, scale);
  kernels::rotary_heads_backward_f32(d_q, d_k, d_v, cos, sin, d_qkv, images, T, H, HD);
  linear_grads(name("attn.qkv.weight"), name("attn.qkv.bias"), d_qkv, normed1, R, D, 3 * D, scratch);
  backward_blas_->linear_input_grad(DType::F32, d_qkv, param(name("attn.qkv.weight")), d_n, R, D, 3 * D);
  kernels::layer_norm_backward_f32(x_in, mean1, inv1, param(name("norm1.weight")), d_n, d_x, grad_of(name("norm1.weight")), grad_of(name("norm1.bias")), R, D, true,
                                   scratch);
  arena_->release(mark);
}

void Vision::group_backward(const float* pixels, int64_t images, int64_t h, int64_t w, const float* d_out) {
  const VisionConfig& c = config_;
  const int64_t D = c.hidden, P = c.patch_inputs(), T = h * w, R = images * T, mm = c.merge * c.merge, joined = D * mm, O = c.out_hidden, M = R / mm;
  const int64_t L = c.depth, I = c.intermediate, B = images * c.heads;
  const Tables& t = tables(h, w);
  const int64_t scratch_floats =
      std::max(kernels::layer_norm_backward_scratch_floats(R, D), kernels::column_sums_scratch_floats(R, std::max({3 * D, I, joined, O, D})));
  const int64_t block_need = 20 * R * D + 3 * R * I + 2 * B * T * T + 4 * R + 2 * scratch_floats;
  const int64_t merger_need = 2 * R + R * D + 4 * M * joined + M * O + T * D;
  const int64_t need = 4 * (R * P + (L + 2) * R * D + scratch_floats + std::max(block_need, merger_need)) + (int64_t{8} << 20);
  if (static_cast<int64_t>(arena_->capacity()) < need) arena_->resize(static_cast<size_t>(need));
  const Blas::SampleScope samples(*blas_, images);
  const size_t mark = arena_->mark();
  float* px = floats(R * P);
  copy_host_to_device_async(px, pixels, static_cast<size_t>(R * P) * sizeof(float));
  std::vector<float*> inputs(static_cast<size_t>(L + 1));
  for (auto& x : inputs) x = floats(R * D);
  float* d_x = floats(R * D);
  float* scratch = floats(scratch_floats);
  // the forward again (group()'s), the input of every block kept and the merger's
  blas_->linear(DType::F32, px, param("patch_embed.proj.weight"), param("patch_embed.proj.bias"), inputs[0], R, P, D);
  kernels::add_broadcast_rows_f32(inputs[0], static_cast<const float*>(t.position.data()), inputs[0], images, T, D);
  for (int64_t layer = 0; layer < L; ++layer) {
    copy_device_to_device(inputs[static_cast<size_t>(layer + 1)], inputs[static_cast<size_t>(layer)], static_cast<size_t>(R * D) * sizeof(float));
    block(layer, inputs[static_cast<size_t>(layer + 1)], images, T, t);
    settle();
  }
  // the merger
  {
    const size_t inner = arena_->mark();
    const float* x = inputs[static_cast<size_t>(L)];
    float* mean = floats(R);
    float* inv = floats(R);
    float* normed = floats(R * D);
    float* pre = floats(M * joined);
    float* act = floats(M * joined);
    float* dy = floats(M * O);
    float* d_act = floats(M * joined);
    float* d_normed = floats(M * joined);
    kernels::row_mean_inv_std_f32(x, mean, inv, c.norm_eps, R, D);
    kernels::layer_norm_from_stats_f32(x, mean, inv, param("merger.norm.weight"), param("merger.norm.bias"), normed, R, D);
    blas_->linear(DType::F32, normed, param("merger.linear_fc1.weight"), param("merger.linear_fc1.bias"), pre, M, joined, joined);
    kernels::gelu_erf_f32(pre, act, M * joined);
    copy_host_to_device_async(dy, d_out, static_cast<size_t>(M * O) * sizeof(float));
    linear_grads("merger.linear_fc2.weight", "merger.linear_fc2.bias", dy, act, M, joined, O, scratch);
    backward_blas_->linear_input_grad(DType::F32, dy, param("merger.linear_fc2.weight"), d_act, M, joined, O);
    kernels::gelu_erf_backward_f32(pre, d_act, d_act, M * joined);
    linear_grads("merger.linear_fc1.weight", "merger.linear_fc1.bias", d_act, normed, M, joined, joined, scratch);
    backward_blas_->linear_input_grad(DType::F32, d_act, param("merger.linear_fc1.weight"), d_normed, M, joined, joined);
    kernels::layer_norm_backward_f32(x, mean, inv, param("merger.norm.weight"), d_normed, d_x, grad_of("merger.norm.weight"), grad_of("merger.norm.bias"), R, D, false,
                                     scratch);
    arena_->release(inner);
  }
  for (int64_t layer = L - 1; layer >= 0; --layer) {
    block_backward(layer, inputs[static_cast<size_t>(layer)], d_x, images, T, t);
    settle();
  }
  // the position table, through the grid's bilinear weights (the images summed in order first), and the patch embedding
  {
    const size_t inner = arena_->mark();
    float* summed = floats(T * D);
    kernels::images_sum_f32(d_x, summed, images, T * D);
    backward_blas_->matmul(DType::F32, true, t.interpolation.data(), T, c.positions, false, summed, T, D, grad_of("pos_embed.weight"), 1, 1.0f, 1.0f);
    linear_grads("patch_embed.proj.weight", "patch_embed.proj.bias", d_x, px, R, P, D, scratch);
    arena_->release(inner);
  }
  arena_->release(mark);
}

void Vision::backward_alone(const Group& g) {
  Work work(*this);
  parameters_settled();
  if (group_at_.empty()) {
    int64_t at = 0;
    for (const auto& [name, count] : parameters()) {
      group_at_[name] = at;
      at += (count + 63) / 64 * 64;
    }
    group_at_[""] = at;  // (all of them)
  }
  const size_t nbytes = static_cast<size_t>(group_at_.at("")) * sizeof(float);
  if (group_grads_.nbytes() < nbytes) group_grads_ = DeviceBuffer(nbytes);
  zero_device_async(group_grads_.data(), nbytes);
  alone_ = true;
  try {
    group_backward(g.pixels, g.images, g.h, g.w, g.d_out);
  } catch (...) {
    alone_ = false;
    throw;
  }
  alone_ = false;
  settle();
}

void Vision::add_group_of(Vision& from) {
  DeviceScope scope(device_);
  if (from.add_stream_ == nullptr) from.add_stream_ = stream_create_nonblocking();
  void* const before = compute_stream();
  set_compute_stream(from.add_stream_);
  const float* given = static_cast<const float*>(from.group_grads_.data());
  int64_t most = 0;
  for (const auto& [name, count] : parameters()) most = std::max(most, count);
  if (from.device_ != device_ && from.stage_.nbytes() < static_cast<size_t>(most) * sizeof(float)) from.stage_ = DeviceBuffer(static_cast<size_t>(most) * sizeof(float));
  for (const auto& [name, count] : parameters()) {
    const float* g = given + from.group_at_.at(name);
    float* total = total_of(name);
    if (from.device_ != device_) {
      copy_peer_async(from.stage_.data(), device_, g, from.device_, static_cast<size_t>(count) * sizeof(float));
      g = static_cast<const float*>(from.stage_.data());
    }
    kernels::add_f32(total, g, total, count);
  }
  stream_synchronize(from.add_stream_);
  set_compute_stream(before);
}

void Vision::backward(const float* pixels, const int64_t* grid, int64_t images, const float* d_out) {
  const VisionConfig& c = config_;
  check_grid(grid, images);
  std::vector<Group> groups;
  for (int64_t first = 0; first < images;) {
    const int64_t h = grid[3 * first + 1], w = grid[3 * first + 2], T = h * w;
    const int64_t per_image = 4 * (T * (c.patch_inputs() + (c.depth + 22) * c.hidden + 3 * c.intermediate) + 2 * c.heads * T * T);
    int64_t most = std::max<int64_t>(1, std::min(kLogitsBytes / (c.heads * T * T * 4), kBackwardBytes / per_image));
    if (group_images_ > 0) most = std::min(most, group_images_);
    int64_t count = 1;
    while (first + count < images && count < most && grid[3 * (first + count) + 1] == h && grid[3 * (first + count) + 2] == w) ++count;
    groups.push_back(Group{count, h, w, pixels, d_out});
    pixels += count * T * c.patch_inputs();
    d_out += count * tokens(h, w) * c.out_hidden;
    first += count;
  }
  if (helpers_.empty() || groups.size() < 2) {
    Work work(*this);
    parameters_settled();
    for (const Group& g : groups) group_backward(g.pixels, g.images, g.h, g.w, g.d_out);
    settle();
    return;
  }
  {
    Work work(*this);
    parameters_settled();
  }
  ready_helpers();
  // each tower takes the groups in turn. A helper computes its group's gradients alone and adds them when the groups
  // before it are in; this tower computes its own then, into the total as without helpers (no second set of gradients on
  // its device: the helpers compute the round's others meanwhile).
  const size_t towers = std::min(1 + helpers_.size(), groups.size());
  std::mutex mu;
  std::condition_variable cv;
  size_t next = 0;
  std::exception_ptr failed;
  auto run = [&](size_t k) {
    try {
      for (size_t g = k; g < groups.size(); g += towers) {
        if (k > 0) helpers_[k - 1]->backward_alone(groups[g]);
        std::unique_lock<std::mutex> lock(mu);
        cv.wait(lock, [&] { return next == g || failed; });
        if (failed) return;
        lock.unlock();  // (the turn is this group's until next moves)
        if (k > 0) {
          add_group_of(*helpers_[k - 1]);
        } else {
          Work work(*this);
          group_backward(groups[g].pixels, groups[g].images, groups[g].h, groups[g].w, groups[g].d_out);
          settle();
        }
        lock.lock();
        ++next;
        lock.unlock();
        cv.notify_all();
      }
    } catch (...) {
      std::lock_guard<std::mutex> lock(mu);
      if (!failed) failed = std::current_exception();
      cv.notify_all();
    }
  };
  std::vector<std::thread> threads;
  for (size_t k = 0; k < towers; ++k) threads.emplace_back(run, k);
  for (std::thread& t : threads) t.join();
  if (failed) std::rethrow_exception(failed);
}

}  // namespace flashrt_train::qwen3_5
