#include "models/qwen3_5/vision.h"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <stdexcept>

#include "core/safetensors.h"
#include "kernels/kernels.h"

namespace flashrt_train::qwen3_5 {
namespace {

const char* const kPrefix = "model.visual.";
constexpr int64_t kLogitsBytes = int64_t{512} << 20;  // of a group of images: bounds the images computed together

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

Vision::Vision(const std::string& dir, int device) : config_(VisionConfig::load(dir)), device_(device) {
  DeviceScope scope(device_);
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
}

Vision::~Vision() {
  DeviceScope scope(device_);
  tables_.clear();
  params_.clear();
  arena_.reset();
  blas_.reset();
}

const float* Vision::param(const std::string& name) const { return static_cast<const float*>(params_.at(name).data()); }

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
  Tables t{upload(position), upload(cos), upload(sin)};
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
    copy_host_to_device(px, pixels, static_cast<size_t>(R * P) * sizeof(float));
    // the patch convolution: its window is the patch, so a linear over the patch's values
    blas_->linear(DType::F32, px, param("patch_embed.proj.weight"), param("patch_embed.proj.bias"), x, R, P, D);
    arena_->release(inner);
  }
  tap(0, x, R * D);
  kernels::add_broadcast_rows_f32(x, static_cast<const float*>(t.position.data()), x, images, T, D);
  for (int64_t layer = 0; layer < c.depth; ++layer) {
    block(layer, x, images, T, t);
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
  cuda_synchronize();
  copy_device_to_host(out, rows, static_cast<size_t>((R / mm) * O) * sizeof(float));
  arena_->release(mark);
}

void Vision::encode(const float* pixels, const int64_t* grid, int64_t images, float* out) {
  const VisionConfig& c = config_;
  DeviceScope scope(device_);
  for (int64_t i = 0; i < images; ++i) {
    const int64_t t = grid[3 * i], h = grid[3 * i + 1], w = grid[3 * i + 2];
    if (t != 1) throw std::runtime_error("vision: images only (a grid of one frame)");
    if (h <= 0 || w <= 0 || h % c.merge != 0 || w % c.merge != 0) throw std::runtime_error("vision: a grid's sides must be positive multiples of the merge size");
  }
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

}  // namespace flashrt_train::qwen3_5
