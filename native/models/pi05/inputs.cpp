#include "models/pi05/inputs.h"

namespace flashrt_train {
namespace pi05 {

std::vector<uint8_t> build_attention_allowed(const std::vector<uint8_t>& lang_masks, int64_t batch, const Config& config,
                                             int64_t text_len, int blocks, int64_t soft_len) {
  const int64_t img = arch::kCameras * arch::kVisionTokens, P = img + text_len + soft_len, S = config.suffix_len, J = P + blocks * S;
  const int64_t text_stride = config.text_tokens;
  std::vector<uint8_t> allowed(batch * J * J, 0);
  for (int64_t b = 0; b < batch; ++b) {
    // images and the soft prompt are always valid; text columns follow their mask
    auto pad = [&](int64_t k) { return k < img || k >= img + text_len ? true : lang_masks[b * text_stride + (k - img)] != 0; };
    uint8_t* rows = allowed.data() + b * J * J;
    for (int64_t q = 0; q < P; ++q) {
      if (!pad(q)) continue;
      for (int64_t k = 0; k < P; ++k) rows[q * J + k] = pad(k) ? 1 : 0;
    }
    for (int block = 0; block < blocks; ++block) {
      const int64_t start = P + block * S;
      for (int64_t q = start; q < start + S; ++q) {
        for (int64_t k = 0; k < P; ++k) rows[q * J + k] = pad(k) ? 1 : 0;
        for (int64_t k = start; k < start + S; ++k) rows[q * J + k] = 1;
      }
    }
  }
  return allowed;
}

std::vector<int64_t> build_position_ids(const std::vector<uint8_t>& lang_masks, int64_t batch, const Config& config,
                                        int64_t text_len, int blocks, int64_t soft_len) {
  const int64_t img = arch::kCameras * arch::kVisionTokens, P = img + text_len + soft_len, S = config.suffix_len, J = P + blocks * S;
  const int64_t text_stride = config.text_tokens;
  std::vector<int64_t> positions(batch * J);
  for (int64_t b = 0; b < batch; ++b) {
    int64_t cumsum = 0;
    for (int64_t k = 0; k < P; ++k) {
      cumsum += (k < img || k >= img + text_len || lang_masks[b * text_stride + (k - img)]) ? 1 : 0;
      positions[b * J + k] = cumsum - 1;
    }
    for (int block = 0; block < blocks; ++block)
      for (int64_t s = 0; s < S; ++s) positions[b * J + P + block * S + s] = cumsum + s;
  }
  return positions;
}

}  // namespace pi05
}  // namespace flashrt_train
