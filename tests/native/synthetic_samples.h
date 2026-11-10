#pragma once
// Synthetic samples for the width-invariance and rollout tests: every sample is generated from its id alone, so it is
// the same sample in any batch, at any position.
#include <algorithm>
#include <cstdint>
#include <random>
#include <vector>

#include "core/cuda_buffer.h"
#include "core/tensor.h"
#include "models/pi05/config.h"
#include "models/pi05/inputs.h"

namespace flashrt_train {

struct Sample {
  std::vector<uint16_t> images[3];
  std::vector<int64_t> tokens;
  std::vector<uint8_t> mask;
  std::vector<uint16_t> actions;
  std::vector<float> noise;
  float time = 0.0f;
};

inline Sample make_sample(int64_t id, int64_t T, int64_t S, int64_t A) {
  std::mt19937 rng(static_cast<uint32_t>(1234 + 7919 * id));
  Sample s;
  std::uniform_int_distribution<int> pixel(0, 255);
  for (auto& image : s.images) {
    image.resize(3 * pi05::arch::kImage * pi05::arch::kImage);
    for (auto& v : image) v = f32_to_bf16(static_cast<float>(pixel(rng)) / 255.0f * 2.0f - 1.0f);
  }
  std::uniform_int_distribution<int64_t> token(1, 257151);
  const int64_t valid = std::max<int64_t>(16, std::min<int64_t>(T, 160) - 17 * (id % 8));
  s.tokens.assign(T, 0);
  s.mask.assign(T, 0);
  for (int64_t t = 0; t < valid; ++t) {
    s.tokens[t] = token(rng);
    s.mask[t] = 1;
  }
  std::normal_distribution<float> normal(0.0f, 1.0f);
  s.actions.resize(S * A);
  s.noise.resize(S * A);
  for (auto& v : s.actions) v = f32_to_bf16(normal(rng));
  for (auto& v : s.noise) v = normal(rng);
  std::uniform_real_distribution<float> uniform(0.05f, 1.0f);
  s.time = uniform(rng);
  return s;
}

// A batch of samples on the device (the buffers live in `keep`).
struct Batch {
  pi05::StepInputs in;
  std::vector<DeviceBuffer> keep;
  void* upload(const void* host, size_t nbytes) {
    keep.emplace_back(nbytes);
    copy_host_to_device(keep.back().data(), host, nbytes);
    return keep.back().data();
  }
};

// The observation part (images, prompt) of the samples `ids`, in that order.
inline Batch make_observation(const std::vector<Sample>& samples, const std::vector<int64_t>& ids, int64_t T) {
  Batch b;
  const int64_t B = static_cast<int64_t>(ids.size());
  b.in.batch = B;
  for (int cam = 0; cam < 3; ++cam) {
    std::vector<uint16_t> host;
    for (int64_t id : ids) host.insert(host.end(), samples[id].images[cam].begin(), samples[id].images[cam].end());
    b.in.images[cam] = {b.upload(host.data(), host.size() * 2), {B, 1, 3, pi05::arch::kImage, pi05::arch::kImage}, DType::BF16};
  }
  std::vector<int64_t> tokens;
  for (int64_t id : ids) {
    tokens.insert(tokens.end(), samples[id].tokens.begin(), samples[id].tokens.end());
    b.in.lang_masks.insert(b.in.lang_masks.end(), samples[id].mask.begin(), samples[id].mask.end());
  }
  b.in.lang_tokens = {b.upload(tokens.data(), tokens.size() * sizeof(int64_t)), {B, T}, DType::I64};
  return b;
}

// The training batch of the samples `ids`: the observation, bf16 actions, fp32 noise and the samples' times.
inline Batch make_batch(const std::vector<Sample>& samples, const std::vector<int64_t>& ids, int64_t T, int64_t S, int64_t A) {
  Batch b = make_observation(samples, ids, T);
  const int64_t B = static_cast<int64_t>(ids.size());
  std::vector<uint16_t> actions;
  std::vector<float> noise;
  for (int64_t id : ids) {
    actions.insert(actions.end(), samples[id].actions.begin(), samples[id].actions.end());
    noise.insert(noise.end(), samples[id].noise.begin(), samples[id].noise.end());
    b.in.time.push_back(samples[id].time);
  }
  b.in.actions = {b.upload(actions.data(), actions.size() * 2), {B, S, A}, DType::BF16};
  b.in.noise = {b.upload(noise.data(), noise.size() * sizeof(float)), {B, S, A}, DType::F32};
  return b;
}

}  // namespace flashrt_train
