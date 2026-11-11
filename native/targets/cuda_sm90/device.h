#pragma once
// Target cuda_sm90 (H100 / H800 class): device conventions the engine relies on.
namespace flashrt_train::target {
inline constexpr const char* kId = "cuda_sm90";
inline constexpr int kComputeCapability = 90;
inline constexpr int kVoteCount = 1;  // no known platform fault returns wrong results: one run per gate arm
}  // namespace flashrt_train::target
