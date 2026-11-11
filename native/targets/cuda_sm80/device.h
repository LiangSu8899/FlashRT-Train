#pragma once
// Target cuda_sm80 (A100 / A800 class): device conventions the engine relies on.
namespace flashrt_train::target {
inline constexpr const char* kId = "cuda_sm80";
inline constexpr int kComputeCapability = 80;
inline constexpr int kVoteCount = 1;  // no known platform fault returns wrong results: one run per gate arm
}  // namespace flashrt_train::target
