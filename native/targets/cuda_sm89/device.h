#pragma once
// Target cuda_sm89 (RTX 6000 Ada / Ada Lovelace class): device conventions the engine relies on.
namespace flashrt_train::target {
inline constexpr const char* kId = "cuda_sm89";
inline constexpr int kComputeCapability = 89;
inline constexpr int kVoteCount = 1;  // no kernel has returned wrong results under load: one run per gate arm
// Known platform fault, recorded here because it is a property of this box and not of the kernels:
// an 8-process NCCL job over the default inter-device transport aborts inside the first collective
// with a driver "Xid 31 MMU Fault", the ranks dying in different objects depending on timing.
// Setting NCCL_P2P_LEVEL=SYS makes the same job run, and is also the faster of the two transports
// that work. Detection: the collective aborts at 8 ranks and works at 2; dmesg shows Xid 31. It is a
// transport bug, not an arithmetic one, so it never changes a digest - it changes whether a
// multi-rank run is possible at all. The exact numbers are in the campaign's receipts, not here.
}  // namespace flashrt_train::target
