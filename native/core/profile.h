#pragma once

// NVTX ranges for Nsight Systems timelines, plus an optional in-process synchronized profiler
// (FRT_TRAIN_SYNC_PROFILE=1): every range and leaf op synchronizes the device at entry and exit and accumulates wall time
// by name. Synchronizing perturbs total step time, but attributes device time to the op that queued it.
#if __has_include(<nvtx3/nvToolsExt.h>)
#include <nvtx3/nvToolsExt.h>
#define PI05_HAVE_NVTX 1
#else
#define PI05_HAVE_NVTX 0
#endif

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <string>
#include <vector>

#include "core/cuda_buffer.h"

namespace flashrt_train::profile {

inline bool enabled() {
  static const bool on = std::getenv("FRT_TRAIN_SYNC_PROFILE") != nullptr;
  return on;
}

struct Stat {
  double ms = 0.0;
  int64_t calls = 0;
  int64_t items = 0;  // device kernels: launched work items (elements, rows or chunks), for per-item throughput
};

inline std::map<std::string, Stat>& stats() {
  static std::map<std::string, Stat> table;
  return table;
}

inline void reset() { stats().clear(); }

// Prints ranges ("range:") and leaf ops ("op:") separately, each sorted by time, normalized per step.
inline void report(double steps) {
  for (const char* group : {"range:", "op:"}) {
    std::vector<std::pair<std::string, Stat>> rows;
    double sum = 0.0;
    for (const auto& [name, stat] : stats()) {
      if (name.rfind(group, 0) != 0) continue;
      rows.emplace_back(name, stat);
      sum += stat.ms;
    }
    std::sort(rows.begin(), rows.end(), [](const auto& a, const auto& b) { return a.second.ms > b.second.ms; });
    std::printf("---- sync profile %s (per step; group sum %.1f ms)\n", group, sum / steps);
    for (const auto& [name, stat] : rows) {
      if (stat.items > 0) {
        std::printf("  %9.2f ms  %7.1f calls  %10.3g items/call  %8.3f ns/item  %s\n", stat.ms / steps, static_cast<double>(stat.calls) / steps,
                    static_cast<double>(stat.items) / static_cast<double>(stat.calls), stat.ms * 1e6 / static_cast<double>(stat.items), name.c_str());
      } else {
        std::printf("  %9.2f ms  %7.1f calls  %s\n", stat.ms / steps, static_cast<double>(stat.calls) / steps, name.c_str());
      }
    }
  }
}

class Scope {
 public:
  Scope(const char* group, const char* name, int64_t items = 0) {
    if (!enabled()) return;
    key_ = std::string(group) + name;
    items_ = items;
    cuda_synchronize();
    start_ = std::chrono::steady_clock::now();
  }
  ~Scope() {
    if (key_.empty()) return;
    cuda_synchronize();
    Stat& s = stats()[key_];
    s.ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start_).count();
    ++s.calls;
    s.items += items_;
  }
  Scope(const Scope&) = delete;
  Scope& operator=(const Scope&) = delete;

 private:
  std::string key_;
  int64_t items_ = 0;
  std::chrono::steady_clock::time_point start_;
};

}  // namespace flashrt_train::profile

namespace flashrt_train {

class NvtxRange {
 public:
  explicit NvtxRange(const char* name) : scope_("range:", name) {
#if PI05_HAVE_NVTX
    nvtxRangePushA(name);
#endif
  }
  explicit NvtxRange(const std::string& name) : NvtxRange(name.c_str()) {}
  ~NvtxRange() {
#if PI05_HAVE_NVTX
    nvtxRangePop();
#endif
  }
  NvtxRange(const NvtxRange&) = delete;
  NvtxRange& operator=(const NvtxRange&) = delete;

 private:
  profile::Scope scope_;
};

}  // namespace flashrt_train
