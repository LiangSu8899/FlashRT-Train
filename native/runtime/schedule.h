// The learning rate of a step: linear warmup into a cosine decay, the schedule the reference hosts train with
// (their LambdaLR factor times the peak rate, for a 0-based step). In double, as a host computes it.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace flashrt_train {
namespace runtime {

struct Schedule {
  double lr = 2.5e-5;         // the peak
  int64_t warmup_steps = 1000;
  int64_t decay_steps = 30000;
  double decay_lr = 2.5e-6;   // where the cosine ends

  double at(int64_t step) const {
    double factor;
    if (step < warmup_steps) {
      if (step <= 0) {
        factor = 1.0 / static_cast<double>(warmup_steps + 1);
      } else {
        const double frac = 1.0 - static_cast<double>(step) / static_cast<double>(warmup_steps);
        factor = (1.0 / static_cast<double>(warmup_steps + 1) - 1.0) * frac + 1.0;
      }
    } else {
      const double s = static_cast<double>(std::min(step, decay_steps));
      const double cosine = 0.5 * (1.0 + std::cos(M_PI * s / static_cast<double>(decay_steps)));
      const double alpha = decay_lr / lr;
      factor = (1.0 - alpha) * cosine + alpha;
    }
    return lr * factor;
  }
};

}  // namespace runtime
}  // namespace flashrt_train
