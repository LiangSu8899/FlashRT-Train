// The learning rate of a 0-based step: linear warmup into a cosine decay, in double as a host computes it. Two hosts'
// forms of it, which differ in where the cosine starts:
//   "factor"  a LambdaLR factor times the peak rate, the cosine over the step itself (the engine's own tests' schedule);
//   "openpi"  openpi's PyTorch launcher's own lr_schedule: the cosine over the steps after the warmup.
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
  bool openpi = false;        // the launcher's form

  double at(int64_t step) const {
    if (openpi) {
      if (step < warmup_steps) {
        const double init_lr = lr / static_cast<double>(warmup_steps + 1);
        return init_lr + (lr - init_lr) * static_cast<double>(step) / static_cast<double>(warmup_steps);
      }
      const double progress = std::min(1.0, static_cast<double>(step - warmup_steps) / static_cast<double>(std::max<int64_t>(1, decay_steps - warmup_steps)));
      const double cosine = 0.5 * (1.0 + std::cos(M_PI * progress));
      return decay_lr + (lr - decay_lr) * cosine;
    }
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
