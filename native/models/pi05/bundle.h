// The π0.5 bundle of the target the engine is built for (native/targets/target.h).
#pragma once

#if defined(FRT_TRAIN_TARGET_CUDA_SM80)
#include "models/pi05/targets/cuda_sm80/bundle.h"
#elif defined(FRT_TRAIN_TARGET_CUDA_SM90)
#include "models/pi05/targets/cuda_sm90/bundle.h"
#else
#error "π0.5 has no bundle for this target: native/models/pi05/targets/<target>/bundle.h"
#endif
