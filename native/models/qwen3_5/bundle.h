// The language-model policy's bundle of the target the engine is built for (native/targets/target.h).
#pragma once

#if defined(FRT_TRAIN_TARGET_CUDA_SM80)
#include "models/qwen3_5/targets/cuda_sm80/bundle.h"
#elif defined(FRT_TRAIN_TARGET_CUDA_SM90)
#include "models/qwen3_5/targets/cuda_sm90/bundle.h"
#else
#error "the language-model policy has no bundle for this target: native/models/qwen3_5/targets/<target>/bundle.h"
#endif
