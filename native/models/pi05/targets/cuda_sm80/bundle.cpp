// pi05 on cuda_sm80: the bundle's defaults (see models/pi05/bundle.h).
#include "models/pi05/bundle.h"

#include "targets/cuda_sm80/device.h"

namespace flashrt_train::pi05 {

const BundleDefaults& bundle_defaults() {
  static const BundleDefaults defaults{
      target::kId,
      /*fused_gate_up=*/true,
      /*fused_temporal_attention=*/true,
      /*fused_vision_attention=*/true,
      /*padded_key_extent=*/true,  // an odd key count leaves cuBLASLt narrow-alignment kernels
      /*aligned_key_pitch=*/true,
      /*vision_fp32_scores=*/false,  // not assessed on this target in this campaign: the eager rounding points as before
      /*vision_attention_forward=*/nullptr,
  };
  return defaults;
}

}  // namespace flashrt_train::pi05
