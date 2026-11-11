// pi05 on cuda_sm90: the bundle's defaults (see models/pi05/bundle.h).
#include "models/pi05/bundle.h"

#include "targets/cuda_sm90/device.h"

namespace flashrt_train::pi05 {

const BundleDefaults& bundle_defaults() {
  static const BundleDefaults defaults{
      target::kId,
      /*fused_gate_up=*/true,
      /*fused_temporal_attention=*/true,
      /*fused_vision_attention=*/true,
      /*padded_key_extent=*/true,  // an odd key count leaves cuBLASLt narrow-alignment kernels
      /*aligned_key_pitch=*/true,
      /*vision_fp32_scores=*/true,  // the host's SigLIP attention is SDPA (flash) here: fp32 scores
  };
  return defaults;
}

}  // namespace flashrt_train::pi05
