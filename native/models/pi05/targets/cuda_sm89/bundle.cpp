// pi05 on cuda_sm89: the bundle's defaults (see models/pi05/bundle.h).
#include "models/pi05/bundle.h"

#include "targets/cuda_sm89/device.h"

namespace flashrt_train::pi05 {

const BundleDefaults& bundle_defaults() {
  static const BundleDefaults defaults{
      target::kId,
      /*fused_gate_up=*/true,
      /*fused_temporal_attention=*/true,
      /*fused_vision_attention=*/true,
      /*padded_key_extent=*/true,  // an odd key count leaves cuBLASLt narrow-alignment kernels
      /*aligned_key_pitch=*/true,
      // Not copied from either published target: cuda_sm80 says false and cuda_sm90 says true, each
      // because that machine's host SigLIP attention lands on a different SDPA backend. On Ada the
      // backend is decided by measurement, so this starts at the eager rounding points (false) and is
      // re-priced by the vision-attention comparison against the host's dump on this device.
      /*vision_fp32_scores=*/false,
      /*vision_attention_forward=*/nullptr,  // no target-specialized kernel: Ada has no wgmma
  };
  return defaults;
}

}  // namespace flashrt_train::pi05
