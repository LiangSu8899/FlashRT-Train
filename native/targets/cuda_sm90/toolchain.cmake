# Target cuda_sm90: the CUDA architecture its kernels are compiled for (native SASS, no forward-compatible PTX run).
set(FRT_TRAIN_TARGET_CUDA_ARCH 90)

# Optional: Hopper (wgmma) kernels of this target, built with CUTLASS 3.x / CuTe headers. FRT_TRAIN_CUTLASS_DIR names a
# CUTLASS source tree (its include/ holds cute/); left empty, the target builds without them and the shared kernels run.
set(FRT_TRAIN_CUTLASS_DIR "" CACHE PATH "CUTLASS 3.x source tree for the cuda_sm90 wgmma kernels (optional)")
if(FRT_TRAIN_CUTLASS_DIR)
  if(NOT EXISTS ${FRT_TRAIN_CUTLASS_DIR}/include/cute/tensor.hpp)
    message(FATAL_ERROR "FRT_TRAIN_CUTLASS_DIR=${FRT_TRAIN_CUTLASS_DIR} has no include/cute/tensor.hpp")
  endif()
  set(FRT_TRAIN_TARGET_CUTLASS_INCLUDE ${FRT_TRAIN_CUTLASS_DIR}/include)
  # wgmma needs the architecture-specific sm_90a; these sources compile for it alone (native SASS for sm_90 devices)
  set(FRT_TRAIN_TARGET_WGMMA_SOURCES kernels/vision_attention/cuda_sm90/vision_attention_forward_bf16_cuda_sm90.cu)
  set(FRT_TRAIN_TARGET_WGMMA_ARCH 90a)
endif()
