# Target cuda_sm89: the CUDA architecture its kernels are compiled for (native SASS, no forward-compatible PTX run).
set(FRT_TRAIN_TARGET_CUDA_ARCH 89)

# Ada (sm_89) has no wgmma and no TMA, so this target builds the shared kernels only: no CUTLASS, and
# no target-specialized kernel sources. The cuda_sm90 wgmma path is architecture-specific (sm_90a) and
# does not compile or run here; nothing is inherited from it.
