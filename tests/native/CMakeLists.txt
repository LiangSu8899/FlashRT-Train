# Native tests and benchmarks. Kernel-level tests need a GPU and no checkpoint; the reference gates need a public π0.5
# checkpoint and a reference dump (tools/dump_reference.py); the benchmarks need only the checkpoint.
function(frt_train_test name)
  add_executable(${name} ${ARGN})
  target_link_libraries(${name} PRIVATE flashrt_train_native)
endfunction()

# Host-only: finite-difference check of the backward formulas.
add_executable(test_backward_math test_backward_math.cpp)

# Kernel level (GPU, no checkpoint).
frt_train_test(test_kernels_forward test_m1_kernels.cpp)
frt_train_test(test_kernels_backward test_m2_kernels.cpp)
frt_train_test(test_adamw_torch test_adamw_torch.cpp)
frt_train_test(test_reduction_order test_reduction_order.cpp)
frt_train_test(test_attention test_attention.cpp)

# Checkpoint level.
frt_train_test(test_weights_load test_m0_load.cpp)
frt_train_test(test_forward_reference test_m1_forward.cpp)
frt_train_test(test_backward_reference test_m2_backward.cpp)
frt_train_test(test_step_reference test_m3_step.cpp)
frt_train_test(test_activation_policy test_activation_policy.cpp)
frt_train_test(test_dynamic_text test_dynamic_text.cpp)
frt_train_test(test_partial_forms test_partial_forms.cpp)
frt_train_test(step_digest step_digest.cpp)
# The C ABI against the engine's own interface (links the shared library).
add_executable(test_c_abi test_c_abi.cpp)
target_link_libraries(test_c_abi PRIVATE flashrt_train flashrt_train_native)

# Benchmarks and probes.
frt_train_test(bench_step bench_step.cpp)
frt_train_test(bench_gemm bench_gemm.cpp)
frt_train_test(bench_gemm_fp8 bench_gemm_fp8.cpp)
frt_train_test(bench_adamw bench_adamw.cu)
frt_train_test(bench_softmax bench_softmax.cpp)
frt_train_test(bench_row_reduce bench_row_reduce.cpp)
frt_train_test(bench_vision_attention bench_vision_attention.cpp)
frt_train_test(probe_batched_gemm probe_batched_gemm.cpp)

# Target-specialized kernels against the shared ones (tests/native/targets/<target>/), where the build has them.
if(FRT_TRAIN_TARGET_WGMMA_SOURCES AND FRT_TRAIN_TARGETS STREQUAL "cuda_sm90")
  frt_train_test(test_vision_attention_cuda_sm90 targets/cuda_sm90/test_vision_attention_cuda_sm90.cpp)
endif()
