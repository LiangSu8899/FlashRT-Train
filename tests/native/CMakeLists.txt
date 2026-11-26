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
frt_train_test(test_paged_attention test_paged_attention.cpp)
frt_train_test(test_stream_linear test_stream_linear.cpp)
frt_train_test(test_gated_delta test_gated_delta.cpp)
frt_train_test(test_gated_delta_backward test_gated_delta_backward.cpp)
frt_train_test(test_causal_attention test_causal_attention.cpp)
frt_train_test(test_lm_forward test_lm_forward.cpp)
frt_train_test(replay_trajectory replay_trajectory.cpp)
frt_train_test(test_lm_decode test_lm_decode.cpp)
frt_train_test(test_lm_vision test_lm_vision.cpp)
frt_train_test(test_lm_update test_lm_update.cpp)
frt_train_test(test_lm_optimizer test_lm_optimizer.cpp)
frt_train_test(test_lm_draft test_lm_draft.cpp)
frt_train_test(test_lm_shares test_lm_shares.cpp)
frt_train_test(generate_trajectory generate_trajectory.cpp)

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
frt_train_test(bench_policy_attention bench_policy_attention.cpp)
frt_train_test(probe_batched_gemm probe_batched_gemm.cpp)
frt_train_test(probe_row_invariance probe_row_invariance.cpp)
frt_train_test(probe_pinned_gemm probe_pinned_gemm.cpp)
frt_train_test(bench_lm_reference bench_lm_reference.cpp)
frt_train_test(bench_read_rate bench_read_rate.cu)
frt_train_test(bench_device_exchange bench_device_exchange.cu)
frt_train_test(test_width_invariance test_width_invariance.cpp)
frt_train_test(test_policy_rollout test_policy_rollout.cpp)
