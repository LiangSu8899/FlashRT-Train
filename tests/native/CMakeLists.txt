# Native tests, by what they need: kernels/ a GPU and no checkpoint; pi05/ a public π0.5 checkpoint (the reference
# gates also a reference dump, tools/hosts/openpi/dump_reference_openpi.py); lm/ a language-model checkpoint or the
# small models of tools/sandbox/make_lm_models.py. The benchmark and probe programs are in benchmarks/native/.
function(frt_train_test name)
  add_executable(${name} ${ARGN})
  target_link_libraries(${name} PRIVATE flashrt_train_native)
endfunction()

# kernels/: against host evaluations of the stated arithmetic, each with its control.
add_executable(test_backward_math kernels/test_backward_math.cpp)  # host-only: finite differences of the backward formulas
frt_train_test(test_kernels_forward kernels/test_m1_kernels.cpp)
frt_train_test(test_kernels_backward kernels/test_m2_kernels.cpp)
frt_train_test(test_adamw_torch kernels/test_adamw_torch.cpp)
frt_train_test(test_reduction_order kernels/test_reduction_order.cpp)
frt_train_test(test_attention kernels/test_attention.cpp)
frt_train_test(test_paged_attention kernels/test_paged_attention.cpp)
frt_train_test(test_stream_linear kernels/test_stream_linear.cpp)
frt_train_test(test_gated_delta kernels/test_gated_delta.cpp)
frt_train_test(test_gated_delta_backward kernels/test_gated_delta_backward.cpp)
frt_train_test(test_causal_attention kernels/test_causal_attention.cpp)
frt_train_test(test_same_sums kernels/test_same_sums.cpp)
frt_train_test(test_few_rows_linear kernels/test_few_rows_linear.cpp)
frt_train_test(test_weights_after_step kernels/test_weights_after_step.cpp)
frt_train_test(test_policy_update kernels/test_policy_update.cpp)
frt_train_test(test_inference_forms kernels/test_inference_forms.cpp)
frt_train_test(test_stated_attention kernels/test_stated_attention.cpp)
frt_train_test(test_compact_keys kernels/test_compact_keys.cpp)
frt_train_test(test_norm_schedules kernels/test_norm_schedules.cpp)
frt_train_test(test_backward_one_pass kernels/test_backward_one_pass.cpp)
frt_train_test(test_direct_rows kernels/test_direct_rows.cpp)

# pi05/: the step against the host's reference (m0 to m3), its forms, its digest, the C ABI, the policy schedule.
frt_train_test(test_weights_load pi05/test_m0_load.cpp)
frt_train_test(test_forward_reference pi05/test_m1_forward.cpp)
frt_train_test(test_backward_reference pi05/test_m2_backward.cpp)
frt_train_test(test_step_reference pi05/test_m3_step.cpp)
frt_train_test(test_activation_policy pi05/test_activation_policy.cpp)
frt_train_test(test_dynamic_text pi05/test_dynamic_text.cpp)
frt_train_test(test_partial_forms pi05/test_partial_forms.cpp)
frt_train_test(step_digest pi05/step_digest.cpp)
frt_train_test(test_width_invariance pi05/test_width_invariance.cpp)
frt_train_test(test_policy_rollout pi05/test_policy_rollout.cpp)
frt_train_test(test_absent_camera pi05/test_absent_camera.cpp)
# The C ABI against the engine's own interface (links the shared library).
add_executable(test_c_abi pi05/test_c_abi.cpp)
target_link_libraries(test_c_abi PRIVATE flashrt_train flashrt_train_native)

# lm/: the language-model policy's rollout, update, optimizer, vision tower and shares; a trajectory written and replayed.
frt_train_test(test_lm_forward lm/test_lm_forward.cpp)
frt_train_test(test_lm_decode lm/test_lm_decode.cpp)
frt_train_test(test_lm_vision lm/test_lm_vision.cpp)
frt_train_test(test_lm_update lm/test_lm_update.cpp)
frt_train_test(test_lm_optimizer lm/test_lm_optimizer.cpp)
frt_train_test(test_lm_draft lm/test_lm_draft.cpp)
frt_train_test(test_lm_shares lm/test_lm_shares.cpp)
frt_train_test(replay_trajectory lm/replay_trajectory.cpp)
frt_train_test(generate_trajectory lm/generate_trajectory.cpp)
