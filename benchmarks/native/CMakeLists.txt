# Benchmark and probe programs: timing and what the libraries choose, no pass or fail. Built next to the tests
# (build/tests/), so one directory holds every program.
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/tests)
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
frt_train_test(probe_lm_reference_bits probe_lm_reference_bits.cpp)
frt_train_test(bench_read_rate bench_read_rate.cu)
frt_train_test(bench_device_exchange bench_device_exchange.cu)
frt_train_test(bench_share_exchange bench_share_exchange.cu)
target_include_directories(bench_step PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../../tests/native/pi05)  # host_form.h: the host's form from the environment
