cmake_minimum_required(VERSION 3.24)
project(flashrt_train_native LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  message(FATAL_ERROR "Set -DCMAKE_CUDA_ARCHITECTURES to the training GPU (80 for A100/A800 class, 90 for H100/H800 class).")
endif()
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

find_package(CUDAToolkit REQUIRED)

# The target: a card class, one directory of targets/ and one bundle per model (models/<model>/targets/<target>/). By
# default the class of the architecture the kernels are compiled for. A card of another class runs an existing target's
# choices when the target is named: -DFRT_TRAIN_TARGET=cuda_sm80 with the card's own CMAKE_CUDA_ARCHITECTURES.
if(NOT FRT_TRAIN_TARGET)
  if(CMAKE_CUDA_ARCHITECTURES STREQUAL "80")
    set(FRT_TRAIN_TARGET cuda_sm80)
  elseif(CMAKE_CUDA_ARCHITECTURES STREQUAL "90")
    set(FRT_TRAIN_TARGET cuda_sm90)
  else()
    message(FATAL_ERROR "No target for CMAKE_CUDA_ARCHITECTURES=${CMAKE_CUDA_ARCHITECTURES}: name one with -DFRT_TRAIN_TARGET=<a directory of native/targets/>.")
  endif()
endif()
set(FRT_TRAIN_TARGET ${FRT_TRAIN_TARGET} CACHE STRING "The card class the engine's choices are for: a directory of native/targets/")
if(NOT EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/targets/${FRT_TRAIN_TARGET}/target.h)
  file(GLOB FRT_TRAIN_TARGETS_BUILT RELATIVE ${CMAKE_CURRENT_SOURCE_DIR}/targets ${CMAKE_CURRENT_SOURCE_DIR}/targets/*/target.h)
  list(TRANSFORM FRT_TRAIN_TARGETS_BUILT REPLACE "/target.h" "")
  message(FATAL_ERROR "Target ${FRT_TRAIN_TARGET} is not built (native/targets/ holds: ${FRT_TRAIN_TARGETS_BUILT}). To run one of those targets' choices on this card, name it: -DFRT_TRAIN_TARGET=<target>.")
endif()
string(TOUPPER ${FRT_TRAIN_TARGET} FRT_TRAIN_TARGET_UPPER)
message(STATUS "Target: ${FRT_TRAIN_TARGET} (CUDA architecture ${CMAKE_CUDA_ARCHITECTURES})")

# cuBLAS / cuBLASLt may come from a Python wheel when the system toolkit lacks them: point FRT_TRAIN_CUBLAS_ROOT at a
# directory holding include/cublasLt.h and lib/libcublasLt.so.12.
set(FRT_TRAIN_CUBLAS_ROOT "" CACHE PATH "Directory with include/cublasLt.h and lib/libcublasLt.so.12")
if(FRT_TRAIN_CUBLAS_ROOT)
  find_library(FRT_TRAIN_CUBLASLT_LIB NAMES cublasLt libcublasLt.so.12 PATHS ${FRT_TRAIN_CUBLAS_ROOT}/lib NO_DEFAULT_PATH REQUIRED)
  find_library(FRT_TRAIN_CUBLAS_LIB NAMES cublas libcublas.so.12 PATHS ${FRT_TRAIN_CUBLAS_ROOT}/lib NO_DEFAULT_PATH REQUIRED)
  set(FRT_TRAIN_CUBLAS_INCLUDE ${FRT_TRAIN_CUBLAS_ROOT}/include)
else()
  set(FRT_TRAIN_CUBLASLT_LIB CUDA::cublasLt)
  set(FRT_TRAIN_CUBLAS_LIB CUDA::cublas)
  set(FRT_TRAIN_CUBLAS_INCLUDE ${CUDAToolkit_INCLUDE_DIRS})
endif()

# NCCL for data-parallel gradient reduction: used when found (system or a wheel at FRT_TRAIN_NCCL_ROOT); the engine
# builds without it and reports a missing communicator at run time.
set(FRT_TRAIN_NCCL_ROOT "" CACHE PATH "Directory with include/nccl.h and lib/libnccl.so.2")
if(FRT_TRAIN_NCCL_ROOT)
  find_path(FRT_TRAIN_NCCL_INCLUDE nccl.h PATHS ${FRT_TRAIN_NCCL_ROOT}/include NO_DEFAULT_PATH)
  find_library(FRT_TRAIN_NCCL_LIB NAMES nccl libnccl.so.2 PATHS ${FRT_TRAIN_NCCL_ROOT}/lib NO_DEFAULT_PATH)
else()
  find_path(FRT_TRAIN_NCCL_INCLUDE nccl.h PATHS ${CUDAToolkit_INCLUDE_DIRS} /usr/include /usr/local/cuda/include)
  find_library(FRT_TRAIN_NCCL_LIB NAMES nccl PATHS /usr/lib/x86_64-linux-gnu /usr/local/cuda/lib64)
endif()

# Model-agnostic core plus every model's step: one static library the tests, the C ABI and host bindings link.
add_library(flashrt_train_native STATIC
  core/tensor.cpp
  core/safetensors.cpp
  core/cuda_buffer.cpp
  core/call_buffers.cpp
  core/arena.cpp
  core/weights.cpp
  core/adapter.cpp
  core/blas.cpp
  core/optimizer.cpp
  core/step_graph.cpp
  core/comm.cpp
  kernels/elementwise.cu
  kernels/norm.cu
  kernels/softmax.cu
  kernels/inputs_objective.cu
  kernels/backward.cu
  kernels/optimizer.cu
  kernels/policy_fused.cu
  kernels/attention.cu
  kernels/paged_attention.cu
  kernels/gated_delta.cu
  kernels/stream_linear.cu
  kernels/few_rows_linear.cu
  kernels/decoder_rows.cu
  kernels/rows_f32.cu
  kernels/rows_f32_backward.cu
  kernels/update_head.cu
  kernels/backward_f32.cu
  kernels/gated_delta_backward.cu
  kernels/temporal.cu
  kernels/vision_attention.cu
  kernels/causal_attention.cu
  kernels/policy_update.cu
  kernels/ordered_linear.cu
  kernels/stated_attention.cu
  kernels/compact_keys.cu
  rl/value_head.cpp
  models/pi05/inputs.cpp
  models/pi05/flow_matching.cpp
  models/pi05/objectives.cpp
  models/pi05/policy_objective.cpp
  models/pi05/step.cpp
  models/pi05/policy.cpp
  models/qwen3_5/config.cpp
  models/qwen3_5/rollout.cpp
  models/qwen3_5/decode.cpp
  models/qwen3_5/draft.cpp
  models/qwen3_5/vision.cpp
  models/qwen3_5/update.cpp
  models/qwen3_5/optimizer.cpp
)
target_include_directories(flashrt_train_native PUBLIC ${CMAKE_CURRENT_SOURCE_DIR} ${FRT_TRAIN_CUBLAS_INCLUDE} ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
target_link_libraries(flashrt_train_native PUBLIC CUDA::cudart ${FRT_TRAIN_CUBLASLT_LIB} ${FRT_TRAIN_CUBLAS_LIB})
target_compile_definitions(flashrt_train_native PUBLIC FRT_TRAIN_TARGET_${FRT_TRAIN_TARGET_UPPER}=1)
target_compile_options(flashrt_train_native PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra>)
if(FRT_TRAIN_NCCL_INCLUDE AND FRT_TRAIN_NCCL_LIB)
  message(STATUS "NCCL: ${FRT_TRAIN_NCCL_LIB}")
  target_include_directories(flashrt_train_native PRIVATE ${FRT_TRAIN_NCCL_INCLUDE})
  target_compile_definitions(flashrt_train_native PRIVATE FRT_TRAIN_HAS_NCCL=1)
  target_link_libraries(flashrt_train_native PUBLIC ${FRT_TRAIN_NCCL_LIB})
else()
  message(STATUS "NCCL not found: the engine builds without a communicator")
endif()
set_target_properties(flashrt_train_native PROPERTIES CUDA_SEPARABLE_COMPILATION ON POSITION_INDEPENDENT_CODE ON)

# The C ABI (native/api/flashrt_train.h, flashrt_lm.h) as one shared library for the host bindings
# (flashrt_train/native.py, flashrt_train/lm/__init__.py).
add_library(flashrt_train SHARED api/flashrt_train.cpp api/flashrt_lm.cpp)
target_link_libraries(flashrt_train PRIVATE flashrt_train_native)
target_include_directories(flashrt_train PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
set_target_properties(flashrt_train PROPERTIES OUTPUT_NAME flashrt_train)

# The framework-free runtime and one executable per model built from it (apps/train_<model>): they reach the engine
# through the C ABI of the shared library alone, like any other host.
find_package(Threads REQUIRED)
add_library(flashrt_train_runtime STATIC runtime/json.cpp runtime/batches.cpp runtime/state.cpp)
target_include_directories(flashrt_train_runtime PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(flashrt_train_runtime PUBLIC flashrt_train Threads::Threads)
target_compile_options(flashrt_train_runtime PRIVATE -Wall -Wextra)
set_target_properties(flashrt_train_runtime PROPERTIES POSITION_INDEPENDENT_CODE ON)
add_executable(train_pi05 ${CMAKE_CURRENT_SOURCE_DIR}/../apps/train_pi05/main.cpp)
target_link_libraries(train_pi05 PRIVATE flashrt_train_runtime)
target_compile_options(train_pi05 PRIVATE -Wall -Wextra)

option(FRT_TRAIN_BUILD_TESTS "Build the native tests and benchmarks" ON)
if(FRT_TRAIN_BUILD_TESTS)
  add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/../tests/native ${CMAKE_CURRENT_BINARY_DIR}/tests)
  add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/../benchmarks/native ${CMAKE_CURRENT_BINARY_DIR}/benchmarks)
endif()
