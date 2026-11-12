cmake_minimum_required(VERSION 3.24)

# The training target <vendor>_<arch> (docs/LAYOUT.md): its toolchain under targets/<target>/, the pi05 bundle under
# models/pi05/targets/<target>/. FRT_TRAIN_TARGETS names one target; left empty it follows CMAKE_CUDA_ARCHITECTURES.
set(FRT_TRAIN_TARGETS "" CACHE STRING "the training target: cuda_sm80, cuda_sm89 or cuda_sm90 (one per build)")
if(NOT FRT_TRAIN_TARGETS AND DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(FRT_TRAIN_TARGETS "cuda_sm${CMAKE_CUDA_ARCHITECTURES}")
endif()
if(NOT FRT_TRAIN_TARGETS)
  message(FATAL_ERROR "Set -DFRT_TRAIN_TARGETS=<target> (cuda_sm80 for A100/A800 class, cuda_sm89 for Ada, cuda_sm90 for H100/H800 class).")
endif()
if(NOT EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/targets/${FRT_TRAIN_TARGETS}/toolchain.cmake)
  message(FATAL_ERROR "No target ${FRT_TRAIN_TARGETS} under native/targets/ (one target per build).")
endif()
include(${CMAKE_CURRENT_SOURCE_DIR}/targets/${FRT_TRAIN_TARGETS}/toolchain.cmake)
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES ${FRT_TRAIN_TARGET_CUDA_ARCH})
elseif(NOT CMAKE_CUDA_ARCHITECTURES STREQUAL FRT_TRAIN_TARGET_CUDA_ARCH)
  message(FATAL_ERROR "CMAKE_CUDA_ARCHITECTURES=${CMAKE_CUDA_ARCHITECTURES} does not match target ${FRT_TRAIN_TARGETS} (${FRT_TRAIN_TARGET_CUDA_ARCH}).")
endif()
message(STATUS "FlashRT-Train target: ${FRT_TRAIN_TARGETS} (CUDA architecture ${CMAKE_CUDA_ARCHITECTURES})")

project(flashrt_train_native LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

find_package(CUDAToolkit REQUIRED)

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

# The build's identity (commit, uncommitted changes, CUDA architectures), regenerated at every build: core/build_info.h.
add_custom_target(flashrt_train_build_info ALL
  COMMAND ${CMAKE_COMMAND} -DSRC=${CMAKE_CURRENT_SOURCE_DIR}/.. -DOUT=${CMAKE_CURRENT_BINARY_DIR}/generated/build_info_gen.h
          "-DARCHS=${CMAKE_CUDA_ARCHITECTURES}" "-DTARGET=${FRT_TRAIN_TARGETS}" -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/build_info.cmake
  BYPRODUCTS ${CMAKE_CURRENT_BINARY_DIR}/generated/build_info_gen.h
  COMMENT "build info")

# Model-agnostic core plus every model's step: one static library the tests, the C ABI and host bindings link.
add_library(flashrt_train_native STATIC
  core/build_info.cu
  core/tensor.cpp
  core/safetensors.cpp
  core/cuda_buffer.cpp
  core/arena.cpp
  core/weights.cpp
  core/adapter.cpp
  core/blas.cpp
  core/optimizer.cpp
  core/step_graph.cpp
  core/comm.cpp
  kernels/kernels.cu
  kernels/attention.cu
  kernels/temporal.cu
  kernels/vision_attention.cu
  models/pi05/inputs.cpp
  models/pi05/flow_matching.cpp
  models/pi05/objectives.cpp
  models/pi05/step.cpp
  models/pi05/targets/${FRT_TRAIN_TARGETS}/bundle.cpp
)
target_include_directories(flashrt_train_native PUBLIC ${CMAKE_CURRENT_SOURCE_DIR} ${FRT_TRAIN_CUBLAS_INCLUDE} ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
if(FRT_TRAIN_TARGET_WGMMA_SOURCES)
  # the target's wgmma kernels: their own object library, compiled for the architecture-specific variant
  message(STATUS "Target wgmma kernels: ${FRT_TRAIN_TARGET_WGMMA_SOURCES} (sm_${FRT_TRAIN_TARGET_WGMMA_ARCH}, CUTLASS ${FRT_TRAIN_TARGET_CUTLASS_INCLUDE})")
  add_library(flashrt_train_target_wgmma OBJECT ${FRT_TRAIN_TARGET_WGMMA_SOURCES})
  set_target_properties(flashrt_train_target_wgmma PROPERTIES CUDA_ARCHITECTURES ${FRT_TRAIN_TARGET_WGMMA_ARCH} POSITION_INDEPENDENT_CODE ON
                                                             CUDA_SEPARABLE_COMPILATION OFF)
  target_include_directories(flashrt_train_target_wgmma PRIVATE ${CMAKE_CURRENT_SOURCE_DIR} ${FRT_TRAIN_TARGET_CUTLASS_INCLUDE})
  target_compile_definitions(flashrt_train_target_wgmma PRIVATE CUTE_SM90_EXTENDED_MMA_SHAPES_ENABLED NDEBUG)
  target_compile_options(flashrt_train_target_wgmma PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>)
  target_sources(flashrt_train_native PRIVATE $<TARGET_OBJECTS:flashrt_train_target_wgmma>)
  target_compile_definitions(flashrt_train_native PRIVATE FRT_TRAIN_HAS_CUTLASS=1)
endif()
target_include_directories(flashrt_train_native PRIVATE ${CMAKE_CURRENT_BINARY_DIR}/generated)
add_dependencies(flashrt_train_native flashrt_train_build_info)
target_link_libraries(flashrt_train_native PUBLIC CUDA::cudart ${FRT_TRAIN_CUBLASLT_LIB} ${FRT_TRAIN_CUBLAS_LIB})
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

# The C ABI (native/api/flashrt_train.h) as one shared library for the host bindings (flashrt_train/native.py).
add_library(flashrt_train SHARED api/flashrt_train.cpp)
target_link_libraries(flashrt_train PRIVATE flashrt_train_native)
target_include_directories(flashrt_train PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
set_target_properties(flashrt_train PROPERTIES OUTPUT_NAME flashrt_train)

option(FRT_TRAIN_BUILD_TESTS "Build the native tests and benchmarks" ON)
if(FRT_TRAIN_BUILD_TESTS)
  add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/../tests/native ${CMAKE_CURRENT_BINARY_DIR}/tests)
endif()
