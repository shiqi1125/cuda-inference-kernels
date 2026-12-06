cmake_minimum_required(VERSION 3.24)
project(cuda_inference_kernels LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)
if(NOT CMAKE_CUDA_ARCHITECTURES)
  # Ampere and Ada; WMMA and cp.async need sm_80+ for the fast path.
  set(CMAKE_CUDA_ARCHITECTURES 80 86 89)
endif()
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

find_package(CUDAToolkit REQUIRED)

add_library(ck_kernels STATIC
  csrc/gemm/gemm_fp32.cu
  csrc/gemm/gemm_wmma.cu
  csrc/attention/flash_attention.cu)
target_include_directories(ck_kernels PUBLIC csrc)
target_compile_options(ck_kernels PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:--use_fast_math -lineinfo>)

add_executable(bench_gemm bench/bench_gemm.cu)
target_link_libraries(bench_gemm PRIVATE ck_kernels CUDA::cublas)
