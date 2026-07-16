cmake_minimum_required(VERSION 3.22)

project(cuda_memory_bench LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

find_package(CUDAToolkit REQUIRED) # GPU kernels
find_package(OpenMP REQUIRED) # CPU multithreading

add_library(cuda_memory_bench_core
    src/bench_config.cpp
    src/bench_launcher.cpp
    src/cpu_access.cpp
    src/csv_writer.cpp
    src/gpu_access.cu
    src/mem_backends.cpp
    src/mem_info.cpp
    src/utils.cpp
    src/transfer_bench.cpp
)

target_include_directories(cuda_memory_bench_core PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/inc
    ${CUDAToolkit_INCLUDE_DIRS}
)

target_link_libraries(cuda_memory_bench_core PUBLIC
    CUDA::cudart
    OpenMP::OpenMP_CXX
)

target_compile_options(cuda_memory_bench_core PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-O3>
    $<$<COMPILE_LANGUAGE:CXX>:-O3>
)

set_target_properties(cuda_memory_bench_core PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
)

add_executable(cuda_memory_bench
    src/main.cpp
)

target_link_libraries(cuda_memory_bench PRIVATE
    cuda_memory_bench_core
)