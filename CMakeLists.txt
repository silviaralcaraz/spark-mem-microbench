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
    src/pointer_chase_info.cpp
    src/gpu_access.cu
    src/mem_backends.cpp
    src/host_mapping.cpp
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

option(BUILD_TESTING "Build pointer-chase correctness tests" OFF)
if(BUILD_TESTING)
    enable_testing()
    add_executable(host_mapping_test tests/host_mapping_test.cpp)
    target_link_libraries(host_mapping_test PRIVATE cuda_memory_bench_core)
    add_test(NAME host_mapping COMMAND host_mapping_test)
    add_executable(pointer_chase_test tests/pointer_chase_test.cpp)
    target_link_libraries(pointer_chase_test PRIVATE cuda_memory_bench_core)
    add_test(NAME pointer_chase COMMAND pointer_chase_test)
    set_tests_properties(pointer_chase PROPERTIES SKIP_RETURN_CODE 77)
    find_package(Python3 COMPONENTS Interpreter)
    if(Python3_Interpreter_FOUND)
        add_test(NAME explicit_copy_cli
            COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_explicit_copy_cli.py
                    $<TARGET_FILE:cuda_memory_bench>)
        add_test(NAME pointer_chase_cli
            COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_pointer_chase_cli.py
                    $<TARGET_FILE:cuda_memory_bench>)
    endif()
endif()
