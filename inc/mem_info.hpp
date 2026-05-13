/**
 * @file mem_info.hpp
 * @author Silvia 
 * @brief 
 * @version 0.1
 * @date 13-05-2026
 * 
 * @copyright Copyright (c) 2026
 * 
 */
#pragma once

#include <cuda_runtime.h>
#include <fstream>
#include <string>

#include "bench_types.hpp"

SparkMemoryInfo read_spark_memory_info();
CudaMemoryInfo read_cuda_memory_info();