/**
 * @file gpu_access.cuh
 * @author Silvia
 * @brief
 * @version 0.1
 * @date 13-05-2026
 *
 * @copyright Copyright (c) 2026
 *
 */
#pragma once

#include <algorithm>
#include <stdexcept>
#include <cstddef>
#include <cstdint>
#include <vector>
#include "bench_types.hpp"
#include "random_access.hpp"
#include "cuda_check.hpp"

struct GPULaunchConfig
{
    int grid_size = 1;
    int block_size = 256;
};

GPULaunchConfig make_gpu_launch_config();

void gpu_initialize(bench::data_t* data,
                    size_t n,
                    const GPULaunchConfig& config);

void gpu_initialize_timed(bench::data_t* data,
                          size_t n,
                          const GPULaunchConfig& config,
                          double* elapsed_time_us);

// Thrash a buffer larger than the device L2 cache and report only the
// cache-thrashing kernel time. This approximates a cold GPU-cache state;
// CUDA does not expose a general-purpose L2 flush API.
void gpu_flush_cache_timed(const GPULaunchConfig& config,
                           double* elapsed_time_us);

bench::data_t gpu_run_access(
    bench::data_t* data,
    size_t n,
    AccessPattern pattern,
    AccessOp op,
    uint32_t access_repeats,
    const RandomAccessPlan* random_plan,
    const GPULaunchConfig& config,
    double* access_time_us,
    double* kernel_time_us = nullptr
);
