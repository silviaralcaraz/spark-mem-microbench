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

bench::data_t gpu_read_cpu_written(bench::data_t* data,
                                    size_t n,
                                    const GPULaunchConfig& config,
                                    double* access_time_us);

bench::data_t gpu_run_access(
    bench::data_t* data,
    size_t n,
    AccessPattern pattern,
    AccessOp op,
    const std::vector<bench::index_t>* indices_host,
    const GPULaunchConfig& config,
    double* access_time_us
);