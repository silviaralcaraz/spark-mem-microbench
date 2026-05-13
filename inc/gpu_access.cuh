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

struct GpuLaunchConfig
{
    int grid_size = 1;
    int block_size = 256;
};

GpuLaunchConfig make_gpu_launch_config();

void gpu_initialize(uint64_t *data, size_t n, const GpuLaunchConfig &config);

uint64_t gpu_run_access(uint64_t *data,
                        size_t n,
                        AccessPattern pattern,
                        const std::vector<uint32_t> *indices_host,
                        const GpuLaunchConfig &config,
                        double *access_time_us);