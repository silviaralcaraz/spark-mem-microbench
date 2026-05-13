/**
 * @file bench_launcher.hpp
 * @author Silvia 
 * @brief 
 * @version 0.1
 * @date 13-05-2026
 * 
 * @copyright Copyright (c) 2026
 * 
 */
#pragma once

#include "bench_config.hpp"
#include "cpu_access.hpp"
#include "csv_writer.hpp"
#include "cuda_check.hpp"
#include "gpu_access.cuh"
#include "mem_backends.hpp"
#include "mem_info.hpp"
#include "timing.hpp"
#include "utils.hpp"

#include <algorithm>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <vector>

BenchmarkRow run_one(MemAllocator allocator,
                     AccessDevice device,
                     AccessPattern pattern,
                     TouchMode touch_mode,
                     ManagedPolicy managed_policy,
                     size_t bytes,
                     int repetition,
                     bool warmup);

void run_benchmark(const BenchmarkConfig& config);