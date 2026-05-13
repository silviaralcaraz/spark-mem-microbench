/**
 * @file bench_config.hpp
 * @author Silvia 
 * @brief 
 * @version 0.1
 * @date 13-05-2026
 * 
 * @copyright Copyright (c) 2026
 * 
 */
#pragma once

#include "bench_types.hpp"

#include <string>
#include <vector>
#include <cstdlib>
#include <iostream>
#include <stdexcept>

struct BenchmarkConfig {
    int warmup = 5;
    int reps = 10;
    std::string output_csv = "results.csv";

    std::vector<size_t> sizes = {
        4ull * 1024,
        64ull * 1024,
        1ull * 1024 * 1024,
        16ull * 1024 * 1024,
        256ull * 1024 * 1024,
        1ull * 1024 * 1024 * 1024
    };

    std::vector<MemAllocator> allocators = {
        MemAllocator::Malloc,
        MemAllocator::CudaMalloc,
        MemAllocator::CudaMallocManaged
    };

    std::vector<AccessDevice> devices = {
        AccessDevice::CPU,
        AccessDevice::GPU
    };

    std::vector<AccessPattern> patterns = {
        AccessPattern::SequentialWrite,
        AccessPattern::SequentialRead,
        AccessPattern::RandomRead
    };

    std::vector<TouchMode> touch_modes = {
        TouchMode::Cold,
        TouchMode::Warm
    };

    std::vector<ManagedPolicy> managed_policies = {
        ManagedPolicy::NotApplicable,
        ManagedPolicy::NoPrefetch,
        ManagedPolicy::PrefetchToCPU,
        ManagedPolicy::PrefetchToGPU
    };
};

void print_help(const char* program_name);

BenchmarkConfig parse_args(int argc, char** argv);