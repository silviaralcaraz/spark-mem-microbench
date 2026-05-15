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

#include <string>
#include <vector>
#include <cstdlib>
#include <iostream>
#include <stdexcept>

#include "bench_types.hpp"
#include "utils.hpp"

struct ExperimentCase
{
    MemAllocator allocator;
    AccessDevice device;
    AccessPattern pattern;
    TouchMode touch_mode;
    ManagedPolicy managed_policy;
    size_t size_bytes;
    uint64_t random_seed = bench::DEFAULT_RANDOM_SEED;
};

struct BenchmarkConfig
{
    int warmup = 5;
    int reps = 10;
    std::string output_csv = "results.csv";

    uint64_t random_seed = bench::DEFAULT_RANDOM_SEED;

    std::vector<size_t> sizes = {
        4ull * bench::KiB,
        64ull * bench::KiB,
        1ull * bench::MiB,
        16ull * bench::MiB,
        256ull * bench::MiB,
        1ull * bench::GiB};

    std::vector<MemAllocator> allocators = {
        MemAllocator::Malloc,
        MemAllocator::CudaMalloc,
        MemAllocator::CudaMallocManaged};

    std::vector<AccessDevice> devices = {
        AccessDevice::CPU,
        AccessDevice::GPU};

    std::vector<AccessPattern> patterns = {
        AccessPattern::SequentialWrite,
        AccessPattern::SequentialRead,
        AccessPattern::RandomRead};

    std::vector<TouchMode> touch_modes = {
        TouchMode::Cold,
        TouchMode::Warm};

    std::vector<ManagedPolicy> managed_policies = {
        ManagedPolicy::NotApplicable,
        ManagedPolicy::NoPrefetch,
        ManagedPolicy::PrefetchToCPU,
        ManagedPolicy::PrefetchToGPU};
};

/**
 * @brief Function to print help message and exit.
 *
 * @param program_name
 */
void print_help(const char *program_name);

/**
 * @brief Function to parse command-line arguments and create a benchmark configuration.
 *
 * @param argc
 * @param argv
 * @return BenchmarkConfig
 */
BenchmarkConfig parse_args(int argc, char **argv);

/**
 * @brief Function to validate the benchmark configuration.
 * @return std::runtime_error if invalid.
 * @param config
 */
void validate_config(const BenchmarkConfig &config);

/**
 * @brief Function to generate experiment cases based on the benchmark configuration.
 *
 * @param config
 * @return std::vector<ExperimentCase>
 */
std::vector<ExperimentCase> generate_experiment_cases(const BenchmarkConfig &config);
