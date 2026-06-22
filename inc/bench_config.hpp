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
#include <algorithm>
#include <sstream>

#include "bench_types.hpp"
#include "utils.hpp"

struct ExperimentCase
{
    MemAllocator allocator;
    AccessDevice device;
    AccessPattern pattern;
    TouchMode touch_mode;
    ManagedPolicy managed_policy;
    DataType data_type;
    size_t size_bytes;
    uint64_t random_seed = bench::DEFAULT_RANDOM_SEED;
};

std::vector<size_t> default_sizes();
std::vector<MemAllocator> default_allocators();
std::vector<AccessDevice> default_devices();
std::vector<AccessPattern> default_patterns();
std::vector<TouchMode> default_touch_modes();
std::vector<ManagedPolicy> default_managed_policies();
std::vector<DataType> default_data_types();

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

    std::vector<DataType> data_types = {
        DataType::Int64        // default, backward compatible with current uint64_t
        // DataType::Float32, // add if needed (future exps)
        // DataType::Float64,
    };

    std::vector<MemAllocator> allocators = {
        MemAllocator::Malloc,
        MemAllocator::CudaMalloc,
        MemAllocator::CudaMallocManaged,
        MemAllocator::CudaHostAlloc,
        MemAllocator::MallocPlusCudaHostRegistered};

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

    bool dry_run = false;
    bool verbose = false;

    ArchitectureType arch = ArchitectureType::Spark;  // Default to Spark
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

// Single-value parsers
MemAllocator parse_allocator(const std::string &value);
AccessDevice parse_access_device(const std::string &value);
AccessPattern parse_access_pattern(const std::string &value);
TouchMode parse_touch_mode(const std::string &value);
ManagedPolicy parse_managed_policy(const std::string &value);
size_t parse_size_bytes(const std::string &value);
ArchitectureType parse_architecture(const std::string &value);
DataType parse_data_type(const std::string &value);

// List parsers
std::vector<MemAllocator> parse_allocator_list(const std::string &value);
std::vector<AccessDevice> parse_device_list(const std::string &value);
std::vector<AccessPattern> parse_pattern_list(const std::string &value);
std::vector<TouchMode> parse_touch_list(const std::string &value);
std::vector<ManagedPolicy> parse_managed_policy_list(const std::string &value);
std::vector<size_t> parse_size_list(const std::string &value);
std::vector<DataType> parse_data_type_list(const std::string &value);
std::vector<std::string> split_csv_list(const std::string &value);