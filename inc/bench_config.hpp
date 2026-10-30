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

/* Structs with definitions of predefined experiments */
struct SingleDeviceSpec
{
    AccessDevice device;
    AccessPattern pattern;
    AccessOp op;
    TouchMode touch_mode;
    ManagedPolicy managed_policy;
};

struct ProducerConsumerSpec
{
    AccessDevice producer;
    AccessDevice consumer;
    AccessPattern consumer_pattern;
};

struct ExplicitCopySpec
{
    CopyDirection direction;
    CopyBufferMode buffer_mode = CopyBufferMode::Pretouched;
    AccessPattern consumer_pattern = AccessPattern::Sequential;
};


/* Struct which contains the experiment info */
struct ExperimentCase
{
    ExperimentMode mode;
    MemAllocator allocator;
    size_t size_bytes;
    uint64_t random_seed = bench::DEFAULT_RANDOM_SEED;
    uint32_t cpu_threads = 0;
    uint32_t access_repeats = 1;
    RandomKernel random_kernel = RandomKernel::NotApplicable;
    size_t pointer_chase_chains = 0; // 0 selects the device-specific default.
    PointerChaseLayout pointer_chase_layout = PointerChaseLayout::Global;
    size_t pointer_chase_chunk_size = 256 * bench::MiB;
    CpuReadKernel cpu_read_kernel = CpuReadKernel::NotApplicable;

    SingleDeviceSpec single_device{};
    ProducerConsumerSpec producer_consumer{};
    ExplicitCopySpec explicit_copy{};
};

std::vector<size_t> default_sizes();
std::vector<MemAllocator> default_allocators();
std::vector<AccessDevice> default_devices();
std::vector<ExperimentMode> default_modes();
std::vector<AccessPattern> default_access_patterns();
std::vector<AccessOp> default_access_ops();
std::vector<CopyDirection> default_copy_directions();
std::vector<TouchMode> default_touch_modes();
std::vector<ManagedPolicy> default_managed_policies();

struct BenchmarkConfig
{
    // The default config runs the exp 4 times
    int warmup = 1; // the first is a warmup to initialize the system (discarded)
    int reps = 3; // and the rest are the real measurements
    std::string output_csv = "results.csv";
    std::string pointer_chase_info_output;

    uint64_t random_seed = bench::DEFAULT_RANDOM_SEED;

    std::vector<ExperimentMode> modes = {
        ExperimentMode::SingleDevice,
        ExperimentMode::ProducerConsumer,
        ExperimentMode::ExplicitCopy};

    std::vector<size_t> sizes = { // default size is 512 MiB
        // 4ull * bench::KiB,
        // 64ull * bench::KiB,
        // 1ull * bench::MiB,
        //4ull * bench::MiB,
        //12ull * bench::MiB,
        //256ull * bench::MiB,
        512ull * bench::MiB,
        //1ull * bench::GiB,
        // 10ull * bench::GiB,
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

    std::vector<AccessDevice> producers = {
        AccessDevice::CPU,
        AccessDevice::GPU};

    std::vector<AccessDevice> consumers = {
        AccessDevice::CPU,
        AccessDevice::GPU};
    std::vector<RandomKernel> random_kernels = {RandomKernel::Shuffle};

    std::vector<AccessPattern> access_patterns = {
        AccessPattern::Sequential,
        AccessPattern::Random};
    bool access_pattern_filter_set = false;

    std::vector<AccessOp> access_ops = {
        AccessOp::Read,
        AccessOp::Write};
    bool access_op_filter_set = false;

    std::vector<CopyDirection> copy_directions = {
        CopyDirection::H2D,
        CopyDirection::D2H,
        CopyDirection::RoundTrip};
    bool copy_direction_filter_set = false;
    std::vector<CopyBufferMode> copy_buffer_modes = {
        CopyBufferMode::Cold, CopyBufferMode::Pretouched, CopyBufferMode::Pinned};


    std::vector<TouchMode> touch_modes = {
        TouchMode::Cold,
        TouchMode::Warm};

    std::vector<ManagedPolicy> managed_policies = {
        ManagedPolicy::NotApplicable,
        ManagedPolicy::NoPrefetch,
        ManagedPolicy::PrefetchToCPU,
        ManagedPolicy::PrefetchToGPU};

    std::vector<uint32_t> cpu_threads = {1};
    std::vector<uint32_t> access_repeats = {1};
    size_t pointer_chase_chains = 0; // 0 selects the device-specific default.
    PointerChaseLayout pointer_chase_layout = PointerChaseLayout::Global;
    size_t pointer_chase_chunk_size = 256 * bench::MiB;
    CpuReadKernel cpu_read_kernel = CpuReadKernel::Scalar;

    bool dry_run = false;
    bool verbose = false;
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
ExperimentMode parse_experiment_mode(const std::string &value);
AccessPattern parse_clean_access_pattern(const std::string &value);
AccessOp parse_access_op(const std::string &value);
CopyDirection parse_copy_direction(const std::string &value);
std::vector<CopyBufferMode> parse_copy_buffer_mode_list(const std::string &value);
MemAllocator parse_allocator(const std::string &value);
AccessDevice parse_access_device(const std::string &value);
TouchMode parse_touch_mode(const std::string &value);
RandomKernel parse_random_kernel(const std::string &value);
PointerChaseLayout parse_pointer_chase_layout(const std::string &value);
ManagedPolicy parse_managed_policy(const std::string &value);
CpuReadKernel parse_cpu_read_kernel(const std::string &value);
size_t parse_size_bytes(const std::string &value);
std::vector<RandomKernel> parse_random_kernel_list(const std::string &value);
std::vector<uint32_t> parse_cpu_threads_list(const std::string &value);
std::vector<uint32_t> parse_access_repeats_list(const std::string &value);

// List parsers
std::vector<ExperimentMode> parse_mode_list(const std::string &value);
std::vector<AccessPattern> parse_clean_access_pattern_list(const std::string &value);
std::vector<AccessOp> parse_access_op_list(const std::string &value);
std::vector<CopyDirection> parse_copy_direction_list(const std::string &value);
std::vector<MemAllocator> parse_allocator_list(const std::string &value);
std::vector<AccessDevice> parse_device_list(const std::string &value);
std::vector<TouchMode> parse_touch_list(const std::string &value);
std::vector<ManagedPolicy> parse_managed_policy_list(const std::string &value);
std::vector<size_t> parse_size_list(const std::string &value);
std::vector<std::string> split_csv_list(const std::string &value);

// Case classification helpers
std::string access_label_for_case(const ExperimentCase &exp);
bool is_read_case(const ExperimentCase &exp);
bool is_write_case(const ExperimentCase &exp);
bool is_transfer_case(const ExperimentCase &exp);
bool is_producer_consumer_case(const ExperimentCase &exp);
AccessDevice access_device_for_case(const ExperimentCase &exp);
TouchMode touch_mode_for_case(const ExperimentCase &exp);
ManagedPolicy managed_policy_for_case(const ExperimentCase &exp);
