/**
 * @file bench_types.hpp
 * @author Silvia
 * @brief
 * @version 0.1
 * @date 13-05-2026
 *
 * @copyright Copyright (c) 2026
 *
 */
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

#include "constants.hpp"
#include "host_mapping.hpp"

enum class ExperimentMode
{
    SingleDevice,
    ProducerConsumer,
    ExplicitCopy
};

enum class AccessPattern
{
    Sequential,
    Random
};

enum class RandomKernel
{
    NotApplicable,
    Shuffle,
    PointerChase
};

enum class PointerChaseLayout
{
    Global,
    ChunkedConcurrent,
    ChunkedSerial
};
enum class AccessOp
{
    Read,
    Write
};

// Explicit copy experiments (used for comparison with UM accesses)
enum class CopyDirection
{
    H2D,
    D2H,
    RoundTrip,
    H2DThenGPURead
};

enum class CopyBufferMode
{
    Cold,
    Pretouched,
    Pinned
};

enum class MemAllocator
{
    Malloc,
    CudaMalloc,
    CudaMallocManaged,
    CudaHostAlloc,
    MallocPlusCudaHostRegistered,
    MmapSmall,
    MmapTHP
};

enum class AccessDevice
{
    CPU,
    GPU
};

enum class TouchMode
{
    Cold,
    Warm
};

enum class ManagedPolicy
{
    NotApplicable,
    NoPrefetch,
    PrefetchToCPU,
    PrefetchToGPU
};

enum class CpuReadKernel
{
    NotApplicable,
    Scalar,
    CacheAware
};

struct SparkMemoryInfo
{
    long mem_available_kb = -1;
    long swap_free_kb = -1;
    long huge_pages_total = -1;
    long huge_pages_free = -1;
    long huge_page_size_kb = -1;

    long estimated_allocatable_kb() const;
};

struct CudaMemoryInfo
{
    size_t free_bytes = 0;
    size_t total_bytes = 0;
};

///////////////////////////////////////////////////////////////////////////////
/*
 transfer_h2d:
  h2d_time_us = measured H2D copy time
  d2h_time_us = 0
  access_time_us = h2d_time_us

transfer_d2h:
  h2d_time_us = 0
  d2h_time_us = measured D2H copy time
  access_time_us = d2h_time_us

transfer_roundtrip:
  h2d_time_us = measured H2D copy time
  d2h_time_us = measured D2H copy time
  access_time_us = h2d_time_us + d2h_time_us

transfer_h2d_gpu_read:
  producer_time_us = measured CPU source initialization time
  h2d_time_us = measured H2D copy time
  consumer_time_us = measured GPU read time
  end_to_end_time_us = producer + H2D + consumer phase
*/
////////////////////////////////////////////////////////////////////////////////
struct BenchmarkRow
{
    std::string experiment_mode;
    std::string allocator;
    std::string access_device;
    std::string random_kernel = "not_applicable";
    std::string access_pattern;
    std::string touch_mode;
    std::string managed_policy;
    std::string copy_buffer_mode = "not_applicable";

    uint32_t cpu_threads = 0;
    uint32_t access_repeats = 1;
    std::string cpu_read_kernel = "not_applicable";
    size_t pointer_chase_chains = 0;
    size_t size_bytes = 0;
    std::string size_label;
    int repetition = 0;
    bool warmup = false;

    uint64_t random_seed = bench::DEFAULT_RANDOM_SEED;
    double index_generation_time_us = 0.0;

    double alloc_time_us = 0.0;
    double initialization_time_us = 0.0;
    double cache_flush_time_us = 0.0;
    double prefetch_time_us = 0.0;
    double h2d_time_us = 0.0;
    double d2h_time_us = 0.0;
    double free_time_us = 0.0;
    double access_time_us = 0.0;
    // Diagnostic only; the raw CSV schema stays unchanged.
    double pointer_chase_kernel_time_us = 0.0;
    HostMappingObservation mapping_before;
    HostMappingObservation mapping_after;
    double bandwidth_gb_s = 0.0;
    double producer_time_us = 0.0;
    double consumer_time_us = 0.0;
    double end_to_end_time_us = 0.0;
    double producer_bandwidth_gb_s = 0.0;
    double consumer_bandwidth_gb_s = 0.0;
    double end_to_end_throughput_gb_s = 0.0;

    bench::data_t checksum = 0;
    std::string status = "ok";

    long spark_mem_available_kb = -1;
    long spark_swap_free_kb = -1;
    long spark_estimated_allocatable_kb = -1;

    size_t cuda_mem_free_bytes = 0;
    size_t cuda_mem_total_bytes = 0;
};
