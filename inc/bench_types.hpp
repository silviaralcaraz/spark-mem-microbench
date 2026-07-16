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
    RoundTrip
};

enum class MemAllocator
{
    Malloc,
    CudaMalloc,
    CudaMallocManaged,
    CudaHostAlloc,
    MallocPlusCudaHostRegistered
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




//TODO: remove
enum class LegacyAccessPattern
{
    SequentialWrite,
    SequentialRead,
    RandomRead,
    RandomWrite,
    TransferH2D,
    TransferD2H,
    TransferRoundTrip,
    CrossDevice_CPUWrite_GPURead,    // CPU writes, GPU reads
    CrossDevice_GPUWrite_CPURead    // GPU writes, CPU reads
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
*/
////////////////////////////////////////////////////////////////////////////////
struct BenchmarkRow
{
    std::string experiment_mode;
    std::string allocator;
    std::string access_device;
    std::string access_pattern;
    std::string touch_mode;
    std::string managed_policy;

    uint32_t cpu_threads = 0;
    size_t size_bytes = 0;
    std::string size_label;
    int repetition = 0;
    bool warmup = false;

    uint64_t random_seed = bench::DEFAULT_RANDOM_SEED;

    double alloc_time_us = 0.0;
    double prefetch_time_us = 0.0;
    double h2d_time_us = 0.0;
    double d2h_time_us = 0.0;
    double free_time_us = 0.0;
    double access_time_us = 0.0;
    double bandwidth_gb_s = 0.0;

    bench::data_t checksum = 0;
    std::string status = "ok";

    long spark_mem_available_kb = -1;
    long spark_swap_free_kb = -1;
    long spark_estimated_allocatable_kb = -1;

    size_t cuda_mem_free_bytes = 0;
    size_t cuda_mem_total_bytes = 0;
};
