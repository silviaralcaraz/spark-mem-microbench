#pragma once

#include "bench_types.hpp"
#include "random_access.hpp"
#include "constants.hpp"

#include <cstddef>
#include <cstdint>

struct TransferResult
{
    double alloc_time_us = 0.0;
    double initialization_time_us = 0.0;
    double h2d_time_us = 0.0;
    double d2h_time_us = 0.0;
    double access_time_us = 0.0;
    double free_time_us = 0.0;
    double bandwidth_gb_s = 0.0;
    double producer_time_us = 0.0;
    double consumer_time_us = 0.0;
    double end_to_end_time_us = 0.0;
    double producer_bandwidth_gb_s = 0.0;
    double consumer_bandwidth_gb_s = 0.0;
    double end_to_end_throughput_gb_s = 0.0;

    bench::data_t checksum = 0;
};

TransferResult run_explicit_transfer_benchmark(CopyDirection direction,
                                               size_t bytes,
                                               uint32_t cpu_threads = 1,
                                               AccessPattern consumer_pattern = AccessPattern::Sequential,
                                               const RandomAccessPlan *random_plan = nullptr,
                                               CopyBufferMode buffer_mode = CopyBufferMode::Pretouched);
