#pragma once

#include "bench_types.hpp"
#include "constants.hpp"

#include <cstddef>

struct TransferResult
{
    double alloc_time_us = 0.0;
    double h2d_time_us = 0.0;
    double d2h_time_us = 0.0;
    double access_time_us = 0.0;
    double free_time_us = 0.0;
    double bandwidth_gb_s = 0.0;

    bench::data_t checksum = 0;
};

TransferResult run_explicit_transfer_benchmark(LegacyAccessPattern pattern,
                                               size_t bytes);