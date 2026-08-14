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
#include "constants.hpp"
#include "transfer_bench.hpp"

#include <algorithm>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <vector>

BenchmarkRow run_one(const ExperimentCase &exp,
                     int repetition,
                     bool warmup,
                     const std::vector<bench::index_t> *random_indices,
                     double index_generation_time_us,
                     const std::string &index_generation_error);

void run_benchmark(const BenchmarkConfig &config);