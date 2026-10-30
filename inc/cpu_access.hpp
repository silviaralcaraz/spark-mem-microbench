/**
 * @file cpu_access.hpp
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
#include <vector>
#include <algorithm>
#include <numeric>
#include <random>
#include <omp.h>

#include "constants.hpp"
#include "random_access.hpp"

bench::data_t cpu_sequential_write(bench::data_t *data, size_t n, uint32_t cpu_threads);
bench::data_t cpu_sequential_read(const bench::data_t *data, size_t n, uint32_t cpu_threads);
bench::data_t cpu_sequential_read_cache_aware(const bench::data_t *data, size_t n, uint32_t cpu_threads, uint32_t access_repeats);
bench::data_t cpu_random_read(const bench::data_t *data, const std::vector<bench::index_t> &indices, uint32_t cpu_threads);
bench::data_t cpu_pointer_chase_read(const bench::data_t *data,
                                     const PointerChasePlan &plan,
                                     uint32_t cpu_threads,
                                     uint32_t access_repeats);
bench::data_t cpu_pointer_chase_write(bench::data_t *data,
                                      const PointerChasePlan &plan,
                                      uint32_t cpu_threads);
PointerChasePlan make_pointer_chase_plan(
    size_t n, uint64_t seed, size_t chain_count,
    PointerChaseLayout layout = PointerChaseLayout::Global,
    size_t chunk_elements = 0);
bench::data_t cpu_random_write(bench::data_t *data, const std::vector<bench::index_t> &indices, uint32_t cpu_threads);
bench::data_t cpu_read_gpu_written(const bench::data_t *data, size_t n, uint32_t cpu_threads);
std::vector<bench::index_t> make_random_indices(size_t n, uint64_t seed);
