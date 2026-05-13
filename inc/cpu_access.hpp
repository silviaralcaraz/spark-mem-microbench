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

uint64_t cpu_sequential_write(uint64_t* data, size_t n);
uint64_t cpu_sequential_read(const uint64_t* data, size_t n);
uint64_t cpu_random_read(const uint64_t* data,
                         const std::vector<uint32_t>& indices);

std::vector<uint32_t> make_random_indices(size_t n);