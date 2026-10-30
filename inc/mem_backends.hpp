/**
 * @file mem_backends.hpp
 * @author Silvia 
 * @brief 
 * @version 0.1
 * @date 13-05-2026
 * 
 * @copyright Copyright (c) 2026
 * 
 */
#pragma once

#include <cstdlib>
#include <new>
#include <cstddef>
#include "bench_types.hpp"
#include "cuda_check.hpp"


void* allocate_memory(MemAllocator kind, size_t bytes);
void free_memory(MemAllocator kind, void* ptr, size_t bytes);

inline bool is_host_mapping(MemAllocator kind)
{
    return kind == MemAllocator::MmapSmall || kind == MemAllocator::MmapTHP;
}
