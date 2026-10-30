/**
 * @file utils.hpp
 * @author Silvia
 * @brief
 * @version 0.1
 * @date 13-05-2026
 *
 * @copyright Copyright (c) 2026
 *
 */
#pragma once

#include <sstream>
#include <cstddef>
#include <string>

#include "bench_types.hpp"
#include "constants.hpp"

std::string experiment_mode_to_string(ExperimentMode mode);
std::string allocator_to_string(MemAllocator kind);
std::string device_to_string(AccessDevice device);
std::string touch_mode_to_string(TouchMode mode);
std::string managed_policy_to_string(ManagedPolicy policy);
std::string cpu_read_kernel_to_string(CpuReadKernel kernel);
std::string random_kernel_to_string(RandomKernel kernel);
std::string pointer_chase_layout_to_string(PointerChaseLayout layout);

std::string copy_buffer_mode_to_string(CopyBufferMode mode);

std::string size_label(size_t bytes);

bool is_valid_combination(MemAllocator allocator,
                          AccessDevice device);
