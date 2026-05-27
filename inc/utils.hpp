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

std::string allocator_to_string(MemAllocator kind);
std::string device_to_string(AccessDevice device);
std::string pattern_to_string(AccessPattern pattern);
std::string touch_mode_to_string(TouchMode mode);
std::string managed_policy_to_string(ManagedPolicy policy);
std::string architecture_to_string(ArchitectureType arch);
std::string datatype_to_string(DataType dtype);
size_t datatype_size_bytes(DataType dtype);

std::string size_label(size_t bytes);

bool is_valid_combination(MemAllocator allocator,
                          AccessDevice device,
                          ArchitectureType arch);

bool can_access_allocator(MemAllocator allocator, 
                          AccessDevice device,
                          ArchitectureType arch);

bool is_valid_managed_policy(MemAllocator allocator,
                             AccessDevice device,
                             ManagedPolicy policy,
                            AccessPattern access_pattern);

bool is_valid_touch_pattern(AccessPattern pattern, TouchMode touch_mode);

bool is_transfer_pattern(AccessPattern pattern);

bool is_cross_device_pattern(AccessPattern pattern);