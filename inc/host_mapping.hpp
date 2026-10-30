#pragma once

#include <cstddef>
#include <cstdint>
#include <iosfwd>
#include <string>

struct HostMappingObservation
{
    bool available = false;
    std::string classification = "unavailable";
    std::string reason;
    uintptr_t start = 0;
    uintptr_t end = 0;
    size_t resident_bytes = 0;
    size_t huge_bytes = 0;
    size_t kernel_page_bytes = 0;
    size_t mmu_page_bytes = 0;
    std::string flags;
};

size_t host_huge_page_size();
void *allocate_host_mapping(size_t bytes, bool request_huge);
void free_host_mapping(void *ptr, size_t bytes);
HostMappingObservation parse_host_mapping(std::istream &input, uintptr_t address, size_t bytes);
HostMappingObservation inspect_host_mapping(const void *ptr, size_t bytes);
