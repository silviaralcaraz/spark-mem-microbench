#include "host_mapping.hpp"

#include <cerrno>
#include <cstring>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <sys/mman.h>
#include <unistd.h>

namespace
{
std::runtime_error mapping_error(const char *operation)
{
    return std::runtime_error(std::string(operation) + ": " + std::strerror(errno));
}

bool has_flag(const std::string &flags, const char *flag)
{
    std::istringstream stream(flags);
    std::string value;
    while (stream >> value)
    {
        if (value == flag) return true;
    }
    return false;
}
}

size_t host_huge_page_size()
{
    std::ifstream input("/sys/kernel/mm/transparent_hugepage/hpage_pmd_size");
    size_t bytes = 0;
    const long base = sysconf(_SC_PAGESIZE);
    if (!(input >> bytes) || base <= 0 || bytes < static_cast<size_t>(base) ||
        bytes % static_cast<size_t>(base) != 0 || (bytes & (bytes - 1)) != 0)
    {
        throw std::runtime_error("Cannot determine the host PMD huge-page size");
    }
    return bytes;
}

void *allocate_host_mapping(size_t bytes, bool request_huge)
{
    const size_t alignment = host_huge_page_size();
    if (bytes == 0 || bytes % alignment != 0 ||
        bytes > std::numeric_limits<size_t>::max() - alignment)
    {
        throw std::runtime_error("mmap variants require a positive multiple of the host PMD page size");
    }
    // Trim an oversized region so both treatments have the same PMD alignment.
    void *reservation = mmap(nullptr, bytes + alignment, PROT_READ | PROT_WRITE,
                             MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (reservation == MAP_FAILED) throw mapping_error("mmap");
    const uintptr_t base = reinterpret_cast<uintptr_t>(reservation);
    const uintptr_t aligned = (base + alignment - 1) & ~(alignment - 1);
    const size_t prefix = aligned - base;
    const size_t suffix = alignment - prefix;
    if (prefix && munmap(reservation, prefix) != 0)
    {
        auto error = mapping_error("munmap prefix");
        munmap(reservation, bytes + alignment);
        throw error;
    }
    void *ptr = reinterpret_cast<void *>(aligned);
    if (munmap(reinterpret_cast<void *>(aligned + bytes), suffix) != 0)
    {
        auto error = mapping_error("munmap suffix");
        munmap(ptr, bytes + suffix);
        throw error;
    }
    if (madvise(ptr, bytes, request_huge ? MADV_HUGEPAGE : MADV_NOHUGEPAGE) != 0)
    {
        auto error = mapping_error("madvise");
        munmap(ptr, bytes);
        throw error;
    }
    return ptr;
}

void free_host_mapping(void *ptr, size_t bytes)
{
    if (munmap(ptr, bytes) != 0) throw mapping_error("munmap");
}

HostMappingObservation parse_host_mapping(std::istream &input, uintptr_t address, size_t bytes)
{
    HostMappingObservation result;
    result.reason = "Allocation mapping not found";
    if (!bytes || address > std::numeric_limits<uintptr_t>::max() - bytes) return result;
    bool selected = false;
    bool rss = false, huge = false, kernel = false, mmu = false, flags = false;
    std::string line;
    while (std::getline(input, line))
    {
        // A VMA header starts with two hexadecimal addresses separated by '-'.
        std::istringstream header(line);
        uintptr_t start = 0, end = 0;
        char dash = 0;
        if ((header >> std::hex >> start >> dash >> end) && dash == '-' && end > start)
        {
            if (selected) break;
            if (start <= address && address < end)
            {
                result.start = start;
                result.end = end;
                if (start != address || end != address + bytes)
                {
                    result.reason = "VMA counters cannot be attributed to the exact allocation";
                    return result;
                }
                selected = true;
            }
            continue;
        }
        if (!selected) continue;
        std::istringstream field(line);
        std::string key, unit;
        field >> key;
        if (key == "VmFlags:")
        {
            std::getline(field >> std::ws, result.flags);
            flags = true;
            continue;
        }
        size_t kb = 0;
        if (!(field >> kb >> unit) || unit != "kB" ||
            kb > std::numeric_limits<size_t>::max() / 1024) continue;
        if (key == "Rss:") { result.resident_bytes = kb * 1024; rss = true; }
        else if (key == "AnonHugePages:") { result.huge_bytes = kb * 1024; huge = true; }
        else if (key == "KernelPageSize:") { result.kernel_page_bytes = kb * 1024; kernel = true; }
        else if (key == "MMUPageSize:") { result.mmu_page_bytes = kb * 1024; mmu = true; }
    }
    if (!selected) return result;
    if (!rss || !huge || !kernel || !mmu || !flags ||
        result.resident_bytes > bytes || result.huge_bytes > result.resident_bytes)
    {
        result.reason = "Incomplete or inconsistent smaps counters";
        return result;
    }
    result.available = true;
    result.reason.clear();
    if (result.resident_bytes != bytes)
        result.reason = "Allocation is not fully resident";
    else if (result.huge_bytes == bytes)
        result.classification = "verified_huge";
    else if (result.huge_bytes > 0)
        result.classification = "mixed";
    else if (has_flag(result.flags, "nh") &&
             result.kernel_page_bytes == static_cast<size_t>(sysconf(_SC_PAGESIZE)) &&
             result.mmu_page_bytes == result.kernel_page_bytes)
        result.classification = "verified_small";
    else
        result.reason = "No PMD huge backing; small-page backing is not independently verified";
    return result;
}

HostMappingObservation inspect_host_mapping(const void *ptr, size_t bytes)
{
    std::ifstream input("/proc/self/smaps");
    if (!input)
    {
        HostMappingObservation result;
        result.reason = "Cannot read /proc/self/smaps";
        return result;
    }
    return parse_host_mapping(input, reinterpret_cast<uintptr_t>(ptr), bytes);
}
