#include "mem_backends.hpp"

#include <cstring>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <unistd.h>

namespace
{
void require(bool condition, const char *message)
{
    if (!condition) throw std::runtime_error(message);
}

HostMappingObservation fixture(size_t resident_kb, size_t huge_kb,
                               const std::string &flags, bool complete = true)
{
    const size_t page_kb = static_cast<size_t>(sysconf(_SC_PAGESIZE)) / 1024;
    std::ostringstream text;
    text << "10000000-10800000 rw-p 00000000 00:00 0\n"
         << "Size: 8192 kB\nRss: " << resident_kb << " kB\n"
         << "AnonHugePages: " << huge_kb << " kB\n"
         << "KernelPageSize: " << page_kb << " kB\n";
    if (complete) text << "MMUPageSize: " << page_kb << " kB\n";
    text << "VmFlags: " << flags << '\n'
         << "10800000-10801000 rw-p 00000000 00:00 0\nRss: 4 kB\n";
    std::istringstream input(text.str());
    return parse_host_mapping(input, 0x10000000, 8 * 1024 * 1024);
}

void test_parser()
{
    require(fixture(8192, 0, "rd wr nh").classification == "verified_small", "Small mapping verification");
    // THP mappings can still report the base page size in both page-size fields.
    require(fixture(8192, 8192, "rd wr hg").classification == "verified_huge", "Huge coverage verification");
    require(fixture(8192, 2048, "rd wr hg").classification == "mixed", "Partial huge coverage");
    require(fixture(4096, 0, "rd wr nh").classification == "unavailable", "Nonresident pages must not verify");
    require(fixture(8192, 0, "rd wr hg").classification == "unavailable", "Advice alone must not verify");
    require(!fixture(8192, 0, "rd wr nh", false).available, "Missing fields must not verify");
    require(!fixture(8192, 16384, "rd wr hg").available, "Inconsistent coverage must not verify");
    std::istringstream ambiguous("0fff0000-10800000 rw-p 00000000 00:00 0\n");
    require(!parse_host_mapping(ambiguous, 0x10000000, 8 * 1024 * 1024).available,
            "Larger VMA counters must not be attributed to the allocation");
    std::istringstream empty;
    require(!parse_host_mapping(empty, 0x10000000, 8 * 1024 * 1024).available,
            "Missing mapping must be unavailable");
}

void test_allocations()
{
    const size_t alignment = host_huge_page_size();
    const size_t bytes = 2 * alignment;
    for (auto kind : {MemAllocator::MmapSmall, MemAllocator::MmapTHP})
    {
        void *ptr = allocate_memory(kind, bytes);
        try
        {
            require(reinterpret_cast<uintptr_t>(ptr) % alignment == 0, "Mapping alignment");
            std::memset(ptr, 0x5a, bytes);
            const auto *data = static_cast<const unsigned char *>(ptr);
            for (size_t i = 0; i < bytes; i += static_cast<size_t>(sysconf(_SC_PAGESIZE)))
                require(data[i] == 0x5a, "Mapped memory read/write");
            const auto observation = inspect_host_mapping(ptr, bytes);
            require(observation.available, "Dedicated allocation smaps coverage");
            if (kind == MemAllocator::MmapSmall)
                require(observation.classification == "verified_small", "NOHUGEPAGE backing verification");
            // Huge requests may legitimately fall back or produce mixed backing.
        }
        catch (...)
        {
            free_memory(kind, ptr, bytes);
            throw;
        }
        free_memory(kind, ptr, bytes);
    }
    bool rejected = false;
    try { allocate_host_mapping(alignment + 1, false); }
    catch (const std::exception &) { rejected = true; }
    require(rejected, "Misaligned allocation size must fail");
}
}

int main()
{
    try
    {
        test_parser();
        test_allocations();
        std::cout << "Host mapping tests passed\n";
        return 0;
    }
    catch (const std::exception &error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
