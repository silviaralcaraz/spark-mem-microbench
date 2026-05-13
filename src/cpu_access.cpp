#include "cpu_access.hpp"

#include <algorithm>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>

uint64_t cpu_sequential_write(uint64_t *data, size_t n)
{
    uint64_t checksum = 0;

    for (size_t i = 0; i < n; ++i)
    {
        data[i] = static_cast<uint64_t>(i + 1);
        checksum += data[i];
    }

    return checksum;
}

uint64_t cpu_sequential_read(const uint64_t *data, size_t n)
{
    uint64_t checksum = 0;

    for (size_t i = 0; i < n; ++i)
    {
        checksum += data[i];
    }

    return checksum;
}

uint64_t cpu_random_read(const uint64_t *data,
                         const std::vector<uint32_t> &indices)
{
    uint64_t checksum = 0;

    for (uint32_t idx : indices)
    {
        checksum += data[idx];
    }

    return checksum;
}

std::vector<uint32_t> make_random_indices(size_t n)
{
    if (n > static_cast<size_t>(std::numeric_limits<uint32_t>::max()))
    {
        throw std::runtime_error(
            "RandomRead uses uint32_t indices, but n exceeds uint32_t range");
    }

    std::vector<uint32_t> indices(n);
    std::iota(indices.begin(), indices.end(), 0u);

    std::mt19937_64 rng(12345);
    std::shuffle(indices.begin(), indices.end(), rng);

    return indices;
}