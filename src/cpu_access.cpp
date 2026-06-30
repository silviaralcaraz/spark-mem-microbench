#include "cpu_access.hpp"

bench::data_t cpu_sequential_write(bench::data_t *data, size_t n)
{
    bench::data_t checksum = 0;

    for (size_t i = 0; i < n; ++i)
    {
        data[i] = static_cast<bench::data_t>(i + 1);
        checksum += data[i];
    }

    return checksum;
}

bench::data_t cpu_sequential_read(const bench::data_t *data, size_t n)
{
    bench::data_t checksum = 0;

    for (size_t i = 0; i < n; ++i)
    {
        checksum += data[i];
    }

    return checksum;
}

bench::data_t cpu_random_read(
    const bench::data_t *data,
    const std::vector<bench::index_t> &indices)
{
    bench::data_t checksum = 0;

    for (bench::index_t idx : indices)
    {
        checksum += data[idx];
    }

    return checksum;
}

bench::data_t cpu_random_write(
    bench::data_t *data,
    const std::vector<bench::index_t> &indices)
{
    bench::data_t checksum = 0;

    // Collision-free random write: each shuffled index is written exactly once.
    for (bench::index_t idx : indices)
    {
        data[idx] = static_cast<bench::data_t>(idx) + 1;
        checksum += data[idx];
    }

    return checksum;
}

std::vector<bench::index_t> make_random_indices(size_t n, uint64_t seed)
{
    if (n > static_cast<size_t>(std::numeric_limits<bench::index_t>::max()))
    {
        throw std::runtime_error(
            "Random access uses bench::index_t, but n exceeds index_t range");
    }

    std::vector<bench::index_t> indices(n);
    std::iota(indices.begin(), indices.end(), static_cast<bench::index_t>(0));

    std::mt19937_64 rng(seed);
    std::shuffle(indices.begin(), indices.end(), rng);

    return indices;
}

bench::data_t cpu_read_gpu_written(const bench::data_t *data, size_t n)
{
    // Read data that was previously written by GPU
    // Operation is identical to sequential_read
    bench::data_t checksum = 0;

    for (size_t i = 0; i < n; ++i)
    {
        checksum += data[i];
    }

    return checksum;
}