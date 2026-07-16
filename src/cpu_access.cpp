#include "cpu_access.hpp"

bench::data_t cpu_sequential_write(bench::data_t *data, size_t n, uint32_t cpu_threads)
{
    bench::data_t checksum = 0;
    const auto signed_n = static_cast<std::int64_t>(n);

#pragma omp parallel for schedule(static) num_threads(cpu_threads) reduction(+ : checksum)
    for (std::int64_t i = 0; i < signed_n; ++i)
    {
        const auto idx = static_cast<size_t>(i);
        data[idx] = static_cast<bench::data_t>(idx + 1);
        checksum += data[idx];
    }

    return checksum;
}

bench::data_t cpu_sequential_read(const bench::data_t *data, size_t n, uint32_t cpu_threads)
{
    bench::data_t checksum = 0;
    const auto signed_n = static_cast<std::int64_t>(n);

#pragma omp parallel for schedule(static) num_threads(cpu_threads) reduction(+ : checksum)
    for (std::int64_t i = 0; i < signed_n; ++i)
    {
        checksum += data[static_cast<size_t>(i)];
    }

    return checksum;
}

bench::data_t cpu_random_read(
    const bench::data_t *data,
    const std::vector<bench::index_t> &indices,
    uint32_t cpu_threads)
{
    bench::data_t checksum = 0;
    const auto count = static_cast<std::int64_t>(indices.size());

#pragma omp parallel for schedule(static) num_threads(cpu_threads) reduction(+ : checksum)
    for (std::int64_t pos = 0; pos < count; ++pos)
    {
        const size_t idx = indices[static_cast<size_t>(pos)];
        checksum += data[idx];
    }

    return checksum;
}

bench::data_t cpu_random_write(
    bench::data_t *data,
    const std::vector<bench::index_t> &indices,
    uint32_t cpu_threads)
{
    bench::data_t checksum = 0;
    const auto count = static_cast<std::int64_t>(indices.size());

    // Collision-free random write: each shuffled index is written exactly once.
#pragma omp parallel for schedule(static) num_threads(cpu_threads) reduction(+ : checksum)
    for (std::int64_t pos = 0; pos < count; ++pos)
    {
        const bench::index_t idx = indices[static_cast<size_t>(pos)];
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

bench::data_t cpu_read_gpu_written(const bench::data_t *data, size_t n, uint32_t cpu_threads)
{
    // Read data that was previously written by GPU
    // Operation is identical to sequential_read
    bench::data_t checksum = 0;
    const auto signed_n = static_cast<std::int64_t>(n);

#pragma omp parallel for schedule(static) num_threads(cpu_threads) reduction(+ : checksum)
    for (std::int64_t i = 0; i < signed_n; ++i)
    {
        checksum += data[static_cast<size_t>(i)];
    }

    return checksum;
}
