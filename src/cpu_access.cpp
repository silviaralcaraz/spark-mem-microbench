#include "cpu_access.hpp"

#include <limits>
#include <stdexcept>

#if defined(__ARM_NEON) || defined(__ARM_NEON__)
#include <arm_neon.h>
#endif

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

bench::data_t cpu_sequential_read_cache_aware(
    const bench::data_t *data,
    size_t n,
    uint32_t cpu_threads,
    uint32_t access_repeats)
{
    bench::data_t checksum = 0;

#pragma omp parallel num_threads(cpu_threads) reduction(+ : checksum)
    {
        const auto tid = static_cast<size_t>(omp_get_thread_num());
        const auto nth = static_cast<size_t>(omp_get_num_threads());
        const size_t begin = n * tid / nth;
        const size_t end = n * (tid + 1) / nth;

#if defined(__ARM_NEON) || defined(__ARM_NEON__)
        uint64x2_t acc0 = vdupq_n_u64(0);
        uint64x2_t acc1 = vdupq_n_u64(0);
        uint64x2_t acc2 = vdupq_n_u64(0);
        uint64x2_t acc3 = vdupq_n_u64(0);
        uint64x2_t acc4 = vdupq_n_u64(0);
        uint64x2_t acc5 = vdupq_n_u64(0);
        uint64x2_t acc6 = vdupq_n_u64(0);
        uint64x2_t acc7 = vdupq_n_u64(0);
        bench::data_t tail = 0;

        for (uint32_t repeat = 0; repeat < access_repeats; ++repeat)
        {
            size_t i = begin;
            const size_t vector_end = begin + ((end - begin) / 16) * 16;

            for (; i < vector_end; i += 16)
            {
                acc0 = vaddq_u64(acc0, vld1q_u64(reinterpret_cast<const uint64_t *>(data + i + 0)));
                acc1 = vaddq_u64(acc1, vld1q_u64(reinterpret_cast<const uint64_t *>(data + i + 2)));
                acc2 = vaddq_u64(acc2, vld1q_u64(reinterpret_cast<const uint64_t *>(data + i + 4)));
                acc3 = vaddq_u64(acc3, vld1q_u64(reinterpret_cast<const uint64_t *>(data + i + 6)));
                acc4 = vaddq_u64(acc4, vld1q_u64(reinterpret_cast<const uint64_t *>(data + i + 8)));
                acc5 = vaddq_u64(acc5, vld1q_u64(reinterpret_cast<const uint64_t *>(data + i + 10)));
                acc6 = vaddq_u64(acc6, vld1q_u64(reinterpret_cast<const uint64_t *>(data + i + 12)));
                acc7 = vaddq_u64(acc7, vld1q_u64(reinterpret_cast<const uint64_t *>(data + i + 14)));
            }

            for (; i < end; ++i)
            {
                tail += data[i];
            }
        }

        acc0 = vaddq_u64(acc0, acc1);
        acc2 = vaddq_u64(acc2, acc3);
        acc4 = vaddq_u64(acc4, acc5);
        acc6 = vaddq_u64(acc6, acc7);
        acc0 = vaddq_u64(acc0, acc2);
        acc4 = vaddq_u64(acc4, acc6);
        acc0 = vaddq_u64(acc0, acc4);
        checksum += static_cast<bench::data_t>(vgetq_lane_u64(acc0, 0));
        checksum += static_cast<bench::data_t>(vgetq_lane_u64(acc0, 1));
        checksum += tail;
#else
        for (uint32_t repeat = 0; repeat < access_repeats; ++repeat)
        {
            for (size_t i = begin; i < end; ++i)
            {
                checksum += data[i];
            }
        }
#endif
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
    // This check ensures every element index fits in uint32_t, preventing truncation and invalid memory accesses
    // Larger buffs would require 64-bit or another strategy
    if (n > 0 && n - 1 > static_cast<size_t>(std::numeric_limits<bench::index_t>::max()))
    {
        throw std::runtime_error(
            "Random access requires more than 32 GiB with 32-bit indices");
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

namespace
{
void validate_pointer_chase_plan(const PointerChasePlan &plan)
{
    if (plan.next.empty() ||
        plan.starts.empty() ||
        plan.starts.size() != plan.lengths.size())
    {
        throw std::runtime_error("Invalid pointer-chase plan");
    }

    for (size_t chain = 0; chain < plan.chain_count(); ++chain)
    {
        if (plan.lengths[chain] == 0 ||
            static_cast<size_t>(plan.starts[chain]) >= plan.next.size())
        {
            throw std::runtime_error("Invalid pointer-chase chain");
        }
    }
}
} // namespace

bench::data_t cpu_pointer_chase_read(
    const bench::data_t *data,
    const PointerChasePlan &plan,
    uint32_t cpu_threads,
    uint32_t access_repeats)
{
    validate_pointer_chase_plan(plan);

    bench::data_t checksum = 0;
    const auto chain_count = static_cast<std::int64_t>(plan.chain_count());

#pragma omp parallel for schedule(static) num_threads(cpu_threads) reduction(+ : checksum)
    for (std::int64_t chain = 0; chain < chain_count; ++chain)
    {
        const size_t chain_id = static_cast<size_t>(chain);
        bench::index_t index = plan.starts[chain_id];
        bench::data_t local = 0;

        for (uint32_t repeat = 0; repeat < access_repeats; ++repeat)
        {
            for (size_t step = 0; step < plan.lengths[chain_id]; ++step)
            {
                index = plan.next[index];
                local += data[index];
            }
        }

        checksum += local;
    }

    return checksum;
}

bench::data_t cpu_pointer_chase_write(
    bench::data_t *data,
    const PointerChasePlan &plan,
    uint32_t cpu_threads)
{
    validate_pointer_chase_plan(plan);

    bench::data_t checksum = 0;
    const auto chain_count = static_cast<std::int64_t>(plan.chain_count());

#pragma omp parallel for schedule(static) num_threads(cpu_threads) reduction(+ : checksum)
    for (std::int64_t chain = 0; chain < chain_count; ++chain)
    {
        const size_t chain_id = static_cast<size_t>(chain);
        bench::index_t index = plan.starts[chain_id];
        bench::data_t local = 0;

        for (size_t step = 0; step < plan.lengths[chain_id]; ++step)
        {
            index = plan.next[index];
            data[index] = static_cast<bench::data_t>(index) + 1;
            local += data[index];
        }

        checksum += local;
    }

    return checksum;
}

PointerChasePlan make_pointer_chase_plan(size_t n, uint64_t seed, size_t chain_count,
                                        PointerChaseLayout layout, size_t chunk_elements)
{
    if (n == 0)
    {
        throw std::runtime_error("Pointer-chase plan requires n > 0");
    }

    if (chain_count == 0)
    {
        throw std::runtime_error("Pointer-chase chain count must be > 0");
    }

    PointerChasePlan plan;
    plan.layout = layout;
    plan.chunk_elements = layout == PointerChaseLayout::Global ? n : chunk_elements;
    if (plan.chunk_elements == 0 || n % plan.chunk_elements != 0)
    {
        throw std::runtime_error("Pointer-chase chunk size must divide the payload size");
    }
    plan.chunk_count = n / plan.chunk_elements;

    if (layout == PointerChaseLayout::Global)
    {
        chain_count = std::min(chain_count, n);
    }
    else if ((layout == PointerChaseLayout::ChunkedConcurrent &&
              chain_count % plan.chunk_count != 0) ||
             (layout == PointerChaseLayout::ChunkedSerial &&
              chain_count > plan.chunk_elements) ||
             (layout == PointerChaseLayout::ChunkedConcurrent &&
              chain_count / plan.chunk_count > plan.chunk_elements))
    {
        throw std::runtime_error("Invalid pointer-chase chain distribution across chunks");
    }

    const size_t chains_per_chunk = layout == PointerChaseLayout::ChunkedSerial
                                       ? chain_count
                                       : chain_count / plan.chunk_count;
    std::vector<bench::index_t> order;
    if (layout == PointerChaseLayout::Global)
    {
        order = make_random_indices(n, seed);
    }
    else
    {
        if (n - 1 > static_cast<size_t>(std::numeric_limits<bench::index_t>::max()))
        {
            throw std::runtime_error("Pointer-chase payload exceeds the 32-bit index range");
        }
        order.resize(n);
        std::iota(order.begin(), order.end(), static_cast<bench::index_t>(0));
        std::mt19937_64 rng(seed);
        for (size_t chunk = 0; chunk < plan.chunk_count; ++chunk)
        {
            std::shuffle(order.begin() + chunk * plan.chunk_elements,
                         order.begin() + (chunk + 1) * plan.chunk_elements, rng);
        }
    }

    plan.next.resize(n);
    plan.starts.resize(chains_per_chunk * plan.chunk_count);
    plan.lengths.resize(plan.starts.size());

    const size_t base_length = plan.chunk_elements / chains_per_chunk;
    const size_t remainder = plan.chunk_elements % chains_per_chunk;

    for (size_t chunk = 0; chunk < plan.chunk_count; ++chunk)
    {
        const size_t offset = chunk * plan.chunk_elements;
        for (size_t chain = 0; chain < chains_per_chunk; ++chain)
        {
            const size_t begin = offset + base_length * chain + std::min(chain, remainder);
            const size_t end = offset + base_length * (chain + 1) + std::min(chain + 1, remainder);
            const size_t chain_id = chunk * chains_per_chunk + chain;
            plan.starts[chain_id] = order[begin];
            plan.lengths[chain_id] = end - begin;

            for (size_t position = begin; position < end; ++position)
            {
                const size_t next_position = position + 1 < end ? position + 1 : begin;
                plan.next[order[position]] = order[next_position];
            }
        }
    }

    return plan;
}
