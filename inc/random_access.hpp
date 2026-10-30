#pragma once

#include "bench_types.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

struct PointerChasePlan
{
    PointerChaseLayout layout = PointerChaseLayout::Global;
    size_t chunk_elements = 0;
    size_t chunk_count = 1;
    std::vector<bench::index_t> next;
    std::vector<bench::index_t> starts;
    std::vector<size_t> lengths;

    size_t chain_count() const
    {
        return starts.size();
    }

    size_t launch_count() const
    {
        return layout == PointerChaseLayout::ChunkedSerial ? chunk_count : 1;
    }

    size_t chains_per_launch() const
    {
        return chain_count() / launch_count();
    }
};

struct RandomAccessPlan
{
    RandomKernel kernel = RandomKernel::NotApplicable;
    std::vector<bench::index_t> shuffle_indices;
    PointerChasePlan pointer_chase;

    size_t chain_count() const
    {
        return kernel == RandomKernel::PointerChase
                   ? pointer_chase.chain_count()
                   : 0;
    }
};
