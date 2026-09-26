#pragma once

#include "bench_types.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

struct PointerChasePlan
{
    std::vector<bench::index_t> next;
    std::vector<bench::index_t> starts;
    std::vector<size_t> lengths;

    size_t chain_count() const
    {
        return starts.size();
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
