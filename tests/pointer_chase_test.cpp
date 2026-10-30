#include "cpu_access.hpp"
#include "gpu_access.cuh"

#include <iostream>
#include <numeric>

namespace
{
void require(bool condition, const char *message)
{
    if (!condition) throw std::runtime_error(message);
}

void check_graph(const PointerChasePlan &plan, size_t workers)
{
    const size_t n = plan.next.size();
    std::vector<bool> visited(n, false);
    size_t steps = 0;
    require(plan.chains_per_launch() == workers, "Wrong workers per launch");
    for (size_t chain = 0; chain < plan.chain_count(); ++chain)
    {
        const auto start = plan.starts[chain];
        auto index = start;
        for (size_t step = 0; step < plan.lengths[chain]; ++step)
        {
            require(index < n && !visited[index], "Invalid or overlapping cycle");
            visited[index] = true;
            if (plan.layout != PointerChaseLayout::Global)
            {
                require(index / plan.chunk_elements == start / plan.chunk_elements,
                        "Link crosses a chunk boundary");
            }
            index = plan.next[index];
            ++steps;
        }
        require(index == start, "Cycle does not return to its start");
    }
    require(steps == n, "Graph does not cover the full payload exactly once");
}

void test_graphs()
{
    for (auto layout : {PointerChaseLayout::Global, PointerChaseLayout::ChunkedConcurrent,
                        PointerChaseLayout::ChunkedSerial})
    {
        const auto plan = make_pointer_chase_plan(1040, 12345, 12, layout, 260);
        check_graph(plan, 12);
        require(plan.chain_count() == (layout == PointerChaseLayout::ChunkedSerial ? 48 : 12),
                "Wrong total graph chain count");
        const auto again = make_pointer_chase_plan(1040, 12345, 12, layout, 260);
        require(plan.next == again.next && plan.starts == again.starts,
                "Graph construction is not deterministic");
        const auto one_chunk = make_pointer_chase_plan(1040, 12345, 12, layout, 1040);
        const auto global = make_pointer_chase_plan(1040, 12345, 12);
        require(one_chunk.next == global.next && one_chunk.starts == global.starts &&
                    one_chunk.lengths == global.lengths, "One chunk differs from global");
    }
    for (int invalid = 0; invalid < 4; ++invalid)
    {
        bool rejected = false;
        try
        {
            if (invalid == 0) make_pointer_chase_plan(1040, 1, 12, PointerChaseLayout::ChunkedSerial, 259);
            if (invalid == 1) make_pointer_chase_plan(1040, 1, 3, PointerChaseLayout::ChunkedConcurrent, 260);
            if (invalid == 2) make_pointer_chase_plan(1040, 1, 261, PointerChaseLayout::ChunkedSerial, 260);
            if (invalid == 3) make_pointer_chase_plan(1040, 1, 0);
        }
        catch (const std::runtime_error &) { rejected = true; }
        require(rejected, "Invalid graph configuration was accepted");
    }
}

void test_gpu()
{
    constexpr size_t n = 4096;
    constexpr uint64_t expected = n * (n + 1) / 2;
    const GPULaunchConfig config{2, 64};
    bench::data_t *data = nullptr;
    CUDA_CHECK(cudaMalloc(&data, n * sizeof(bench::data_t)));
    try
    {
        for (auto layout : {PointerChaseLayout::Global, PointerChaseLayout::ChunkedConcurrent,
                            PointerChaseLayout::ChunkedSerial})
        {
            RandomAccessPlan plan;
            plan.kernel = RandomKernel::PointerChase;
            plan.pointer_chase = make_pointer_chase_plan(n, 12345, 8, layout, 1024);
            CUDA_CHECK(cudaMemset(data, 0, n * sizeof(bench::data_t)));
            double elapsed = 0.0;
            double kernels = 0.0;
            require(gpu_run_access(data, n, AccessPattern::Random, AccessOp::Write,
                                   1, &plan, config, &elapsed, &kernels) == expected,
                    "GPU write checksum mismatch");
            std::vector<bench::data_t> actual(n);
            CUDA_CHECK(cudaMemcpy(actual.data(), data, n * sizeof(bench::data_t), cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < n; ++i)
            {
                require(actual[i] == i + 1, "GPU write missed a payload element");
            }
            require(gpu_run_access(data, n, AccessPattern::Random, AccessOp::Read,
                                   3, &plan, config, &elapsed, &kernels) == expected * 3,
                    "GPU repeated read checksum mismatch");
            require(elapsed > 0 && kernels > 0 && kernels <= elapsed + 1.0,
                    "Invalid per-launch timing intervals");
        }
        CUDA_CHECK(cudaFree(data));
    }
    catch (...)
    {
        cudaFree(data);
        throw;
    }
}
}

int main()
{
    try
    {
        test_graphs();
        int count = 0;
        if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0)
        {
            std::cout << "Graph tests passed; GPU unavailable\n";
            return 77;
        }
        test_gpu();
        std::cout << "Pointer-chase graph and GPU tests passed\n";
        return 0;
    }
    catch (const std::exception &error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
