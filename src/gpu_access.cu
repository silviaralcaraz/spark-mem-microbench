#include "gpu_access.cuh"

namespace
{
struct KernelInterval
{
    cudaEvent_t start{};
    cudaEvent_t stop{};

    KernelInterval()
    {
        CUDA_CHECK(cudaEventCreate(&start));
        const cudaError_t status = cudaEventCreate(&stop);
        if (status != cudaSuccess)
        {
            cudaEventDestroy(start);
            CUDA_CHECK(status);
        }
    }
    ~KernelInterval()
    {
        cudaEventDestroy(start);
        cudaEventDestroy(stop);
    }
    KernelInterval(const KernelInterval &) = delete;
    KernelInterval &operator=(const KernelInterval &) = delete;
};
}

/**
 * @brief Initialization of data using the GPU
 *
 * @param data
 * @param n
 * @return __global__
 */
__global__ void gpu_init_kernel(bench::data_t *data, size_t n)
{
    size_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = blockDim.x * gridDim.x;

    for (size_t i = tid; i < n; i += stride)
    {
        data[i] = static_cast<bench::data_t>(i + 1);
    }
}

/**
 * @brief Touch a buffer larger than L2 to evict preceding data from the GPU
 * cache hierarchy as far as the benchmark can practically approximate it.
 */
__global__ void gpu_cache_thrash_kernel(bench::data_t *data,
                                        size_t n,
                                        bench::data_t *checksum)
{
    size_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = blockDim.x * gridDim.x;

    bench::data_t local = 0;

    for (size_t i = tid; i < n; i += stride)
    {
        data[i] = static_cast<bench::data_t>(i + 1);
        local += data[i];
    }

    atomicAdd(reinterpret_cast<unsigned long long *>(checksum),
              static_cast<unsigned long long>(local));
}

/**
 * @brief Sequential write kernel
 *
 * @param data
 * @param n
 * @param checksum
 * @return __global__
 */
__global__ void gpu_sequential_write_kernel(bench::data_t *data,
                                            size_t n,
                                            bench::data_t *checksum)
{
    size_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = blockDim.x * gridDim.x;

    bench::data_t local = 0;

    for (size_t i = tid; i < n; i += stride)
    {
        data[i] = static_cast<bench::data_t>(i + 1);
        local += data[i];
    }

    uint64_t val = static_cast<uint64_t>(local);
    atomicAdd(reinterpret_cast<unsigned long long *>(checksum), val);
}

/**
 * @brief Sequential read kernel
 *
 * @param data
 * @param n
 * @param checksum
 * @return __global__
 */
__global__ void gpu_sequential_read_kernel(const bench::data_t *data,
                                           size_t n,
                                           uint32_t access_repeats,
                                           bench::data_t *checksum)
{
    size_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = blockDim.x * gridDim.x;

    bench::data_t local = 0;

    for (uint32_t repeat = 0; repeat < access_repeats; ++repeat)
    {
        for (size_t i = tid; i < n; i += stride)
        {
            local += data[i];
        }
    }

    uint64_t val = static_cast<uint64_t>(local);
    atomicAdd(reinterpret_cast<unsigned long long *>(checksum), val);
}

/**
 * @brief Random read kernel
 *
 * @param data
 * @param indices
 * @param n
 * @param checksum
 * @return __global__
 */
__global__ void gpu_random_read_kernel(const bench::data_t *data,
                                       const bench::index_t *indices,
                                       size_t n,
                                       uint32_t access_repeats,
                                       bench::data_t *checksum)
{
    size_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = blockDim.x * gridDim.x;

    bench::data_t local = 0;

    for (uint32_t repeat = 0; repeat < access_repeats; ++repeat)
    {
        for (size_t i = tid; i < n; i += stride)
        {
            local += data[indices[i]];
        }
    }

    atomicAdd(reinterpret_cast<unsigned long long *>(checksum),
              static_cast<unsigned long long>(local));
}
/**
 * @brief Pointer-chase read kernel with one independent chain per worker.
 */
__global__ void gpu_pointer_chase_read_kernel(
    const bench::data_t *data,
    const bench::index_t *next,
    const bench::index_t *starts,
    const size_t *lengths,
    size_t chain_offset,
    size_t chain_count,
    uint32_t access_repeats,
    bench::data_t *checksum)
{
    const size_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= chain_count)
    {
        return;
    }

    const size_t chain = chain_offset + tid;
    bench::index_t index = starts[chain];
    bench::data_t local = 0;

    for (uint32_t repeat = 0; repeat < access_repeats; ++repeat)
    {
        for (size_t step = 0; step < lengths[chain]; ++step)
        {
            index = next[index];
            local += data[index];
        }
    }

    atomicAdd(reinterpret_cast<unsigned long long *>(checksum),
              static_cast<unsigned long long>(local));
}

/**
 * @brief Pointer-chase write kernel with one independent chain per worker.
 */
__global__ void gpu_pointer_chase_write_kernel(
    bench::data_t *data,
    const bench::index_t *next,
    const bench::index_t *starts,
    const size_t *lengths,
    size_t chain_offset,
    size_t chain_count,
    bench::data_t *checksum)
{
    const size_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= chain_count)
    {
        return;
    }

    const size_t chain = chain_offset + tid;
    bench::index_t index = starts[chain];
    bench::data_t local = 0;

    for (size_t step = 0; step < lengths[chain]; ++step)
    {
        index = next[index];
        data[index] = static_cast<bench::data_t>(index) + 1;
        local += data[index];
    }

    atomicAdd(reinterpret_cast<unsigned long long *>(checksum),
              static_cast<unsigned long long>(local));
}


/**
 * @brief Random permutation write kernel.
 *
 * Each element is written exactly once through a shuffled index vector. This
 * measures irregular store traffic without collision or atomic-write effects.
 */
__global__ void gpu_random_write_kernel(bench::data_t *data,
                                        const bench::index_t *indices,
                                        size_t n,
                                        bench::data_t *checksum)
{
    size_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = blockDim.x * gridDim.x;

    bench::data_t local = 0;

    for (size_t i = tid; i < n; i += stride)
    {
        bench::index_t idx = indices[i];
        data[idx] = static_cast<bench::data_t>(idx) + 1;
        local += data[idx];
    }

    atomicAdd(reinterpret_cast<unsigned long long *>(checksum),
              static_cast<unsigned long long>(local));
}

GPULaunchConfig make_gpu_launch_config()
{
    GPULaunchConfig config;

    config.block_size = bench::DEFAULT_GPU_BLOCK_SIZE;

    int device_id = 0;
    cudaDeviceProp prop{};

    CUDA_CHECK(cudaGetDevice(&device_id));
    CUDA_CHECK(cudaGetDeviceProperties(&prop, device_id));

    config.grid_size = std::max(1, prop.multiProcessorCount * 8);

    return config;
}

void gpu_initialize(bench::data_t *data, size_t n, const GPULaunchConfig &config)
{
    gpu_init_kernel<<<config.grid_size, config.block_size>>>(data, n);

    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
}

void gpu_initialize_timed(bench::data_t *data,
                          size_t n,
                          const GPULaunchConfig &config,
                          double *elapsed_time_us)
{
    if (elapsed_time_us == nullptr)
    {
        throw std::runtime_error("gpu_initialize_timed received null elapsed_time_us pointer");
    }

    cudaEvent_t start;
    cudaEvent_t stop;

    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    CUDA_CHECK(cudaEventRecord(start));

    gpu_init_kernel<<<config.grid_size, config.block_size>>>(data, n);

    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float elapsed_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&elapsed_ms, start, stop));
    *elapsed_time_us = static_cast<double>(elapsed_ms) * 1000.0;

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
}

void gpu_flush_cache_timed(const GPULaunchConfig &config,
                           double *elapsed_time_us)
{
    if (elapsed_time_us == nullptr)
    {
        throw std::runtime_error("gpu_flush_cache_timed received null elapsed_time_us pointer");
    }

    int device_id = 0;
    cudaDeviceProp properties{};
    CUDA_CHECK(cudaGetDevice(&device_id));
    CUDA_CHECK(cudaGetDeviceProperties(&properties, device_id));

    const size_t l2_bytes = static_cast<size_t>(std::max(0, properties.l2CacheSize));
    const size_t minimum_flush_bytes = 16ull * 1024ull * 1024ull;
    const size_t flush_bytes = std::max(minimum_flush_bytes, l2_bytes * static_cast<size_t>(2));
    const size_t n = (flush_bytes + sizeof(bench::data_t) - 1) /
                    sizeof(bench::data_t);

    bench::data_t *scratch = nullptr;
    bench::data_t *checksum = nullptr;

    CUDA_CHECK(cudaMalloc(&scratch, n * sizeof(bench::data_t)));

    try
    {
        CUDA_CHECK(cudaMalloc(&checksum, sizeof(bench::data_t)));
        CUDA_CHECK(cudaMemset(checksum, 0, sizeof(bench::data_t)));

        cudaEvent_t start;
        cudaEvent_t stop;
        CUDA_CHECK(cudaEventCreate(&start));
        CUDA_CHECK(cudaEventCreate(&stop));

        CUDA_CHECK(cudaEventRecord(start));
        gpu_cache_thrash_kernel<<<config.grid_size, config.block_size>>>(
            scratch,
            n,
            checksum);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaEventRecord(stop));
        CUDA_CHECK(cudaEventSynchronize(stop));

        float elapsed_ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&elapsed_ms, start, stop));
        *elapsed_time_us = static_cast<double>(elapsed_ms) * 1000.0;

        CUDA_CHECK(cudaEventDestroy(start));
        CUDA_CHECK(cudaEventDestroy(stop));
        CUDA_CHECK(cudaFree(checksum));
        checksum = nullptr;
        CUDA_CHECK(cudaFree(scratch));
        scratch = nullptr;
    }
    catch (...)
    {
        if (checksum != nullptr)
        {
            cudaFree(checksum);
        }
        if (scratch != nullptr)
        {
            cudaFree(scratch);
        }
        throw;
    }
}

bench::data_t gpu_run_access(bench::data_t *data,
                             size_t n,
                             AccessPattern pattern,
                             AccessOp op,
                             uint32_t access_repeats,
                             const RandomAccessPlan *random_plan,
                             const GPULaunchConfig &config,
                             double *access_time_us,
                             double *kernel_time_us)
{
    if (access_time_us == nullptr)
    {
        throw std::runtime_error("gpu_run_access received null access_time_us pointer");
    }
    if (kernel_time_us != nullptr)
    {
        *kernel_time_us = 0.0;
    }

    bench::data_t *checksum_dev = nullptr;
    CUDA_CHECK(cudaMallocManaged(&checksum_dev, sizeof(bench::data_t)));

    *checksum_dev = 0;
    CUDA_CHECK(cudaDeviceSynchronize());

    bench::index_t *indices_dev = nullptr;
    bench::index_t *next_dev = nullptr;
    bench::index_t *starts_dev = nullptr;
    size_t *lengths_dev = nullptr;
    size_t chain_count = 0;

    // Random metadata is prepared and synchronized before the timed kernel.
    if (pattern == AccessPattern::Random)
    {
        if (random_plan == nullptr ||
            random_plan->kernel == RandomKernel::NotApplicable)
        {
            CUDA_CHECK(cudaFree(checksum_dev));
            throw std::runtime_error("Random access requires a random kernel plan");
        }

        if (random_plan->kernel == RandomKernel::Shuffle)
        {
            if (random_plan->shuffle_indices.size() != n)
            {
                CUDA_CHECK(cudaFree(checksum_dev));
                throw std::runtime_error("Shuffle plan size does not match data size");
            }

            CUDA_CHECK(cudaMalloc(&indices_dev,
                                  n * sizeof(bench::index_t)));
            CUDA_CHECK(cudaMemcpy(indices_dev,
                                  random_plan->shuffle_indices.data(),
                                  n * sizeof(bench::index_t),
                                  cudaMemcpyHostToDevice));
        }
        else if (random_plan->kernel == RandomKernel::PointerChase)
        {
            const PointerChasePlan &plan = random_plan->pointer_chase;
            chain_count = plan.chain_count();

            if (plan.next.size() != n ||
                chain_count == 0 ||
                plan.lengths.size() != chain_count ||
                plan.launch_count() == 0 ||
                plan.chains_per_launch() > static_cast<size_t>(config.grid_size) * config.block_size)
            {
                CUDA_CHECK(cudaFree(checksum_dev));
                throw std::runtime_error("Pointer-chase plan does not match data size");
            }

            CUDA_CHECK(cudaMalloc(&next_dev,
                                  n * sizeof(bench::index_t)));
            CUDA_CHECK(cudaMalloc(&starts_dev,
                                  chain_count * sizeof(bench::index_t)));
            CUDA_CHECK(cudaMalloc(&lengths_dev,
                                  chain_count * sizeof(size_t)));

            CUDA_CHECK(cudaMemcpy(next_dev,
                                  plan.next.data(),
                                  n * sizeof(bench::index_t),
                                  cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(starts_dev,
                                  plan.starts.data(),
                                  chain_count * sizeof(bench::index_t),
                                  cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(lengths_dev,
                                  plan.lengths.data(),
                                  chain_count * sizeof(size_t),
                                  cudaMemcpyHostToDevice));
        }
        else
        {
            CUDA_CHECK(cudaFree(checksum_dev));
            throw std::runtime_error("Unsupported random kernel");
        }

        CUDA_CHECK(cudaDeviceSynchronize());
    }

    cudaEvent_t start;
    cudaEvent_t stop;

    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    const uint32_t read_repeats = op == AccessOp::Read ? access_repeats : 1;
    const bool pointer_chase = pattern == AccessPattern::Random &&
                               random_plan->kernel == RandomKernel::PointerChase;
    const size_t launches = pointer_chase ? random_plan->pointer_chase.launch_count() : 1;
    const size_t workers = pointer_chase ? random_plan->pointer_chase.chains_per_launch() : 0;
    // Event creation and all metadata copies precede the measured launch sequence.
    std::vector<KernelInterval> intervals(launches > 1 ? launches : 0);

    CUDA_CHECK(cudaEventRecord(start));

    if (pattern == AccessPattern::Sequential && op == AccessOp::Write)
    {
        gpu_sequential_write_kernel<<<config.grid_size, config.block_size>>>(
            data,
            n,
            checksum_dev);
    }
    else if (pattern == AccessPattern::Sequential && op == AccessOp::Read)
    {
        gpu_sequential_read_kernel<<<config.grid_size, config.block_size>>>(
            data,
            n,
            read_repeats,
            checksum_dev);
    }
    else if (pattern == AccessPattern::Random &&
             op == AccessOp::Read &&
             random_plan->kernel == RandomKernel::Shuffle)
    {
        gpu_random_read_kernel<<<config.grid_size, config.block_size>>>(
            data,
            indices_dev,
            n,
            read_repeats,
            checksum_dev);
    }
    else if (pointer_chase)
    {
        for (size_t launch = 0; launch < launches; ++launch)
        {
            if (launches > 1)
            {
                CUDA_CHECK(cudaEventRecord(intervals[launch].start));
            }
            if (op == AccessOp::Read)
            {
                gpu_pointer_chase_read_kernel<<<config.grid_size, config.block_size>>>(
                    data, next_dev, starts_dev, lengths_dev,
                    launch * workers, workers, read_repeats, checksum_dev);
            }
            else
            {
                gpu_pointer_chase_write_kernel<<<config.grid_size, config.block_size>>>(
                    data, next_dev, starts_dev, lengths_dev,
                    launch * workers, workers, checksum_dev);
            }
            CUDA_CHECK(cudaGetLastError());
            if (launches > 1)
            {
                CUDA_CHECK(cudaEventRecord(intervals[launch].stop));
            }
        }
    }
    else if (pattern == AccessPattern::Random &&
             op == AccessOp::Write &&
             random_plan->kernel == RandomKernel::Shuffle)
    {
        gpu_random_write_kernel<<<config.grid_size, config.block_size>>>(
            data,
            indices_dev,
            n,
            checksum_dev);
    }
    else
    {
        CUDA_CHECK(cudaEventDestroy(start));
        CUDA_CHECK(cudaEventDestroy(stop));
        CUDA_CHECK(cudaFree(checksum_dev));

        if (indices_dev)
        {
            CUDA_CHECK(cudaFree(indices_dev));
        }
        if (next_dev)
        {
            CUDA_CHECK(cudaFree(next_dev));
        }
        if (starts_dev)
        {
            CUDA_CHECK(cudaFree(starts_dev));
        }
        if (lengths_dev)
        {
            CUDA_CHECK(cudaFree(lengths_dev));
        }

        throw std::runtime_error("Unsupported GPU access pattern/op");
    }

    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float elapsed_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&elapsed_ms, start, stop));

    *access_time_us = static_cast<double>(elapsed_ms) * 1000.0;

    if (kernel_time_us != nullptr)
    {
        *kernel_time_us = *access_time_us;
        if (launches > 1)
        {
            *kernel_time_us = 0.0;
            for (const auto &interval : intervals)
            {
                CUDA_CHECK(cudaEventElapsedTime(&elapsed_ms, interval.start, interval.stop));
                *kernel_time_us += static_cast<double>(elapsed_ms) * 1000.0;
            }
        }
    }

    bench::data_t checksum = *checksum_dev;

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));

    if (indices_dev)
    {
        CUDA_CHECK(cudaFree(indices_dev));
    }
    if (next_dev)
    {
        CUDA_CHECK(cudaFree(next_dev));
    }
    if (starts_dev)
    {
        CUDA_CHECK(cudaFree(starts_dev));
    }
    if (lengths_dev)
    {
        CUDA_CHECK(cudaFree(lengths_dev));
    }

    CUDA_CHECK(cudaFree(checksum_dev));

    return checksum;
}
