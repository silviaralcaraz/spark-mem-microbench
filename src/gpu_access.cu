#include "gpu_access.cuh"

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

bench::data_t gpu_run_access(bench::data_t *data,
                             size_t n,
                             AccessPattern pattern,
                             AccessOp op,
                             uint32_t access_repeats,
                             const std::vector<bench::index_t> *indices_host,
                             const GPULaunchConfig &config,
                             double *access_time_us)
{
    if (access_time_us == nullptr)
    {
        throw std::runtime_error("gpu_run_access received null access_time_us pointer");
    }

    bench::data_t *checksum_dev = nullptr;
    CUDA_CHECK(cudaMallocManaged(&checksum_dev, sizeof(bench::data_t)));

    *checksum_dev = 0;
    CUDA_CHECK(cudaDeviceSynchronize());

    bench::index_t *indices_dev = nullptr;

    // For sharing the indexes, cudaMalloc is used to ensure GPU access (but it is not part of the benchmark payload)
    if (pattern == AccessPattern::Random)
    {
        if (indices_host == nullptr || indices_host->empty())
        {
            CUDA_CHECK(cudaFree(checksum_dev));
            throw std::runtime_error("Random access requires indices_host");
        }

        CUDA_CHECK(cudaMalloc(&indices_dev,
                              indices_host->size() * sizeof(bench::index_t)));

        CUDA_CHECK(cudaMemcpy(indices_dev,
                              indices_host->data(),
                              indices_host->size() * sizeof(bench::index_t),
                              cudaMemcpyHostToDevice));

        CUDA_CHECK(cudaDeviceSynchronize());
    }

    cudaEvent_t start;
    cudaEvent_t stop;

    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    const uint32_t read_repeats = op == AccessOp::Read ? access_repeats : 1;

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
    else if (pattern == AccessPattern::Random && op == AccessOp::Read)
    {
        gpu_random_read_kernel<<<config.grid_size, config.block_size>>>(
            data,
            indices_dev,
            n,
            read_repeats,
            checksum_dev);
    }
    else if (pattern == AccessPattern::Random && op == AccessOp::Write)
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

        throw std::runtime_error("Unsupported GPU access pattern/op");
    }

    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float elapsed_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&elapsed_ms, start, stop));

    *access_time_us = static_cast<double>(elapsed_ms) * 1000.0;

    bench::data_t checksum = *checksum_dev;

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));

    if (indices_dev)
    {
        CUDA_CHECK(cudaFree(indices_dev));
    }

    CUDA_CHECK(cudaFree(checksum_dev));

    return checksum;
}