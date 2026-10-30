#include "transfer_bench.hpp"

#include "cpu_access.hpp"
#include "cuda_check.hpp"
#include "gpu_access.cuh"
#include "timing.hpp"

#include <cuda_runtime.h>
#include <cerrno>
#include <cstring>
#include <sys/mman.h>
#include <stdexcept>

namespace
{
static double compute_transfer_bandwidth_gb_s(size_t bytes, double access_time_us, CopyDirection direction)
{
    if (access_time_us <= 0.0)
    {
        return 0.0;
    }

    size_t effective_bytes = bytes;

    if (direction == CopyDirection::RoundTrip)
    {
        effective_bytes = 2 * bytes;
    }

    double seconds = access_time_us / 1e6;

    return static_cast<double>(effective_bytes) / seconds / 1e9;
}

static double compute_bandwidth_gb_s(size_t bytes, double access_time_us)
{
    if (access_time_us <= 0.0)
    {
        return 0.0;
    }

    return static_cast<double>(bytes) /
           (access_time_us / 1e6) /
           1e9;
}

// Fresh anonymous mappings avoid malloc recycling already-populated pages.
// Both pageable treatments use the same allocation path and page policy.
class HostBuffer
{
public:
    HostBuffer(size_t bytes, CopyBufferMode mode) : bytes_(bytes), mode_(mode) {}
    HostBuffer(const HostBuffer &) = delete;
    HostBuffer &operator=(const HostBuffer &) = delete;
    ~HostBuffer()
    {
        if (ptr_)
        {
            if (mode_ == CopyBufferMode::Pinned) cudaFreeHost(ptr_);
            else munmap(ptr_, bytes_);
        }
    }

    void allocate()
    {
        if (mode_ == CopyBufferMode::Pinned)
            CUDA_CHECK(cudaMallocHost(&ptr_, bytes_));
        else
        {
            void *mapping = mmap(nullptr, bytes_, PROT_READ | PROT_WRITE,
                                 MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            if (mapping == MAP_FAILED)
                throw std::runtime_error(std::string("copy host mmap: ") + std::strerror(errno));
            ptr_ = mapping;
        }
    }

    bench::data_t *data() const { return static_cast<bench::data_t *>(ptr_); }

    void release()
    {
        if (!ptr_) return;
        if (mode_ == CopyBufferMode::Pinned) CUDA_CHECK(cudaFreeHost(ptr_));
        else if (munmap(ptr_, bytes_) != 0)
            throw std::runtime_error(std::string("copy host munmap: ") + std::strerror(errno));
        ptr_ = nullptr;
    }

private:
    void *ptr_ = nullptr;
    size_t bytes_;
    CopyBufferMode mode_;
};

static double timed_cuda_memcpy(void *dst,
                                const void *src,
                                size_t bytes,
                                cudaMemcpyKind kind)
{
    double t0 = now_us();

    CUDA_CHECK(cudaMemcpy(dst, src, bytes, kind));
    CUDA_CHECK(cudaDeviceSynchronize());

    double t1 = now_us();

    return t1 - t0;
}

} // namespace

TransferResult run_explicit_transfer_benchmark(CopyDirection direction,
                                               size_t bytes,
                                               uint32_t cpu_threads,
                                               AccessPattern consumer_pattern,
                                               const RandomAccessPlan *random_plan,
                                               CopyBufferMode buffer_mode)
{
    TransferResult result;

    HostBuffer host_source(bytes, buffer_mode);
    HostBuffer host_destination(bytes, buffer_mode);
    void *device_raw = nullptr;

    try
    {
        // ------------------------------------------------------------
        // Allocation phase
        // ------------------------------------------------------------
        double a0 = now_us();

        if (direction != CopyDirection::D2H)
            host_source.allocate();
        if (direction == CopyDirection::D2H || direction == CopyDirection::RoundTrip)
        {
            host_destination.allocate();
        }

        CUDA_CHECK(cudaMalloc(&device_raw, bytes));
        CUDA_CHECK(cudaDeviceSynchronize());

        double a1 = now_us();
        result.alloc_time_us = a1 - a0;

        auto *host_src = host_source.data();
        auto *host_dst = host_destination.data();
        auto *device_data = static_cast<bench::data_t *>(device_raw);

        size_t n = bytes / sizeof(bench::data_t);
        const bool cpu_to_gpu_pipeline =
            direction == CopyDirection::H2DThenGPURead;
        double pipeline_start_us = 0.0;
        bench::data_t producer_checksum = 0;

        const double init_start_us = now_us();
        GPULaunchConfig gpu_config = make_gpu_launch_config();

        // Sources always contain valid data. Only cold destinations remain
        // untouched. Pinned allocation may itself populate pages in alloc_time_us.
        if (buffer_mode != CopyBufferMode::Cold && host_dst)
        {
            // Populate destination pages with the requested initialization team.
            // Keep zeros distinct from the source pattern for checksum checks.
            const auto signed_n = static_cast<std::int64_t>(n);
#pragma omp parallel for schedule(static) num_threads(cpu_threads)
            for (std::int64_t i = 0; i < signed_n; ++i)
                host_dst[static_cast<size_t>(i)] = 0;
        }
        if (direction == CopyDirection::D2H)
            gpu_initialize(device_data, n, gpu_config);
        else if (buffer_mode != CopyBufferMode::Cold)
        {
            CUDA_CHECK(cudaMemset(device_data, 0, bytes));
            CUDA_CHECK(cudaDeviceSynchronize());
        }

        // ------------------------------------------------------------
        // Prepare source data
        // ------------------------------------------------------------
        if (cpu_to_gpu_pipeline)
        {
            pipeline_start_us = now_us();

            const double p0 = now_us();
            producer_checksum = cpu_sequential_write(host_src, n, cpu_threads);
            const double p1 = now_us();

            result.producer_time_us = p1 - p0;
            result.producer_bandwidth_gb_s = compute_bandwidth_gb_s(
                bytes,
                result.producer_time_us);
        }
        else if (host_src)
        {
            cpu_sequential_write(host_src, n, cpu_threads);
        }

        // Pipeline producer work is already reported separately.
        result.initialization_time_us = (cpu_to_gpu_pipeline ? pipeline_start_us : now_us())
            - init_start_us;

        // ------------------------------------------------------------
        // Transfer and consumer phases
        // ------------------------------------------------------------
        if (direction == CopyDirection::H2D ||
            direction == CopyDirection::H2DThenGPURead)
        {
            result.h2d_time_us = timed_cuda_memcpy(
                device_data,
                host_src,
                bytes,
                cudaMemcpyHostToDevice);

            result.access_time_us = result.h2d_time_us;
        }
        else if (direction == CopyDirection::D2H)
        {
            result.d2h_time_us = timed_cuda_memcpy(
                host_dst,
                device_data,
                bytes,
                cudaMemcpyDeviceToHost);

            result.access_time_us = result.d2h_time_us;

            // Checksum outside measured transfer time
            result.checksum = cpu_sequential_read(host_dst, n, 1);
        }
        else if (direction == CopyDirection::RoundTrip)
        {
            result.h2d_time_us = timed_cuda_memcpy(
                device_data,
                host_src,
                bytes,
                cudaMemcpyHostToDevice);

            result.d2h_time_us = timed_cuda_memcpy(
                host_dst,
                device_data,
                bytes,
                cudaMemcpyDeviceToHost);

            result.access_time_us = result.h2d_time_us + result.d2h_time_us;

            // Checksum outside measured transfer time
            result.checksum = cpu_sequential_read(host_dst, n, 1);
        }

        if (cpu_to_gpu_pipeline)
        {
            result.checksum = gpu_run_access(
                device_data,
                n,
                consumer_pattern,
                AccessOp::Read,
                1,
                random_plan,
                gpu_config,
                &result.consumer_time_us);

            if (result.checksum != producer_checksum)
            {
                throw std::runtime_error(
                    "Explicit H2D/GPU-read checksum mismatch");
            }

            result.consumer_bandwidth_gb_s = compute_bandwidth_gb_s(
                bytes,
                result.consumer_time_us);
            result.end_to_end_time_us = now_us() - pipeline_start_us;
            result.end_to_end_throughput_gb_s = compute_bandwidth_gb_s(
                bytes,
                result.end_to_end_time_us);
            result.access_time_us = result.consumer_time_us;
            result.bandwidth_gb_s = result.consumer_bandwidth_gb_s;
        }

        if (!cpu_to_gpu_pipeline)
        {
            result.bandwidth_gb_s = compute_transfer_bandwidth_gb_s(
                bytes,
                result.access_time_us,
                direction);
        }

        // ------------------------------------------------------------
        // Free phase
        // ------------------------------------------------------------
        double f0 = now_us();

        CUDA_CHECK(cudaFree(device_raw));
        device_raw = nullptr;

        host_source.release();
        host_destination.release();

        CUDA_CHECK(cudaDeviceSynchronize());

        double f1 = now_us();
        result.free_time_us = f1 - f0;
    }
    catch (...)
    {
        if (device_raw)
        {
            try
            {
                cudaFree(device_raw);
            }
            catch (...)
            {
            }
        }

        throw;
    }

    return result;
}