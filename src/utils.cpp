#include "utils.hpp"

#include <stdexcept>

std::string pointer_chase_layout_to_string(PointerChaseLayout layout)
{
    switch (layout)
    {
    case PointerChaseLayout::Global:
        return "global";
    case PointerChaseLayout::ChunkedConcurrent:
        return "chunked_concurrent";
    case PointerChaseLayout::ChunkedSerial:
        return "chunked_serial";
    }
    return "unknown";
}

std::string experiment_mode_to_string(ExperimentMode mode)
{
    switch (mode)
    {
    case ExperimentMode::SingleDevice:
        return "single_device";
    case ExperimentMode::ProducerConsumer:
        return "producer_consumer";
    case ExperimentMode::ExplicitCopy:
        return "explicit_copy";
    }

    return "unknown";
}

std::string allocator_to_string(MemAllocator kind)
{
    switch (kind)
    {
    case MemAllocator::Malloc:
        return "malloc";
    case MemAllocator::CudaMalloc:
        return "cudaMalloc";
    case MemAllocator::CudaMallocManaged:
        return "cudaMallocManaged";
    case MemAllocator::CudaHostAlloc:
        return "cudaHostAlloc";
    case MemAllocator::MallocPlusCudaHostRegistered:
        return "mallocPlusCudaHostRegistered";
    case MemAllocator::MmapSmall:
        return "mmap_small";
    case MemAllocator::MmapTHP:
        return "mmap_thp";
    }

    return "unknown";
}

std::string device_to_string(AccessDevice device)
{
    switch (device)
    {
    case AccessDevice::CPU:
        return "CPU";
    case AccessDevice::GPU:
        return "GPU";
    }

    return "unknown";
}

std::string touch_mode_to_string(TouchMode mode)
{
    switch (mode)
    {
    case TouchMode::Cold:
        return "cold";
    case TouchMode::Warm:
        return "warm";
    }

    return "unknown";
}

std::string managed_policy_to_string(ManagedPolicy policy)
{
    switch (policy)
    {
    case ManagedPolicy::NotApplicable:
        return "not_applicable";
    case ManagedPolicy::NoPrefetch:
        return "no_prefetch";
    case ManagedPolicy::PrefetchToCPU:
        return "prefetch_to_cpu";
    case ManagedPolicy::PrefetchToGPU:
        return "prefetch_to_gpu";
    }

    return "unknown";
}

std::string cpu_read_kernel_to_string(CpuReadKernel kernel)
{
    switch (kernel)
    {
    case CpuReadKernel::NotApplicable:
        return "not_applicable";
    case CpuReadKernel::Scalar:
        return "scalar";
    case CpuReadKernel::CacheAware:
        return "cache_aware";
    }

    return "unknown";
}
std::string random_kernel_to_string(RandomKernel kernel)
{
    switch (kernel)
    {
    case RandomKernel::NotApplicable:
        return "not_applicable";
    case RandomKernel::Shuffle:
        return "shuffle";
    case RandomKernel::PointerChase:
        return "pointer_chase";
    }

    return "unknown";
}

std::string size_label(size_t bytes)
{
    std::ostringstream oss;

    if (bytes >= bench::GiB && bytes % bench::GiB == 0)
    {
        oss << (bytes >> 30) << "GiB";
    }
    else if (bytes >= bench::MiB && bytes % bench::MiB == 0)
    {
        oss << (bytes >> 20) << "MiB";
    }
    else if (bytes >= bench::KiB && bytes % bench::KiB == 0)
    {
        oss << (bytes >> 10) << "KiB";
    }
    else
    {
        oss << bytes << "B";
    }

    return oss.str();
}

bool is_valid_combination(MemAllocator allocator, AccessDevice device)
{
    // CudaMalloc is only valid with GPU device, even in the DGX Spark,
    // when trying to access the mem from the CPU, it will fail with an invalid pointer error.
    // Plain malloc remains valid for GPU access on DGX Spark and is intentionally benchmarked.
    if (allocator == MemAllocator::CudaMalloc)
    {
        return device == AccessDevice::GPU;
    }

    return true;
}

std::string copy_buffer_mode_to_string(CopyBufferMode mode)
{
    switch (mode)
    {
    case CopyBufferMode::Cold: return "cold";
    case CopyBufferMode::Pretouched: return "pretouched";
    case CopyBufferMode::Pinned: return "pinned";
    }
    throw std::runtime_error("Unknown copy buffer mode");
}
