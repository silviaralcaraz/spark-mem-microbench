#include "utils.hpp"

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

std::string pattern_to_string(LegacyAccessPattern pattern)
{
    switch (pattern)
    {
    case LegacyAccessPattern::SequentialWrite:
        return "sequential_write";
    case LegacyAccessPattern::SequentialRead:
        return "sequential_read";
    case LegacyAccessPattern::RandomRead:
        return "random_read";
    case LegacyAccessPattern::RandomWrite:
        return "random_write";
    case LegacyAccessPattern::TransferH2D:
        return "copy_h2d";
    case LegacyAccessPattern::TransferD2H:
        return "copy_d2h";
    case LegacyAccessPattern::TransferRoundTrip:
        return "copy_roundtrip";
    case LegacyAccessPattern::CrossDevice_CPUWrite_GPURead:
        return "cross_device_cpu_write_gpu_read";
    case LegacyAccessPattern::CrossDevice_GPUWrite_CPURead:
        return "cross_device_gpu_write_cpu_read";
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

bool is_valid_managed_policy(MemAllocator allocator,
                             AccessDevice device,
                             ManagedPolicy policy,
                             LegacyAccessPattern access_pattern)
{
    if (allocator != MemAllocator::CudaMallocManaged)
    {
        return policy == ManagedPolicy::NoPrefetch;
    }

    if (access_pattern == LegacyAccessPattern::CrossDevice_CPUWrite_GPURead ||
        access_pattern == LegacyAccessPattern::CrossDevice_GPUWrite_CPURead)
    {
        return policy == ManagedPolicy::NoPrefetch;
    }

    if (policy == ManagedPolicy::NoPrefetch)
    {
        return true;
    }

    if (policy == ManagedPolicy::PrefetchToCPU)
    {
        return device == AccessDevice::CPU;
    }

    if (policy == ManagedPolicy::PrefetchToGPU)
    {
        return device == AccessDevice::GPU;
    }

    return false;
}

bool is_valid_touch_pattern(LegacyAccessPattern pattern, TouchMode touch_mode)
{
    if (touch_mode == TouchMode::Cold &&
        (pattern == LegacyAccessPattern::SequentialRead ||
         pattern == LegacyAccessPattern::RandomRead)) // Reads are always warm (data must be written first)
    {
        return false;
    }

    return true;
}

bool is_transfer_pattern(LegacyAccessPattern pattern)
{
    return pattern == LegacyAccessPattern::TransferH2D ||
           pattern == LegacyAccessPattern::TransferD2H ||
           pattern == LegacyAccessPattern::TransferRoundTrip;
}

bool is_cross_device_pattern(LegacyAccessPattern pattern)
{
    return pattern == LegacyAccessPattern::CrossDevice_CPUWrite_GPURead ||
           pattern == LegacyAccessPattern::CrossDevice_GPUWrite_CPURead;
}