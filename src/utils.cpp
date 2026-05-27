#include "utils.hpp"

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

std::string datatype_to_string(DataType dtype)
{
    switch (dtype)
    {
    case DataType::Float32:
        return "float32";
    case DataType::Float64:
        return "float64";
    case DataType::Int32:
        return "int32";
    case DataType::Int64:
        return "int64";
    case DataType::Int16:
        return "int16";
    }
    return "unknown";
}

size_t datatype_size_bytes(DataType dtype)
{
    switch (dtype)
    {
    case DataType::Float32:
    case DataType::Int32:
        return 4;
    case DataType::Float64:
    case DataType::Int64:
        return 8;
    case DataType::Int16:
        return 2;
    }
    return 0;
}

std::string pattern_to_string(AccessPattern pattern)
{
    switch (pattern)
    {
    case AccessPattern::SequentialWrite:
        return "sequential_write";
    case AccessPattern::SequentialRead:
        return "sequential_read";
    case AccessPattern::RandomRead:
        return "random_read";
    case AccessPattern::TransferH2D:
        return "copy_h2d";
    case AccessPattern::TransferD2H:
        return "copy_d2h";
    case AccessPattern::TransferRoundTrip:
        return "copy_roundtrip";
    case AccessPattern::CrossDevice_CPUWrite_GPURead:
        return "cross_device_cpu_write_gpu_read";
    case AccessPattern::CrossDevice_GPUWrite_CPURead:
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

std::string architecture_to_string(ArchitectureType arch)
{
    switch (arch)
    {
    case ArchitectureType::Discrete:
        return "Discrete";
    case ArchitectureType::Spark:
        return "Spark (ATS)";
    case ArchitectureType::GraceHopper:
        return "GraceHopper (NVLink+ATS)";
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

bool can_access_allocator(MemAllocator allocator,
                          AccessDevice device,
                          ArchitectureType arch)
{
    // Pinned memory: always accessible from both sides
    if (allocator == MemAllocator::CudaHostAlloc ||
        allocator == MemAllocator::MallocPlusCudaHostRegistered)
    {
        return true;
    }

    // Managed memory: always accessible
    if (allocator == MemAllocator::CudaMallocManaged)
    {
        return true;
    }

    // Host malloc: only CPU access
    if (allocator == MemAllocator::Malloc)
    {
        return device == AccessDevice::CPU;
    }

    // GPU malloc: depends on architecture
    if (allocator == MemAllocator::CudaMalloc)
    {
        if (device == AccessDevice::GPU)
            return true;

        // CPU access to GPU memory
        if (device == AccessDevice::CPU)
        {
            // Only GraceHopper supports this (NVLink+ATS)
            return arch == ArchitectureType::GraceHopper;
        }
    }

    return false;
}

bool is_valid_combination(MemAllocator allocator, AccessDevice device, ArchitectureType arch)
{
    // Malloc can only be accessed by CPU in discrete architectures
    if (allocator == MemAllocator::Malloc && device == AccessDevice::GPU && arch == ArchitectureType::Discrete)
    {
        return false;
    }

    // cudaMalloc can only be accessed by GPU
    if (allocator == MemAllocator::CudaMalloc && device == AccessDevice::CPU)
    {
        // CPU→GPU access via cudaMalloc requires pinned memory (CudaHostAlloc, etc.) in UMA/NVLink Systems
        return false;
    }

    return true;
}

bool is_valid_managed_policy(MemAllocator allocator,
                             AccessDevice device,
                             ManagedPolicy policy,
                             AccessPattern access_pattern)
{
    if (allocator != MemAllocator::CudaMallocManaged)
    {
        return policy == ManagedPolicy::NotApplicable;
    }

    if (access_pattern == AccessPattern::CrossDevice_CPUWrite_GPURead ||
        access_pattern == AccessPattern::CrossDevice_GPUWrite_CPURead)
    {
        return policy == ManagedPolicy::NotApplicable;
    }

    if (policy == ManagedPolicy::NotApplicable)
    {
        return false;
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

bool is_valid_touch_pattern(AccessPattern pattern, TouchMode touch_mode)
{
    if (touch_mode == TouchMode::Cold &&
        (pattern == AccessPattern::SequentialRead ||
         pattern == AccessPattern::RandomRead))
    {
        return false;
    }

    return true;
}

bool is_transfer_pattern(AccessPattern pattern)
{
    return pattern == AccessPattern::TransferH2D ||
           pattern == AccessPattern::TransferD2H ||
           pattern == AccessPattern::TransferRoundTrip;
}

bool is_cross_device_pattern(AccessPattern pattern)
{
    return pattern == AccessPattern::CrossDevice_CPUWrite_GPURead ||
           pattern == AccessPattern::CrossDevice_GPUWrite_CPURead;
}