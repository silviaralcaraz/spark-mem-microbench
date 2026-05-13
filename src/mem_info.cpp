#include "mem_info.hpp"

long SparkMemoryInfo::estimated_allocatable_kb() const
{
    if (huge_pages_total != 0 && huge_pages_total != -1)
    {
        return huge_pages_free * huge_page_size_kb;
    }

    long total = 0;

    if (mem_available_kb > 0)
    {
        total += mem_available_kb;
    }

    if (swap_free_kb > 0)
    {
        total += swap_free_kb;
    }

    return total;
}

SparkMemoryInfo read_spark_memory_info()
{
    SparkMemoryInfo info;

    std::ifstream file("/proc/meminfo");
    if (!file)
    {
        return info;
    }

    std::string key;
    long value;
    std::string rest_of_line;

    while (file >> key >> value)
    {
        if (key == "MemAvailable:")
        {
            info.mem_available_kb = value;
        }
        else if (key == "SwapFree:")
        {
            info.swap_free_kb = value;
        }
        else if (key == "HugePages_Total:")
        {
            info.huge_pages_total = value;
        }
        else if (key == "HugePages_Free:")
        {
            info.huge_pages_free = value;
        }
        else if (key == "Hugepagesize:")
        {
            info.huge_page_size_kb = value;
        }

        std::getline(file, rest_of_line);
    }

    return info;
}

CudaMemoryInfo read_cuda_memory_info()
{
    CudaMemoryInfo info;

    cudaError_t err = cudaMemGetInfo(&info.free_bytes, &info.total_bytes);

    if (err != cudaSuccess)
    {
        info.free_bytes = 0;
        info.total_bytes = 0;
        cudaGetLastError();
    }

    return info;
}