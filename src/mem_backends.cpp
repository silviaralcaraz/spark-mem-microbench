#include "mem_backends.hpp"

void *allocate_memory(MemAllocator kind, size_t bytes)
{
    void *ptr = nullptr;

    switch (kind)
    {
    case MemAllocator::Malloc:
        ptr = std::malloc(bytes);
        if (!ptr)
        {
            throw std::bad_alloc();
        }
        break;

    case MemAllocator::CudaMalloc:
        CUDA_CHECK(cudaMalloc(&ptr, bytes));
        break;

    case MemAllocator::CudaMallocManaged:
        CUDA_CHECK(cudaMallocManaged(&ptr, bytes));
        break;

    case MemAllocator::CudaHostAlloc:
        CUDA_CHECK(cudaHostAlloc(&ptr, bytes, cudaHostAllocDefault));
        break;

    case MemAllocator::MallocPlusCudaHostRegistered:
        ptr = std::malloc(bytes);
        if (!ptr)
        {
            throw std::bad_alloc();
        }
        CUDA_CHECK(cudaHostRegister(ptr, bytes, cudaHostRegisterDefault));
        break;
    }
    return ptr;
}

void free_memory(MemAllocator kind, void *ptr)
{
    if(!ptr)
    {
        return;
    }

    switch (kind)
    {
    case MemAllocator::Malloc:
        std::free(ptr);
        break;      

    case MemAllocator::CudaMalloc:
    case MemAllocator::CudaMallocManaged:
        CUDA_CHECK(cudaFree(ptr));
        break;

    case MemAllocator::CudaHostAlloc:
        CUDA_CHECK(cudaFreeHost(ptr));
        break;

    case MemAllocator::MallocPlusCudaHostRegistered:
        CUDA_CHECK(cudaHostUnregister(ptr));
        std::free(ptr);
        break;  
    }
}