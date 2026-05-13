#pragma once

#include <cuda_runtime.h>

#include <sstream>
#include <stdexcept>

#define CUDA_CHECK(call)                                                        \
    do {                                                                        \
        cudaError_t err__ = (call);                                             \
        if (err__ != cudaSuccess) {                                             \
            std::ostringstream oss__;                                           \
            oss__ << "CUDA error at " << __FILE__ << ":" << __LINE__           \
                  << " -> " << cudaGetErrorString(err__);                      \
            throw std::runtime_error(oss__.str());                              \
        }                                                                       \
    } while (0)

