/**
 * @file constants.hpp
 * @author Silvia
 * @brief
 * @version 0.1
 * @date 15-05-2026
 *
 * @copyright Copyright (c) 2026
 *
 */
#pragma once

#include <cstddef>
#include <cstdint>

namespace bench
{

    using data_t = uint64_t;
    using index_t = uint32_t;

    constexpr size_t KiB = 1024ull;
    constexpr size_t MiB = 1024ull * KiB;
    constexpr size_t GiB = 1024ull * MiB;

    constexpr int DEFAULT_GPU_BLOCK_SIZE = 256;
    constexpr uint64_t DEFAULT_RANDOM_SEED = 12345;

} // namespace bench