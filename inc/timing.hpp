#pragma once

#include <chrono>

inline double now_us()
{
    using clock = std::chrono::steady_clock;
    static const auto t0 = clock::now();

    auto dt = std::chrono::duration<double, std::micro>(clock::now() - t0);
    return dt.count();
}