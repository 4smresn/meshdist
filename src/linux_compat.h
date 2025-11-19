#pragma once

#include <chrono>
#include <cstdint>

static inline std::uint32_t GetTickCount() {
    using namespace std::chrono;
    const auto ms = duration_cast<milliseconds>(steady_clock::now().time_since_epoch());
    return static_cast<std::uint32_t>(ms.count());
}
