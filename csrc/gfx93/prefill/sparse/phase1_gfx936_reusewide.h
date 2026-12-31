// Copyright (c) 2025 DeepSeek
// SPDX-License-Identifier: MIT
#pragma once

#include <cstdint>
#include <cstring>

#include "../../../params.h"

namespace gfx93::fwd {

namespace reusewide936 {

inline bool positive_finite_scale(float value) {
    uint32_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
    return bits != 0 && bits < 0x7f800000u;
}

}  // namespace reusewide936

void run_fwd_phase1_reusewide_kernel(const SparseAttnFwdParams& params);

}  // namespace gfx93::fwd
