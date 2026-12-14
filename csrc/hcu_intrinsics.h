// SPDX-License-Identifier: MIT
#pragma once

#include <hip/hip_runtime.h>

namespace flash {

// Keep the byte offset immediate for both spellings of the gfx938 load.
template <int Offset, typename Resource>
__device__ __forceinline__ void load_matrix_64x16_b8(Resource src, size_t lds_addr) {
    auto dst = reinterpret_cast<__attribute__((address_space(3))) char*>(lds_addr);
#if __has_builtin(__builtin_hcu_matrix_load_64X16_b8)
    __builtin_hcu_matrix_load_64X16_b8(src, dst, Offset, 1, 1, 0, 0);
#else
    __builtin_hcu_matrix_load_64x16_b8(src, dst, Offset, 1, 1, 0, 0);
#endif
}

// AICC versions differ in whether the two source modifiers are explicit.
template <typename T>
__device__ __forceinline__ auto pack_bf16(T lo, T hi) {
    if constexpr (requires { __builtin_hcu_cvt_pk_bf16_f32(lo, hi, false); }) {
        return __builtin_hcu_cvt_pk_bf16_f32(lo, hi, false);
    } else {
        return __builtin_hcu_cvt_pk_bf16_f32(0, lo, 0, hi, 0);
    }
}

}  // namespace flash
