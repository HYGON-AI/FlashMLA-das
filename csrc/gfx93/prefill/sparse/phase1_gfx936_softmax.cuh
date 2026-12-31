#pragma once

#include "softmax.h"

namespace flash::gfx936 {
using namespace hute;

#if defined(__gfx936__)
using Float2 = float __attribute__((ext_vector_type(2)));

__device__ __forceinline__ Float2 multiply_pair(Float2 a, Float2 b) {
    Float2 result;
    asm("v_pk_mul_f32 %0, %1, %2" : "=v"(result) : "v"(a), "v"(b));
    return result;
}

__device__ __forceinline__ void multiply_o128(v4f* output, float scale) {
    const Float2 factor = {scale, scale};
    #pragma unroll
    for (int i = 0; i < 32; ++i) {
        const Float2 xy = {output[i].x, output[i].y};
        const Float2 zw = {output[i].z, output[i].w};
        const Float2 a = multiply_pair(xy, factor);
        const Float2 b = multiply_pair(zw, factor);
        output[i].x = a.x;
        output[i].y = a.y;
        output[i].z = b.x;
        output[i].w = b.y;
    }
}

// Preserve the original row state, reductions, exponentials, and rounding.
// Pair only the independent output multiplications in each softmax step.
struct PackedSoftmax : flash::Softmax<1> {
    static constexpr int kNRows = 1;
    using TensorT = typename flash::Softmax<1>::TensorT;
    using flash::Softmax<1>::row_max;
    using flash::Softmax<1>::row_sum;

    template<bool IsFirst, bool CheckInf = false, typename Scores>
    __device__ __forceinline__ void softmax_rescale_o_prefill_4x1(
        Scores& scores, v4f* output, float scale_log2) {
        static_assert(decltype(size<0>(scores))::value == kNRows);
        if constexpr (IsFirst) {
            flash::reduce_max<true>(scores, row_max);
            flash::scale_apply_exp2(scores, row_max, scale_log2);
            flash::reduce_sum<true>(scores, row_sum);
        } else {
            Tensor previous = make_fragment_like(row_max);
            hute::copy(row_max, previous);
            flash::reduce_max<false>(scores, row_max);
            #pragma unroll
            for (int mi = 0; mi < size(row_max); ++mi) {
                const float maximum = !CheckInf ? row_max(mi) :
                    (row_max(mi) == -INFINITY ? 0.0f : row_max(mi));
                const float factor = __builtin_amdgcn_exp2f((previous(mi) - maximum) * scale_log2);
                row_sum(mi) *= factor;
                multiply_o128(output, factor);
            }
            flash::scale_apply_exp2(scores, row_max, scale_log2);
            flash::reduce_sum<false>(scores, row_sum);
        }
    }

    template<bool Dropout = false, bool Split = false>
    __device__ __forceinline__ TensorT normalize_softmax_lse_prefill_4x1(
        v4f* output, float scale, float dropout_scale = 1.0f) {
        SumOp<float> sum_op;
        quad_allreduce_(row_sum, row_sum, sum_op);
        TensorT lse = make_fragment_like(row_sum);
        #pragma unroll
        for (int mi = 0; mi < 1; ++mi) {
            const float sum = row_sum(mi);
            const float inverse = (sum == 0.0f || sum != sum) ? 1.0f : 1.0f / sum;
            lse(mi) = (sum == 0.0f || sum != sum) ? (Split ? -INFINITY : INFINITY) :
                row_max(mi) * scale + __logf(sum);
            const float factor = !Dropout ? inverse : inverse * dropout_scale;
            multiply_o128(output, factor);
        }
        return lse;
    }
};
#else
using PackedSoftmax = flash::Softmax<1>;
#endif
}
