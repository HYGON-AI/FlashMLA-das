#pragma once

#include "phase1.cuh"

namespace gfx93::fwd {

struct Gfx936SmallPrefillKernel : KernelTemplate_B_H_64<512, true, false, true, true, true, false> {
    static __device__ __forceinline__ void devfunc(const SparseAttnFwdParams& params) {
#if defined(__gfx936__)
        KernelTemplate_B_H_64<512, true, false, true, true, true, false>::template devfunc<true, true>(params);
#endif
    }
};

static __global__ void gfx936_merge_small_prefill(
    const float* partial_out, const float* partial_sum, const float* partial_maximum,
    const float* sink, hytlass::bfloat16_t* out, float* lse, float* maximum,
    int rows, int splits, float scale) {
    constexpr int waves = 4;
    const int row = blockIdx.x * waves + __builtin_amdgcn_readfirstlane(threadIdx.x / 64);
    const int lane = threadIdx.x % 64;
    if (row >= rows) return;

    float max_logit = -INFINITY;
    for (int part = 0; part < splits; ++part) {
        max_logit = fmaxf(max_logit, partial_maximum[part * rows + row]);
    }
    const bool empty = max_logit == -INFINITY;
    const float scale_log2 = scale * CUDART_L2E_F;
    const float anchor = empty ? 0.0f : max_logit;
    float sum = 0.0f;
    for (int part = 0; part < splits; ++part) {
        const int offset = part * rows + row;
        const float value = partial_sum[offset];
        sum += value > 0.0f ? value * exp2f((partial_maximum[offset] - anchor) * scale_log2) : 0.0f;
    }
    // The public LSE and maximum exclude the attention sink.
    const float scaled_maximum = max_logit * scale;
    const float final_lse = empty ? INFINITY : scaled_maximum + logf(sum);
    float sink_scale = 1.0f;
    const float sink_value = sink[row % 64];
    if (sink_value == INFINITY) {
        sink_scale = 0.0f;
    } else if (!empty) {
        const float delta = (scaled_maximum - sink_value) * CUDART_L2E_F + log2f(sum);
        const float e = exp2f(-fabsf(delta));
        sink_scale = (delta >= 0.0f ? 1.0f : e) / (1.0f + e);
    }
    float acc[8] = {};
    for (int part = 0; part < splits; ++part) {
        const int offset = part * rows + row;
        const float value = partial_sum[offset];
        const float weight = !empty && value > 0.0f ?
            value * exp2f((partial_maximum[offset] - anchor) * scale_log2) / sum : 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            acc[i] += weight * partial_out[(part * rows + row) * 512 + lane + i * 64];
        }
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        uint32_t bits = __float_as_uint(acc[i] * sink_scale);
#if FLASH_MLA_BF16_TYPE == 1
        bits += 0x8000u;
#endif
        out[row * 512 + lane + i * 64].storage = uint16_t(bits >> 16);
    }
    if (lane == 0) {
        lse[row] = final_lse;
        maximum[row] = scaled_maximum;
    }
}

void run_fwd_phase1_small_d512_kernel(const SparseAttnFwdParams& params, float* partial_maximum) {
    SparseAttnFwdParams split_params = params;
    split_params.max_logits = partial_maximum;
    auto kernel = &sparse_attn_fwd_kernel<Gfx936SmallPrefillKernel>;
    kernel<<<dim3(1, params.s_q, params.split_num_splits), 256, 20480, params.stream>>>(split_params);
    KU_CHECK_KERNEL_LAUNCH();
    const int rows = params.s_q * params.h_q;
    gfx936_merge_small_prefill<<<(rows + 3) / 4, 256, 0, params.stream>>>(
        params.split_o_accum, params.split_lse_accum, partial_maximum,
        params.attn_sink, params.out, params.lse, params.max_logits, rows, params.split_num_splits, params.sm_scale);
    KU_CHECK_KERNEL_LAUNCH();
}

}  // namespace gfx93::fwd
