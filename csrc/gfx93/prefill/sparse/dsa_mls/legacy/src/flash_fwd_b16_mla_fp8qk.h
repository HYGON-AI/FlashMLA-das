#pragma once
#include "flash_fwd_b16_mla.h"

namespace flash {

typedef int dsa_fp8x8_t __attribute__((ext_vector_type(2)));
typedef float dsa_v4f_t __attribute__((ext_vector_type(4)));

union DsaFp8Frag {
    vec4_uint raw;          // 16 B，ds_read_matrix 的目的寄存器
    dsa_fp8x8_t p[2];       // 两个 8 B 的 mmac 操作数
};

// 一条 64x16 b8 转置读：从 LDS 的 1 KiB 区（16 行 × 64 B）读，每 lane 16 B。
__device__ __forceinline__ void dsa_ds_read_b8_64x16(int addr, vec4_uint& reg, int m0_hi) {
#if defined(__gfx938__)
    asm volatile(
        "s_add_u32 m0, %1, %2\n\t"
        "s_nop 0\n\t"
        "ds_read_matrix_trans_format %0, m0 offset:0 element:0x1 row:0x3 col:0x1 alt:0x0\n"
        : "=v"(reg)
        : "s"(addr), "s"(m0_hi)
        :);
#endif
}

__device__ __forceinline__ vec4_fp32 dsa_mmac_fp8(const dsa_fp8x8_t a, const dsa_fp8x8_t b, const vec4_fp32 c) {
#if defined(__gfx938__)
    const dsa_v4f_t cx = __builtin_bit_cast(dsa_v4f_t, c);
    const dsa_v4f_t rx = __builtin_hcu_mmac_f32_16x16x32_fp8_fp8_lit_lts(a, b, cx, true, false);
    return __builtin_bit_cast(vec4_fp32, rx);
#else
    return c;
#endif
}

// 一个 wave 的 Q（16 行 × 576 fp8）→ q8[9]。每个 wave 在 LDS [0,16K) 内独占 4 KiB（4 片），分 3 轮（4+4+1）。
// 行 = head，与 K 的行 = token 使用完全相同的装入与读取方式，保证 Q/K 的 d 排列一致。
__device__ __forceinline__ void dsa_fp8_load_q(const uint8_t* q8_wave_base, DsaFp8Frag q8[9], char* lds_c, int warp_id, int flags) {
    auto desc = tcp_cache_swizzle_func<64, uint8_t>(q8_wave_base);
    const int tid = threadIdx.x % 64;
    const int r = (tid / 8) % 4, slot = tid % 4;
    const int piece = (flags & 2) ? slot : ((slot + 4 - r) & 3);
    const int voff_dw = piece * 4 + (tid / 4) * 144;                       // 144 dword = 576 B/行
    const int lds_base = static_cast<int>(reinterpret_cast<size_t>(lds_c));
    const int m0_hi = (flags & 1) ? static_cast<int>(0x80000000u) : 0;
    #pragma unroll
    for (int round = 0; round < 3; ++round) {
        const int n = (round < 2) ? 4 : 1;
        #pragma unroll
        for (int j = 0; j < n; ++j) {
            const int c = round * 4 + j;
            const int lds_dw = __builtin_amdgcn_readfirstlane((warp_id * 4096 + j * 1024) >> 2);
            inline_buffer_load_dwordx4_lds(lds_c, desc, lds_dw, c * 16, voff_dw);   // 片 c 的列起点 = c*64 B = c*16 dword
        }
        wait_buffer_data_arrived<false>(0);
        #pragma unroll
        for (int j = 0; j < n; ++j) {
            dsa_ds_read_b8_64x16(lds_base + warp_id * 4096 + j * 1024, q8[round * 4 + j].raw, m0_hi);
        }
        wait_lds_data_arrived<false>(0);
    }
}

__device__ __forceinline__ bool dsa_normalize_index_lds(int* index_lds, int seqlen_k) {
    const int tid = threadIdx.x % 64;
    const int warp_id = threadIdx.x / 64;
    const int index_offset = warp_id * 256 + tid * 4;
    bool has_invalid = false;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int local_index = index_offset + i;
        const int index_value = index_lds[local_index];
        const bool invalid = (index_value < 0 || index_value >= seqlen_k);
        has_invalid = has_invalid || invalid;
        index_lds[local_index] = invalid ? -1 : index_value;
    }
    return has_invalid;
}

// QK（fp8）：计算 64 个 token 的 S，写入 s_reg[2][2]（与 bf16 版布局一致：s_reg[g/2][g%2] = 第 g 个 16-token 组）。
template<bool NeedIndexGuard = false, typename SReg>
__device__ __forceinline__ void dsa_qk_topk2048_fast_d576_fp8(
        vec4_uint k8_desc, char* k_lds_c, const DsaFp8Frag q8[9], SReg s_reg[2][2],
        int warp_id, int* index_ptr, int n_loop, int flags, int fallback_index = 0) {
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            s_reg[i][j].u64[0] = 0.0f;
            s_reg[i][j].u64[1] = 0.0f;
        }
    }
    __builtin_amdgcn_sched_barrier(0);

    const int tid = threadIdx.x % 64;
    int idx[4];
    #pragma unroll
    for (int g = 0; g < 4; ++g) idx[g] = index_ptr[n_loop * 64 + g * 16 + (tid / 4)];
    if constexpr (NeedIndexGuard) {
        #pragma unroll
        for (int g = 0; g < 4; ++g) idx[g] = (idx[g] < 0) ? fallback_index : idx[g];
    }
    const int r = (tid / 8) % 4, slot = tid % 4;
    const int swz_dw = ((flags & 2) ? slot : ((slot + 4 - r) & 3)) * 4;
    const int k_base = static_cast<int>(reinterpret_cast<size_t>(k_lds_c));
    const int m0_hi = (flags & 1) ? static_cast<int>(0x80000000u) : 0;

    #pragma unroll
    for (int g = 3; g >= 0; --g) {
        const int voff_dw = swz_dw + idx[g] * 144;                         // 行首 = idx*576 B
        vec4_fp32 acc = s_reg[g / 2][g % 2].f32;
        DsaFp8Frag f[4];

        // 批 A：片 8，仅 wave0 装入 stage 0
        wait_all_warp_arrived();
        if (warp_id == 0) {
            inline_buffer_load_dwordx4_lds(k_lds_c, k8_desc, __builtin_amdgcn_readfirstlane(0), 8 * 16, voff_dw);
        }
        // 批 B：片 4..7，wave w 装片 4+w 到 stage 1（偏移 8 KiB + w KiB）
        wait_all_warp_arrived();
        inline_buffer_load_dwordx4_lds(k_lds_c, k8_desc,
            __builtin_amdgcn_readfirstlane((8192 + warp_id * 1024) >> 2), (4 + warp_id) * 16, voff_dw);
        wait_buffer_data_arrived<true>(1);                                  // A 到位（wave0 在途 A,B → 余 1）

        dsa_ds_read_b8_64x16(k_base, f[0].raw, m0_hi);                      // 片 8
        wait_lds_data_arrived<false>(0);
        acc = dsa_mmac_fp8(q8[8].p[0], f[0].p[0], acc);
        acc = dsa_mmac_fp8(q8[8].p[1], f[0].p[1], acc);

        // 批 C：片 0..3 装到 stage 0（A 已读完，先屏障）
        wait_all_warp_arrived();
        inline_buffer_load_dwordx4_lds(k_lds_c, k8_desc,
            __builtin_amdgcn_readfirstlane((warp_id * 1024) >> 2), warp_id * 16, voff_dw);
        wait_buffer_data_arrived<true>(1);                                  // B 到位（在途 B,C → 余 1）

        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            dsa_ds_read_b8_64x16(k_base + 8192 + j * 1024, f[j].raw, m0_hi);
        }
        wait_lds_data_arrived<false>(3);
        acc = dsa_mmac_fp8(q8[4].p[0], f[0].p[0], acc);
        acc = dsa_mmac_fp8(q8[4].p[1], f[0].p[1], acc);
        wait_lds_data_arrived<false>(2);
        acc = dsa_mmac_fp8(q8[5].p[0], f[1].p[0], acc);
        acc = dsa_mmac_fp8(q8[5].p[1], f[1].p[1], acc);
        wait_lds_data_arrived<false>(1);
        acc = dsa_mmac_fp8(q8[6].p[0], f[2].p[0], acc);
        acc = dsa_mmac_fp8(q8[6].p[1], f[2].p[1], acc);
        wait_lds_data_arrived<false>(0);
        acc = dsa_mmac_fp8(q8[7].p[0], f[3].p[0], acc);
        acc = dsa_mmac_fp8(q8[7].p[1], f[3].p[1], acc);

        wait_buffer_data_arrived<true>(0);                                  // C 到位
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            dsa_ds_read_b8_64x16(k_base + j * 1024, f[j].raw, m0_hi);
        }
        wait_lds_data_arrived<false>(3);
        acc = dsa_mmac_fp8(q8[0].p[0], f[0].p[0], acc);
        acc = dsa_mmac_fp8(q8[0].p[1], f[0].p[1], acc);
        wait_lds_data_arrived<false>(2);
        acc = dsa_mmac_fp8(q8[1].p[0], f[1].p[0], acc);
        acc = dsa_mmac_fp8(q8[1].p[1], f[1].p[1], acc);
        wait_lds_data_arrived<false>(1);
        acc = dsa_mmac_fp8(q8[2].p[0], f[2].p[0], acc);
        acc = dsa_mmac_fp8(q8[2].p[1], f[2].p[1], acc);
        wait_lds_data_arrived<false>(0);
        acc = dsa_mmac_fp8(q8[3].p[0], f[3].p[0], acc);
        acc = dsa_mmac_fp8(q8[3].p[1], f[3].p[1], acc);

        s_reg[g / 2][g % 2].f32 = acc;
    }
}

template<typename Kernel_traits, bool Is_training, bool Is_dropout, bool Is_prefix, bool Is_causal, bool Is_even_MN, bool Is_even_K, bool Return_softmax, bool Is_MTP, int Layout, typename Params>
__global__ void __launch_bounds__(256, 1) flash_mla_dsa_prefill_h64_topk2048_fast_fp8qk_kernel(const Params params) {
#if defined(__gfx938__)
    using Element           = typename Kernel_traits::Element;
    using ElementAccum      = typename Kernel_traits::ElementAccum;
    constexpr int kBlockM   = Kernel_traits::kBlockM;
    constexpr int kBlockN   = Kernel_traits::kBlockN;
    constexpr int kBlockK   = Kernel_traits::kBlockK;
    constexpr int kHeadDim  = Kernel_traits::kHeadDim;
    constexpr int kHeadDimV = Kernel_traits::kHeadDimV;
    constexpr int WARP_M    = Kernel_traits::kWaveM;
    constexpr int WARP_N    = Kernel_traits::kWaveN;
    constexpr int STAGES    = Kernel_traits::STAGES;
    static_assert(kHeadDim == 576 && kHeadDimV == 512 && kBlockM == 64 && kBlockN == 64 && WARP_M == 16 && kBlockK == 32,
                  "S60 fp8 QK: only d576/dv512/h64 fast path");
    {
        const int bidb = blockIdx.z;
        int warp_id_vec = threadIdx.x / 64;
        const int warp_id = __builtin_amdgcn_readfirstlane(warp_id_vec);
        const int m_block = blockIdx.x;
        constexpr bool Is_FlashMLA = !Is_prefix;
        static_assert(Is_FlashMLA, "S60 fp8 QK: no qv");

        int actual_seqlen_q = params.seqlen_q;
        if (m_block * kBlockM >= actual_seqlen_q) return;
        const int warp_seqq_limit = Is_even_MN ? 0 : actual_seqlen_q - m_block * kBlockM;

        extern __shared__ Element smem[];
        Element* q_lds = (Element*)&(smem);
        Element* k_lds = q_lds;
        Element* v_lds = q_lds;
        int* index_lds = (int *)(q_lds + 8 * 1024);
        const int linear_q_start = m_block * kBlockM;
        const int query_idx = linear_q_start / params.ngroups;
        const int q_head_start = linear_q_start - query_idx * params.ngroups;
        constexpr int real_topk = 2048;
        constexpr int n_block_max = real_topk / kBlockN;

        int seqlen_q_stride = params.q_head_stride;
        int seqlen_k_stride = params.k_row_stride;
        int seqlen_v_stride = params.v_row_stride;
        int seqlen_o_stride = params.o_head_stride;

        int64_t row_offset_q, row_offset_k, row_offset_v, row_offset_o, row_offset_lse;
        int *index_ptr = params.sparse_indices
            + bidb * params.sparse_indices_batch_stride
            + query_idx * params.sparse_indices_row_stride
            + (q_head_start / params.ngroups) * params.sparse_indices_head_stride;
        row_offset_q   = bidb * int64_t(params.q_batch_stride) + query_idx * int64_t(params.q_token_stride) + q_head_start * int64_t(params.q_head_stride);
        row_offset_k   = 0;
        row_offset_v   = 0;
        row_offset_o   = bidb * int64_t(params.o_batch_stride) + query_idx * int64_t(params.o_row_stride) + q_head_start * int64_t(params.o_head_stride);
        row_offset_lse = bidb * params.seqlen_q + m_block * kBlockM;

        // bf16 描述符：只供 PV（V 仍读 bf16 的 kv）
        auto q_ptr = prepare_for_matrix_load<kHeadDim>(reinterpret_cast<Element*>(params.q_ptr) + row_offset_q);
        auto k_ptr = prepare_for_matrix_load<kHeadDim>(reinterpret_cast<Element*>(params.k_ptr) + row_offset_k);
        auto v_ptr_buffer = tcp_cache_swizzle_func<64, Element>(reinterpret_cast<Element*>(params.v_ptr) + row_offset_v);
        auto index_ptr_buffer = tcp_cache_swizzle_func<0, int>(reinterpret_cast<int*>(index_ptr));
        auto k_base_ptr = reinterpret_cast<Element*>(params.k_ptr) + row_offset_k;
        // fp8 K 描述符：连续副本 k8[s_kv][576]，沿用 0x40800000 常量（stride 字段不参与 offen 手算寻址）
        auto k8_desc = tcp_cache_swizzle_func<64, uint8_t>(reinterpret_cast<const uint8_t*>(params.k8_ptr));

        // scale：S_true = S_fp8 * (qs*ks)，softmax 用 scale_softmax_log2、epilogue 的 lse 用 scale_softmax，两者都要乘
        const float qk_scale = (*params.scales_q_ptr) * (*params.scales_k_ptr);
        const float sm_log2  = params.scale_softmax_log2 * qk_scale;
        const float sm_nat   = params.scale_softmax * qk_scale;
        const int fp8_flags  = params.fp8_flags;

        int tid = threadIdx.x % 64;
        int* guard_flag = index_lds + 1024;
        if (threadIdx.x == 0) *guard_flag = 0;
        int lds_offset = __builtin_amdgcn_readfirstlane(warp_id * 4 * 64);
        int g_offset_v = tid * 4;
        int g_offset_s = warp_id * 256;
        inline_buffer_load_dwordx4_lds(index_lds, index_ptr_buffer, lds_offset, g_offset_s, g_offset_v);
        int fallback_index = 0;

        vec_Accum<ElementAccum> scores_max[WARP_M / 16];
        vec_Accum<ElementAccum> scores_sum[WARP_M / 16];
        vec4_Accum<ElementAccum> acc_o[(kHeadDimV / kBlockK) * (WARP_M / 16) * (kBlockK / 32)][2];
        scores_max[0].f32[0] = -INFINITY;
        scores_sum[0].f32[0] = 0;
        #pragma unroll
        for (int i = 0; i < (kHeadDimV / kBlockK); ++i) {
            #pragma unroll
            for (int n = 0; n < 2; ++n) {
                acc_o[i][n].f32[0] = 0; acc_o[i][n].f32[1] = 0; acc_o[i][n].f32[2] = 0; acc_o[i][n].f32[3] = 0;
            }
        }

        // Q（fp8）：行 = (query*ngroups + head)，本 wave 的 16 行从 linear_q_start + warp_id*16 起
        DsaFp8Frag q8[9];
        {
            const uint8_t* q8_base = reinterpret_cast<const uint8_t*>(params.q8_ptr)
                                     + static_cast<size_t>(linear_q_start + warp_id * WARP_M) * kHeadDim;
            dsa_fp8_load_q(q8_base, q8, reinterpret_cast<char*>(smem), warp_id, fp8_flags);
        }
        wait_buffer_data_arrived<true>(0);   // index_lds 的首批装入对全部 wave 可见后才能读索引
        if (dsa_normalize_index_lds(index_lds, params.seqlen_k)) *guard_flag = 1;
        wait_all_warp_arrived();
        const bool need_guard = __builtin_amdgcn_readfirstlane(*guard_flag) != 0;

        auto pv_indexed = &pv_mla_dsa_h64_topk2048_fast_d576<true, false, kHeadDim, kHeadDimV, kBlockM, 256, kBlockN, WARP_M, 256, STAGES, Element, ElementAccum, Is_even_MN>;

        for (int n_block_loop = 0; n_block_loop < 16; ++n_block_loop) {
            int warp_seqkv_limit = 0;
            int warp_offset_in_seqkv = n_block_loop * kBlockN;
            vec4_Accum<ElementAccum> s_reg[(WARP_M / 16) * (kBlockN / 32)][2];
            dsa_qk_topk2048_fast_d576_fp8<true>(k8_desc, reinterpret_cast<char*>(smem), q8, s_reg, warp_id, index_lds, n_block_loop, fp8_flags, fallback_index);
            if (need_guard) {
                prefill_dsa_apply_mask_gfx938<vec4_Accum<ElementAccum>, WARP_M, kBlockN, 1>(s_reg, index_lds, warp_offset_in_seqkv, real_topk);
            }

            prefill_mla_softmax_rescale_o<false, true, vec4_Accum<ElementAccum>, vec_Accum<ElementAccum>, kHeadDimV, kBlockK, WARP_M, kBlockN, 1>(s_reg, scores_max, scores_sum, acc_o, sm_log2);

            union_vec2_f16x2<Element> p_reg[(WARP_M / 16) * (kBlockN / 32)][2];
            prefill_mla_convert_pk_type<WARP_M, kBlockN, Element, ElementAccum, 1>(p_reg, s_reg);

            pv_indexed(k_base_ptr, k_ptr, v_ptr_buffer, q_lds, k_lds, v_lds, p_reg, acc_o, warp_id, seqlen_q_stride, seqlen_k_stride, seqlen_v_stride, index_lds, fallback_index, params.v_batch_stride, n_block_loop, warp_seqq_limit, warp_seqkv_limit);
        }

        wait_all_warp_arrived();
        if (threadIdx.x == 0) *guard_flag = 0;
        lds_offset = __builtin_amdgcn_readfirstlane(warp_id * 4 * 64);
        g_offset_v = tid * 4;
        g_offset_s = 1024 + warp_id * 256;
        inline_buffer_load_dwordx4_lds(index_lds, index_ptr_buffer, lds_offset, g_offset_s, g_offset_v);
        flash::wait_buffer_data_arrived<true>(0);
        if (dsa_normalize_index_lds(index_lds, params.seqlen_k)) *guard_flag = 1;
        wait_all_warp_arrived();
        const bool need_guard_2 = __builtin_amdgcn_readfirstlane(*guard_flag) != 0;

        for (int n_block_loop = 16; n_block_loop < n_block_max; ++n_block_loop) {
            int warp_seqkv_limit = 0;
            int n_loop_real = n_block_loop - 16;
            int warp_offset_in_seqkv = n_block_loop * kBlockN;
            vec4_Accum<ElementAccum> s_reg[(WARP_M / 16) * (kBlockN / 32)][2];
            dsa_qk_topk2048_fast_d576_fp8<true>(k8_desc, reinterpret_cast<char*>(smem), q8, s_reg, warp_id, index_lds, n_loop_real, fp8_flags, fallback_index);
            if (need_guard_2) {
                prefill_dsa_apply_mask_gfx938<vec4_Accum<ElementAccum>, WARP_M, kBlockN, 1>(s_reg, index_lds, warp_offset_in_seqkv, real_topk);
            }

            prefill_mla_softmax_rescale_o<false, true, vec4_Accum<ElementAccum>, vec_Accum<ElementAccum>, kHeadDimV, kBlockK, WARP_M, kBlockN, 1>(s_reg, scores_max, scores_sum, acc_o, sm_log2);

            union_vec2_f16x2<Element> p_reg[(WARP_M / 16) * (kBlockN / 32)][2];
            prefill_mla_convert_pk_type<WARP_M, kBlockN, Element, ElementAccum, 1>(p_reg, s_reg);

            pv_indexed(k_base_ptr, k_ptr, v_ptr_buffer, q_lds, k_lds, v_lds, p_reg, acc_o, warp_id, seqlen_q_stride, seqlen_k_stride, seqlen_v_stride, index_lds, fallback_index, params.v_batch_stride, n_loop_real, warp_seqq_limit, warp_seqkv_limit);
        }

        vec_Accum<ElementAccum> lse[WARP_M / 16];
        float* sink_ptr = params.attn_sink == nullptr ? nullptr : params.attn_sink + q_head_start;
        prefill_dsa_epilugue_rescale_acco<WARP_M, kBlockK, kHeadDimV, false, ElementAccum, vec_Accum<ElementAccum>, 1>(acc_o, lse, scores_max, scores_sum, sm_nat, 0, sink_ptr);

        constexpr bool Is_Interleave = true;
        int lane_id = threadIdx.x & 63;
        if (params.softmax_lse_ptr != nullptr) {
            prefill_mla_epilogue_store_lse<WARP_M, Is_even_MN, false, Is_Interleave, ElementAccum, vec_Accum<ElementAccum>, 1>(lse, params.softmax_lse_ptr, row_offset_lse, warp_id, lane_id, 0, actual_seqlen_q - m_block * kBlockM);
        }
        if (params.scores_max_ptr != nullptr && (lane_id >> 4) == 0) {
            const int row = warp_id * WARP_M + (lane_id & 15);
            if (row < actual_seqlen_q - m_block * kBlockM) {
                const float max_fp8 = scores_max[0].f32[0];
                params.scores_max_ptr[row_offset_lse + row] =
                    (max_fp8 == -INFINITY) ? -INFINITY : max_fp8 * sm_nat;
            }
        }
        Element* o_ptr = reinterpret_cast<Element *>(params.o_ptr) + row_offset_o;
        prefill_mla_epilogue_store_output<kHeadDimV, kBlockM, kBlockK, WARP_M, Is_even_MN, Is_Interleave, false, Element, ElementAccum, 1>(o_ptr, acc_o, m_block, warp_id, lane_id, seqlen_o_stride, actual_seqlen_q);
    }
#endif
}

}  // namespace flash
