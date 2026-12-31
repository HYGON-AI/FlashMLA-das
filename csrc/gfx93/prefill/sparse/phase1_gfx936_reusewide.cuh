/*
MIT License

Copyright (c) 2025 DeepSeek

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
*/

#pragma once

#include <ATen/dtk_macros.h>
#include <hip/hip_runtime.h>

#include "phase1.cuh"

// Resident16 lazy margin8 with a wave-wide cache for four index tiles.
namespace gfx93::fwd::reusewide936 {

#if defined(__gfx936__)
typedef __bf16 phase1_bf16x8_t __attribute__((ext_vector_type(8)));
typedef char R22LdsChar __attribute__((address_space(3)));
typedef int R22LdsInt __attribute__((address_space(3)));
typedef phase1_bf16x8_t R22LdsBf16x8 __attribute__((address_space(3)));
typedef phase1_bf16x4_t R25LdsBf16x4 __attribute__((address_space(3)));
typedef float R25LdsFloat __attribute__((address_space(3)));
typedef float R27Float4 __attribute__((ext_vector_type(4)));
typedef R27Float4 R27LdsFloat4 __attribute__((address_space(3)));

template<int IMM>
__forceinline__ __device__ void r22_qk_tile_chunk(const phase1_bf16x8_t& q_data, const R22LdsChar* k_ptr, v4f& acc)
{
    union Bf16_storage {
        phase1_bf16x8_t data_128;
        phase1_bf16x4_t data_64[2];
    };
    Bf16_storage q_reg;
    Bf16_storage k_reg;
    q_reg.data_128 = q_data;
    k_reg.data_128 = *reinterpret_cast<const R22LdsBf16x8*>(k_ptr + IMM);
#if defined(__gfx938__) && __has_builtin(__builtin_hcu_mmac_f32_16x16x16_bf16_lit_lts)
    acc = __builtin_hcu_mmac_f32_16x16x16_bf16_lit_lts(q_reg.data_64[0], k_reg.data_64[0], acc, true, false);
    acc = __builtin_hcu_mmac_f32_16x16x16_bf16_lit_lts(q_reg.data_64[1], k_reg.data_64[1], acc, true, false);
#else
    acc = __builtin_amdgcn_mmac_f32_16x16x16bf16(q_reg.data_64[0], k_reg.data_64[0], acc);
    acc = __builtin_amdgcn_mmac_f32_16x16x16bf16(q_reg.data_64[1], k_reg.data_64[1], acc);
#endif
}

template<int COLUMN, int SLAB>
__forceinline__ __device__ void r5_headpv_tile(
    const phase1_bf16x4_t& p, int smem_i, int lane_offset, v4f* output)
{
    static_assert(COLUMN >= 0 && COLUMN < 4 && SLAB >= 0 && SLAB < 4);
    union Bf16_storage {
        phase1_bf16x8_t data_128;
        phase1_bf16x4_t data_64[2];
    };
    Bf16_storage v;

    const int v_addr = smem_i + lane_offset +
        (1 - COLUMN / 2) * 2048 + (COLUMN & 1) * 512;
    v.data_128 = __builtin_amdgcn_ds_read_m32x16f16_alt(
        (__attribute__((address_space(3))) __fp16*)(v_addr), (6 - 2 * SLAB) * 2048);
    constexpr int n = SLAB * 4 + COLUMN;
    output[n * 2] = __builtin_amdgcn_mmac_f32_16x16x16bf16(
        p, v.data_64[0], output[n * 2]);
    output[n * 2 + 1] = __builtin_amdgcn_mmac_f32_16x16x16bf16(
        p, v.data_64[1], output[n * 2 + 1]);
}

template<int D_QK, bool HAVE_TOPK_LENGTH, bool IS_TOPK_2048,
         bool USE_ATTN_SINK, bool CACHE_INDICES_IN_LDS>
__device__ __forceinline__ void r5_resident16_headpv_devfunc(const SparseAttnFwdParams& params) {
    using Base = KernelTemplate_B_H_64<D_QK, HAVE_TOPK_LENGTH, IS_TOPK_2048,
                                     USE_ATTN_SINK, CACHE_INDICES_IN_LDS>;
    using Element = typename Base::Element;
    using index_t = typename Base::index_t;
    static constexpr int B_H = Base::B_H, B_TOPK = Base::B_TOPK, D_V = Base::D_V;
    static constexpr bool SPLIT_KV = false, DECODE_C_LOAD = false;
    static_assert(D_QK == 512, "D512 probe");

    const int tidx = threadIdx.x;
    static constexpr int kBlockM = B_H;
    static constexpr int kBlockN = B_TOPK;
    static constexpr int kHeadDim = D_QK;
    static constexpr int kHeadDimV = D_V;
    const int warp_idx = __builtin_amdgcn_readfirstlane(tidx / 64);
    const int s_q_idx = blockIdx.y;
    const int bidh = blockIdx.x;
    const int lane_idx = tidx % 64;
    const int split_batch_idx = blockIdx.z;
    const bool direct_decode = (!SPLIT_KV) && params.split_b > 0;
    const int batch_idx = SPLIT_KV ? split_batch_idx / params.split_num_splits : (direct_decode ? split_batch_idx : 0);
    const int split_idx = SPLIT_KV ? split_batch_idx - batch_idx * params.split_num_splits : 0;
    const int split_begin = SPLIT_KV ? split_idx * params.split_partition_size : 0;

    extern __shared__ Element smem[];

    Element* q_lds = (Element*)&(smem);
    Element* v_lds = q_lds;
    const index_t row_offset_q = ((SPLIT_KV || direct_decode) ? batch_idx * static_cast<index_t>(params.split_stride_q_b) : 0) +
                                 s_q_idx * static_cast<index_t>(params.stride_q_s_q) +
                                 bidh * kBlockM * params.stride_q_h_q;
    Tensor gQ = make_tensor(make_gmem_ptr(reinterpret_cast<Element *>(params.q) + row_offset_q),
                                Shape<Int<kBlockM>, Int<kHeadDim>>{},
                                make_stride(params.stride_q_h_q, _1{}));

    const index_t row_offset_k = 0 * params.stride_kv_h_kv;

    Tensor gK = make_tensor(make_gmem_ptr(reinterpret_cast<Element *>(params.kv) + row_offset_k),
                                Shape<Int<kBlockN>, Int<kHeadDim>>{},
                                make_stride(params.stride_kv_s_kv, _1{}));
    const index_t row_offset_topk = ((SPLIT_KV || direct_decode) ? batch_idx * static_cast<index_t>(params.split_stride_indices_b) : 0) +
                                    s_q_idx * static_cast<index_t>(params.stride_indices_s_q) +
                                    split_begin;
    int* gIndices = reinterpret_cast<int *>(params.indices) + row_offset_topk;
    typedef  __bf16  __fp16x8_t __attribute__((ext_vector_type(8)));
    typedef  __bf16  __fp16x4_t __attribute__((ext_vector_type(4)));
    typedef  __bf16  __fp16x2_t __attribute__((ext_vector_type(2)));

    union Bf16_storage {
        __fp16x8_t data_128;
        __fp16x4_t data_64[2];
        __fp16x2_t data_32[4];
        uint16_t data_array[8];
    };
    union Bf16_storage_x4 {
        __fp16x4_t data_64;
        __fp16x2_t data_32[2];
        uint16_t data[4];
    };

    const int topk_length_idx = (SPLIT_KV || direct_decode) ? batch_idx * params.s_q + s_q_idx : s_q_idx;
    const int global_topk_length = HAVE_TOPK_LENGTH ? __ldg(params.topk_length + topk_length_idx) : params.topk;
    const int topk_length = SPLIT_KV ? max(0, min(global_topk_length, split_begin + params.split_partition_size) - split_begin) : global_topk_length;

#if defined(__gfx938__)

    if constexpr (D_QK == 576 && HAVE_TOPK_LENGTH && !SPLIT_KV && !DECODE_C_LOAD) {
        if (!direct_decode && global_topk_length == 0) {
            const int empty_head = bidh * kBlockM + warp_idx * 16 + lane_idx % 16;
            const index_t empty_o_offset =
                s_q_idx * static_cast<index_t>(params.h_q * params.d_v) +
                static_cast<index_t>(empty_head) * params.d_v;
            Element* empty_out = reinterpret_cast<Element*>(params.out) + empty_o_offset;
            const Bf16_storage empty_zero{};
            #pragma unroll
            for (int ni = 0; ni < 16; ++ni) {
                const int empty_col = (lane_idx / 16) * 8 + ni * 32;
                *reinterpret_cast<__fp16x8_t*>(empty_out + empty_col) = empty_zero.data_128;
            }
            if (lane_idx / 16 == 0) {
                const index_t empty_stat_offset =
                    s_q_idx * static_cast<index_t>(params.h_q) + empty_head;
                reinterpret_cast<float*>(params.lse)[empty_stat_offset] = INFINITY;
                reinterpret_cast<float*>(params.max_logits)[empty_stat_offset] = -INFINITY;
            }
            return;
        }
    }
#endif
    const int static_topk = SPLIT_KV ? max(0, min(params.topk, split_begin + params.split_partition_size) - split_begin) : params.topk;
    const int num_topk_blocks = HAVE_TOPK_LENGTH ? ku::ceil_div(topk_length, (int)B_TOPK) :
                                (IS_TOPK_2048 ? 2048 / B_TOPK : ku::ceil_div(static_topk, (int)B_TOPK));
    flash::r13::PrefillSoftmax<true> softmax;
    float raw_anchor=-INFINITY;
    float local_raw_maximum=-INFINITY;
    struct PtrWrapper {
        uint32_t former;
        uint32_t latter;
    };
    PtrWrapper glob_ptr_q;
    *(uint64_t*)&glob_ptr_q = reinterpret_cast<uint64_t>(gQ.data().get());
    glob_ptr_q.latter |= ((params.stride_q_h_q * 2) << 16);
    glob_ptr_q.latter |= 0x40000000;
    uint32x4_t global_addr_q = {0};
    global_addr_q[0] = (glob_ptr_q.former);
    global_addr_q[1] = (glob_ptr_q.latter);
    global_addr_q[2] = 64;
    global_addr_q[3] = 0x00020000;

    PtrWrapper glob_ptr_k;
    *(uint64_t*)&glob_ptr_k = reinterpret_cast<uint64_t>(gK.data().get());
    glob_ptr_k.latter |= ((params.stride_kv_s_kv * 2) << 16);
    glob_ptr_k.latter |= 0x40000000;
    uint32x4_t global_addr_k = {0};
    global_addr_k[0] = (glob_ptr_k.former);
    global_addr_k[1] = (glob_ptr_k.latter);
    global_addr_k[2] = params.s_kv;
    global_addr_k[3] = 0x00020000;

    Bf16_storage q_reg[16];
    static constexpr int kQkChunks = D_QK / 32;
    for (int i = 0; i < kQkChunks; i++)
    {
        constexpr int elements_per_thread = 8;
        int row = lane_idx % 16;
        int col = lane_idx / 16;
        int row_offset = row + warp_idx * 16;
        int col_offset = col * 8;
        int offset_v = col_offset * 2 + i * 32 * 2;
        q_reg[i].data_128 = __builtin_amdgcn_buffer_load_dwordx4(global_addr_q, row_offset, offset_v, false, true);
    }

    __syncthreads();

    v4f acco_f32[32];
    for (int i = 0; i < 32; i++)
    {
        acco_f32[i].x = 0.0f;
        acco_f32[i].y = 0.0f;
        acco_f32[i].z = 0.0f;
        acco_f32[i].w = 0.0f;
    }
    auto float2bf16 = [] (float s) -> uint16_t {
        uint32_t x32 = reinterpret_cast<uint32_t const &>(s);
        #ifndef FLASH_MLA_BF16_TYPE
        #define FLASH_MLA_BF16_TYPE 0
        #endif
        #if FLASH_MLA_BF16_TYPE == 1
        x32 += 0x8000u;
        #endif
        return uint16_t(x32 >> 16);
    };

    typedef uint32_t pp_u32x2_t __attribute__((ext_vector_type(2)));
    const int pp_lane32 = lane_idx % 32;

    const int pp_voff = (lane_idx / 32) * 64 + (((pp_lane32 / 8) ^ (lane_idx % 4)) & 3) * 16;

    const int pp_k_lane = ((lane_idx % 16) / 8) * 1024 + ((lane_idx % 16) % 8) * 64 +
                          ((((lane_idx % 16) / 2) ^ (lane_idx / 16)) & 3) * 16;
    const int pp_v_lane = 16 * (lane_idx ^ ((lane_idx >> 3) & 3)) + (lane_idx >= 32 ? 512 : 0);
    const int pp_eff_len = HAVE_TOPK_LENGTH ? topk_length : params.topk;

    int r5_index64_safe_row = params.s_kv;
    uint64_t r5_index64_valid_mask = 0;
    auto pp_load_indices = [&] (const int tile, unsigned& valid_mask) -> int {
        // Calls visit tiles in order; the current tile retains its own mask/io.
        if ((tile & 3) == 0) {
            const int slot = tile * 16 + lane_idx;
            int raw = -1;
            if (slot < pp_eff_len && slot < params.topk) {
                raw = __ldg(gIndices + slot);
            }
            const bool valid = raw >= 0 && raw < params.s_kv;
            r5_index64_safe_row = valid ? raw : params.s_kv;
            r5_index64_valid_mask = static_cast<uint64_t>(__ballot(valid));
        }
        const int slice = (tile & 3) * 16;
        valid_mask = static_cast<unsigned>(r5_index64_valid_mask >> slice) & 0xffffu;
        return __shfl(r5_index64_safe_row,
            slice + (warp_idx & 1) * 8 + (lane_idx & 31) / 4, 64);
    };

    auto pp_issue_batch = [&] (auto begin_c, auto count_c, const pp_u32x2_t io) {
        constexpr int Begin = decltype(begin_c)::value;
        constexpr int Count = decltype(count_c)::value;
        #pragma unroll
        for (int j = Begin; j < Begin + Count; ++j) {
            const int pair = 7 - (warp_idx >> 1) - 2 * j;
            {
                int lds_addr = static_cast<int>(reinterpret_cast<size_t>(smem)) + (7 - pair) * 2048 + (warp_idx & 1) * 1024;
                lds_addr = __builtin_amdgcn_readfirstlane(lds_addr);
                const int offset_s = pair * 128;
                __builtin_amdgcn_sched_barrier(0);
                asm volatile("s_mov_b32 m0, %1 \n\t"
                    "s_nop 0 \n\t"
                    "buffer_load_dwordx4 %0, %2, %3 idxen offen offset:0 lds \n"
                    :: "v"(io), "s"(lds_addr), "s"(global_addr_k), "s"(offset_s)
                    : "m0", "memory");
                __builtin_amdgcn_sched_barrier(0);
            }
        }
    };

    auto run_tiles = [&] () {
        const int num_tiles = (pp_eff_len + 15) / 16;
        if (num_tiles <= 0) {
            return;
        }
        const R22LdsChar* const smem_c = (const R22LdsChar*)reinterpret_cast<size_t>(smem);
        const int smem_i = static_cast<int>(reinterpret_cast<size_t>(smem));

        pp_u32x2_t io;
        io[1] = pp_voff;
        unsigned current_valid_mask = 0;
        io[0] = pp_load_indices(0, current_valid_mask);
        asm volatile("s_waitcnt vmcnt(0) \n\t s_barrier\n\t" ::: "memory");
        pp_issue_batch(std::integral_constant<int, 0>{}, std::integral_constant<int, 4>{}, io);

        for (int t = 0; t < num_tiles; ++t) {
            const bool has_next = (t + 1) < num_tiles;
            v4f accs;
            accs.x = 0.0f;
            accs.y = 0.0f;
            accs.z = 0.0f;
            accs.w = 0.0f;

            __builtin_amdgcn_sched_barrier(0);
            asm volatile("s_waitcnt vmcnt(2) \n\t s_barrier\n\t" ::: "memory");
            __builtin_amdgcn_sched_barrier(0);

            const R22LdsChar* const k_ptr = smem_c + pp_k_lane;
            #define PP_QK(P) \
                r22_qk_tile_chunk<(7 - (P)) * 2048 + 512>(q_reg[2 * (P) + 1].data_128, k_ptr, accs); \
                r22_qk_tile_chunk<(7 - (P)) * 2048>(q_reg[2 * (P)].data_128, k_ptr, accs);
            PP_QK(7)
            PP_QK(6)
            PP_QK(5)
            PP_QK(4)

            __builtin_amdgcn_sched_barrier(0);
            asm volatile("s_waitcnt vmcnt(0) \n\t s_barrier\n\t" ::: "memory");
            __builtin_amdgcn_sched_barrier(0);
            unsigned next_valid_mask = 0;
            if (has_next) {
                io[0] = pp_load_indices(t + 1, next_valid_mask);

                asm volatile("s_waitcnt vmcnt(0) \n\t" ::: "memory");
                    }
            PP_QK(3)
            PP_QK(2)
            PP_QK(1)
            PP_QK(0)
            #undef PP_QK

            Tensor scores = make_tensor<float>(Shape<_1, _4>{});
            #pragma unroll
            for (int i=0;i<4;++i) {
                const int token=lane_idx/16+i*4;
                scores(0,i)=(current_valid_mask & (1u<<token))?accs[i]:-INFINITY;
            }
            float r25_tile_alpha = 1.0f;
            const float previous_anchor = raw_anchor;
            flash::MaxOp<float> maximum_op;
            auto tile_maximum = make_fragment_like(softmax.row_max);
            flash::thread_reduce_<true>(scores, tile_maximum, maximum_op);
            local_raw_maximum = maximum_op(local_raw_maximum, tile_maximum(0));
            if (t == 0 || __any(tile_maximum(0) > raw_anchor)) {
                flash::quad_allreduce_(tile_maximum, tile_maximum, maximum_op);
                if (t == 0 || tile_maximum(0) > raw_anchor) {
                    const float candidate = tile_maximum(0) + 8.0f / params.sm_scale_div_log2;
                    union { float f; uint32_t u; } anchor_bits, scaled_bits;
                    anchor_bits.f = candidate;
                    scaled_bits.f = candidate * params.sm_scale_div_log2;
                    raw_anchor = (anchor_bits.u & 0x7f800000u) != 0x7f800000u &&
                        (scaled_bits.u & 0x7f800000u) != 0x7f800000u ? candidate : tile_maximum(0);
                }
            }
            if (t != 0 && previous_anchor != raw_anchor) {
                const float finite_anchor = raw_anchor == -INFINITY ? 0.0f : raw_anchor;
                r25_tile_alpha = __builtin_amdgcn_exp2f(
                    (previous_anchor - finite_anchor) * params.sm_scale_div_log2);
            }
            if (t != 0) softmax.row_sum(0) *= r25_tile_alpha;
            auto anchor_tensor = make_fragment_like(softmax.row_max);
            anchor_tensor(0) = raw_anchor;
            flash::scale_apply_exp2(scores, anchor_tensor, params.sm_scale_div_log2);
            if (t == 0) flash::reduce_sum<true>(scores, softmax.row_sum);
            else flash::reduce_sum<false>(scores, softmax.row_sum);
            const uint32_t a=uint32_t(float2bf16(scores(0,0)))|(uint32_t(float2bf16(scores(0,1)))<<16);
            const uint32_t b=uint32_t(float2bf16(scores(0,2)))|(uint32_t(float2bf16(scores(0,3)))<<16);
            const uint32_t peer_a=__shfl_xor(a,16,64);
            const uint32_t peer_b=__shfl_xor(b,16,64);
            const bool odd=(lane_idx&16)!=0;
            const uint32_t t0=odd?((peer_a>>16)|(a&0xffff0000u)):((a&0xffffu)|(peer_a<<16));
            const uint32_t t1=odd?((peer_b>>16)|(b&0xffff0000u)):((b&0xffffu)|(peer_b<<16));
            const uint32_t peer_t0=__shfl_xor(t0,32,64);
            const uint32_t peer_t1=__shfl_xor(t1,32,64);
            Bf16_storage_x4 p;
            const uint32_t low=((lane_idx&32)!=0)?peer_t1:t0;
            const uint32_t high=((lane_idx&32)!=0)?t1:peer_t0;
            p.data[0]=uint16_t(low);
            p.data[1]=uint16_t(low>>16);
            p.data[2]=uint16_t(high);
            p.data[3]=uint16_t(high>>16);
            if (t != 0) {
                if (__any(r25_tile_alpha != 1.0f)) {
                    flash::gfx936::multiply_o128(acco_f32, r25_tile_alpha);
                }
            }

            #define R5_HEADPV_SLAB(S) \
                r5_headpv_tile<0, (S)>(p.data_64, smem_i, pp_v_lane, acco_f32); \
                r5_headpv_tile<1, (S)>(p.data_64, smem_i, pp_v_lane, acco_f32); \
                r5_headpv_tile<2, (S)>(p.data_64, smem_i, pp_v_lane, acco_f32); \
                r5_headpv_tile<3, (S)>(p.data_64, smem_i, pp_v_lane, acco_f32);

            #define PP_FREE4(PA, PB, PC, PD) \
                __builtin_amdgcn_sched_barrier(0); \
                asm volatile("s_barrier\n\t" ::: "memory"); \
                __builtin_amdgcn_sched_barrier(0); \
                if (has_next) { \
                    pp_issue_batch(std::integral_constant<int, (7-PA)/2>{}, std::integral_constant<int, 2>{}, io); \
                }
            R5_HEADPV_SLAB(3)
            R5_HEADPV_SLAB(2)
            PP_FREE4(7, 6, 5, 4)
            R5_HEADPV_SLAB(1)
            R5_HEADPV_SLAB(0)
            PP_FREE4(3, 2, 1, 0)
            #undef R5_HEADPV_SLAB
            #undef PP_FREE4
            current_valid_mask = next_valid_mask;
        }
    };

    run_tiles();
    softmax.row_max(0) = local_raw_maximum;
    flash::MaxOp<float> maximum_op;
    flash::quad_allreduce_(softmax.row_max, softmax.row_max, maximum_op);

    flash::SumOp<float> r25_sum_op;
    flash::quad_allreduce_(softmax.row_sum, softmax.row_sum, r25_sum_op);
    const float sum = softmax.row_sum(0);
    const float inv_sum = (sum == 0.f || sum != sum) ? 1.f : 1.f / sum;
    const float lse = (sum == 0.f || sum != sum) ? INFINITY :
        raw_anchor * params.sm_scale + __logf(sum);

    float attn_sink_o_scale = 1.0f;
    if constexpr (USE_ATTN_SINK) {
        float rAttn_sink = __ldg((float*)params.attn_sink + bidh * kBlockM + lane_idx % 16 + warp_idx * 16);
        if (flash::is_positive_infinity(rAttn_sink)) {
            attn_sink_o_scale = 0.0f;
        } else if (!flash::is_positive_infinity(lse)) {

            float sink_delta = (lse - rAttn_sink) * CUDART_L2E_F;
            float sink_exp_neg_abs = __builtin_amdgcn_exp2f(-fabsf(sink_delta));
            attn_sink_o_scale = (sink_delta >= 0.0f ? 1.0f : sink_exp_neg_abs)
                / (1.0f + sink_exp_neg_abs);
        }
    }

    flash::gfx936::multiply_o128(acco_f32, inv_sum);
    const int head = warp_idx * 16 + lane_idx % 16;
    if (lane_idx < 16) {
        const index_t stat_offset = s_q_idx * static_cast<index_t>(params.h_q) +
                                    bidh * kBlockM + head;
        reinterpret_cast<float*>(params.lse)[stat_offset] = lse;
        reinterpret_cast<float*>(params.max_logits)[stat_offset] =
            HAVE_TOPK_LENGTH && topk_length == 0 ? -INFINITY :
                softmax.row_max(0) * params.sm_scale;
    }
    const index_t row = bidh * kBlockM + head;
    const index_t row_offset =
        s_q_idx * static_cast<index_t>(params.h_q * params.d_v) + row * params.d_v;
    auto maybe_apply_attn_sink = [&] (float value) -> float {
        if constexpr (USE_ATTN_SINK) return value * attn_sink_o_scale;
        else return value;
    };
    auto* output_stage = reinterpret_cast<uint32_t*>(smem);
    #pragma unroll
    for (int n = 0; n < 16; ++n) {
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            const uint32_t lo = float2bf16(maybe_apply_attn_sink(acco_f32[n * 2][e]));
            const uint32_t hi = float2bf16(maybe_apply_attn_sink(acco_f32[n * 2 + 1][e]));
            const int pair = lane_idx / 16 + e * 4;
            output_stage[head * 16 + (pair ^ ((head & 3) * 4))] = lo | (hi << 16);
        }
        asm volatile("s_waitcnt lgkmcnt(0)\n\t" ::: "memory");
        const int column = (lane_idx / 16) * 8;
        const int pair = column / 2 ^ ((head & 3) * 4);
        const __fp16x8_t value = *reinterpret_cast<const __fp16x8_t*>(
            output_stage + head * 16 + pair);
        __builtin_nontemporal_store(value, reinterpret_cast<__fp16x8_t*>(
            reinterpret_cast<Element*>(params.out) + row_offset + n * 32 + column));
        asm volatile("s_waitcnt lgkmcnt(0)\n\t" ::: "memory");
    }

}

__device__ __forceinline__ bool r5_low_reuse_partial(
    const SparseAttnFwdParams& params, int row, int other, int length) {
    const int lane = threadIdx.x % 64;
    const int slot = lane * 10;
    const int* indices = static_cast<const int*>(params.indices);
    const int* current = indices + int64_t(row) * params.stride_indices_s_q;
    const int* neighbor = indices + int64_t(other) * params.stride_indices_s_q;
    // Shared sorted sparse lists often have the same suffix despite a moving window.
    const int tail = length - 1;
    if (current[tail] == neighbor[tail] &&
        current[tail - 1] == neighbor[tail - 1] &&
        current[tail - 2] == neighbor[tail - 2]) return false;
    bool found = false;
    if (slot < length) {
        const int key = current[slot];
        int lo = max(0, slot - 32), hi = min(length, slot + 33);
        #pragma unroll 1
        while (lo < hi) {
            const int mid = (lo + hi) / 2;
            const int value = neighbor[mid];
            if (value < key) lo = mid + 1;
            else hi = mid;
        }
        found = key >= 0 && key < params.s_kv && lo < length && neighbor[lo] == key;
    }
    const int shared = __popcll(__ballot(found));
    const int samples = (length + 9) / 10;
    return __builtin_amdgcn_readfirstlane(shared) * 2 < samples;
}

__device__ __forceinline__ bool r5_low_reuse(const SparseAttnFwdParams& params) {
    union { float f; uint32_t u; } scale_bits, log2_bits;
    scale_bits.f = params.sm_scale;
    log2_bits.f = params.sm_scale_div_log2;
    if (params.topk != 640 || params.s_q < 64 ||
        scale_bits.u == 0 || scale_bits.u >= 0x7f800000u ||
        log2_bits.u == 0 || log2_bits.u >= 0x7f800000u) return false;
    const int row = blockIdx.y;
    const int other = row == 0 ? 1 : row - 1;
    const int lane = threadIdx.x % 64;
    const int* indices = static_cast<const int*>(params.indices);
    const int* lengths = static_cast<const int*>(params.topk_length);
    const int length = min(640, max(0, lengths[row]));
    const int other_length = min(640, max(0, lengths[other]));
    if (length != 640 || other_length != 640) {
        if (length < 256 || length != other_length) return false;
        return r5_low_reuse_partial(params, row, other, length);
    }
    const int* current = indices + int64_t(row) * params.stride_indices_s_q;
    const int* neighbor = indices + int64_t(other) * params.stride_indices_s_q;
    const int key = current[lane * 10];
    int lo = max(0, lane * 10 - 32), hi = min(640, lane * 10 + 33);
    #pragma unroll 1
    while (lo < hi) {
        const int mid = (lo + hi) / 2;
        const int value = neighbor[mid];
        if (value < key) lo = mid + 1;
        else hi = mid;
    }
    const bool found = key >= 0 && key < params.s_kv && lo < 640 && neighbor[lo] == key;
    const int shared = __popcll(__ballot(found));
    return __builtin_amdgcn_readfirstlane(shared) < 32;
}

#endif

}  // namespace gfx93::fwd::reusewide936
