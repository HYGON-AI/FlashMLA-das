#pragma once

#include "hytlass_ext.h"

#include "splitkv_mla.h"

#include <kerutils/kerutils.cuh>

#include "utils.h"
#include "components/dequant.h"
#include "components/helpers.h"
#include "config.h"
#include "model1_buffer_load.cuh"
#include "softmax.h"
#include <cstring>
#include <atomic>
using namespace hute;

namespace gfx93::decode::sparse_fp8 {
#define CUDART_L2E_F            1.442695041F

#if defined(__gfx938__)
extern "C" __device__ model1_buffer::Words4 load_v32_row(
    model1_buffer::Words4, uint32_t, uint32_t, uint32_t, uint32_t)
    __asm("llvm.amdgcn.struct.buffer.load.v4i32");
#endif

#ifndef FLASH_MLA_M1_BUFFER_LOAD
#define FLASH_MLA_M1_BUFFER_LOAD 1
#endif

#if defined(__gfx928__)
// gfx928 Q-load fallback 的 LDS 写入由 lgkmcnt 跟踪（原 buffer_load...lds 由 vmcnt 原子跟踪）。
// readback 前必须等到 LDS 写入完成，否则读到未写完的残留数据 → NaN/Inf。
#define FLASH_MLA_Q_SYNC(N) asm volatile("s_waitcnt vmcnt(0) \n s_waitcnt lgkmcnt(0) \n s_barrier")
#else
#define FLASH_MLA_Q_SYNC(N) asm volatile("s_waitcnt vmcnt(" #N ") \n s_barrier")
#endif

// ---- KernelTemplate 的 V32 系列 / MODEL1 家族辅助函数（static，可直接内联，不依赖 this）----

template<ModelType MODEL_TYPE, int NUM_HEADS, bool HAVE_TOPK_LENGTH>
__device__ __forceinline__ auto
KernelTemplate<MODEL_TYPE, NUM_HEADS, HAVE_TOPK_LENGTH>::dequant_fp8_to_bf16(const Fp8_storage& data0, float kv_scale, int idx)
    -> std::tuple<Element, Element, Element, Element> {
    #if defined(__gfx938__)
    auto res1 = __builtin_amdgcn_cvt_pk_f32_fp8(data0.fp8_array[idx / 4], false);
    auto res2 = __builtin_amdgcn_cvt_pk_f32_fp8(data0.fp8_array[idx / 4], true);
    auto f1 = res1[0];
    auto f2 = res1[1];
    auto f3 = res2[0];
    auto f4 = res2[1];
    #else
    const auto fp8x2_low = *reinterpret_cast<const __hip_fp8x2_storage_t*>(&data0.fp8_array[idx / 4]);
    const auto fp8x2_high = *(reinterpret_cast<const __hip_fp8x2_storage_t*>(&(data0.fp8_array[idx / 4])) + 1);
    auto f1 = flash::fp8e4m3_to_fp32(static_cast<__hip_fp8_storage_t>((fp8x2_low << 8) >> 8));
    auto f2 = flash::fp8e4m3_to_fp32(static_cast<__hip_fp8_storage_t>((fp8x2_low >> 8)));
    auto f3 = flash::fp8e4m3_to_fp32(static_cast<__hip_fp8_storage_t>((fp8x2_high << 8) >> 8));
    auto f4 = flash::fp8e4m3_to_fp32(static_cast<__hip_fp8_storage_t>((fp8x2_high) >> 8));
    #endif
    f1 *= kv_scale;
    f2 *= kv_scale;
    f3 *= kv_scale;
    f4 *= kv_scale;
    hytlass::NumericConverter<Element, float, hytlass::FloatRoundStyle::round_toward_zero> convert_;
    return {convert_(f1), convert_(f2), convert_(f3), convert_(f4)};
}

template<ModelType MODEL_TYPE, int NUM_HEADS, bool HAVE_TOPK_LENGTH>
__device__ __forceinline__ auto
KernelTemplate<MODEL_TYPE, NUM_HEADS, HAVE_TOPK_LENGTH>::issue_kv_loads(const SparseAttnDecodeParams& params, int token_index, int col_idx, bool is_extra)
    -> PfKV {
    PfKV pf;
    uint8_t* k_ptr = is_extra ? (uint8_t*)params.extra_kv : (uint8_t*)params.kv;
    int page_block_size = is_extra ? params.extra_page_block_size : params.page_block_size;
    int64_t k_block_stride = is_extra ? params.stride_extra_kv_block : params.stride_kv_block;
    int64_t k_row_stride = is_extra ? params.stride_extra_kv_row : params.stride_kv_row;
    #if defined(__gfx938__)
    if constexpr (MODEL_TYPE == ModelType::V32 && !HAVE_TOPK_LENGTH && (NUM_HEADS == 32 || NUM_HEADS == 64)) {
        // One 656-byte record per token. The hardware combines the record
        // index with an intra-row offset, including for KV views over 4 GiB.
        if (params.topk == (NUM_HEADS == 32 ? 2048 : 512) && page_block_size == 64 &&
            k_row_stride == 656 && k_block_stride == 64 * 656 &&
            params.num_blocks > 0 && params.num_blocks <= INT32_MAX / 64 &&
            !is_extra && !(reinterpret_cast<uintptr_t>(k_ptr) & 15)) {
            const uint64_t ptr = reinterpret_cast<uint64_t>(k_ptr);
            const uint32_t extent = uint32_t(params.num_blocks) * 64u;
            const model1_buffer::Words4 desc{
                uint32_t(__builtin_amdgcn_readfirstlane(uint32_t(ptr))),
                uint32_t(__builtin_amdgcn_readfirstlane(uint32_t(ptr >> 32))) | (656u << 16),
                uint32_t(__builtin_amdgcn_readfirstlane(extent)), 0x00020000u};
            auto vec = [&](uint32_t byte) {
                // A masked token (-1) is outside the descriptor and reads zero.
                return load_v32_row(desc, uint32_t(token_index), byte, 0, 0);
            };
            if constexpr (NUM_HEADS == 32) {
                const auto scales = vec(512u);
                #pragma unroll
                for (int i = 0; i < 4; ++i) pf.scales[i] = __uint_as_float(scales[i]);
                pf.rope0.data_128 = vec(528u + col_idx * 32u);
                pf.rope1.data_128 = vec(544u + col_idx * 32u);
                #pragma unroll
                for (int i = 0; i < 4; ++i) pf.kB[i].data_128_raw = vec(col_idx * 16u + i * 64u);
                #pragma unroll
                for (int i = 0; i < 4; ++i) pf.kA[i].data_128_raw = vec(256u + col_idx * 16u + i * 64u);
            } else {
                const auto scales = vec(512u);
                #pragma unroll
                for (int i = 0; i < 4; ++i) pf.scales[i] = __uint_as_float(scales[i]);
                pf.rope0.data_128 = vec(528u + col_idx * 32u);
                pf.rope1.data_128 = vec(544u + col_idx * 32u);
                #pragma unroll
                for (int i = 0; i < 4; ++i) pf.kA[i].data_128_raw = vec(256u + col_idx * 16u + i * 64u);
                #pragma unroll
                for (int i = 0; i < 4; ++i) pf.kB[i].data_128_raw = vec(col_idx * 16u + i * 64u);
            }
            return pf;
        }
    }
    #endif
    #if defined(__gfx938__) && FLASH_MLA_M1_BUFFER_LOAD
    if constexpr (MODEL_TYPE == ModelType::MODEL1) {
        const int blocks = is_extra ? params.extra_num_blocks : params.num_blocks;
        if (k_row_stride == 584 && model1_buffer::eligible(k_ptr, blocks, page_block_size, k_block_stride))
            return model1_buffer::load<PfKV>(k_ptr, blocks, page_block_size, k_block_stride, token_index, col_idx);
    }
    #endif
    int block_index = token_index == -1 ? 0 : (int)((uint32_t)token_index / (uint32_t)page_block_size);
    int rel_idx_in_block = (uint32_t)token_index % (uint32_t)page_block_size;
    const int64_t offset_k = (int64_t)(block_index) * k_block_stride;
    uint8_t* gK_base;
    if constexpr (IS_V32_LIKE) {
        // V32: 512 fp8 + 4 fp32 scales + 64 bf16 rope.
        // V32_ROPE_FP8: same NoPE, rope as e4m3 + one fp32 scale (kv_format_rope_fp8.h).
        #if defined(__gfx938__)
        if constexpr (NUM_HEADS == 64) {
            if (page_block_size == 64 && k_row_stride == 656 && k_block_stride == 42640) {
                // The original -1 sentinel maps to physical block 0, relative token 63.
                const uint32_t safe_token = token_index == -1 ? 63u : static_cast<uint32_t>(token_index);
                const uint64_t token_with_page_padding = static_cast<uint64_t>(safe_token)
                    + static_cast<uint64_t>(safe_token >> 6);
                const int64_t byte_offset = static_cast<int64_t>(token_with_page_padding * uint64_t{656});
                gK_base = k_ptr + byte_offset;
            } else {
                gK_base = k_ptr + offset_k + rel_idx_in_block * k_row_stride;
            }
        } else
        #endif
        {
            gK_base = k_ptr + offset_k + rel_idx_in_block * k_row_stride;
        }
        float* scale_ptr = (float*)(gK_base + HEAD_DIM_NOPE);
        if (token_index == -1) {
            for (int i = 0; i < NUM_SCALES; i++) pf.scales[i] = 0.0f;
            for (int i = 0; i < 4; i++) {
                pf.kA[i].data_128 = {0};
                pf.kB[i].data_128 = {0};
            }
        } else {
            // Read the 4 NoPE scales only: the rope data follows them, and the RoPE scale
            // is loaded below.
            for (int i = 0; i < rope_fp8::kNoPeScales; i++) pf.scales[i] = scale_ptr[i];
            for (int i = 0; i < 4; i++) pf.kA[i].data_128 = *((__fp16x8_t*)(gK_base + col_idx * 16 + (4 + i) * 64));
            for (int i = 0; i < 4; i++) pf.kB[i].data_128 = *((__fp16x8_t*)(gK_base + col_idx * 16 + i * 64));
        }
        if constexpr (IS_ROPE_FP8) {
            // Lane's 16 rope dims: 16 B e4m3 at kRopeOff, times the one fp32 scale at
            // kRopeScaleOff (channel/block-wise, plain multiply).
            if (token_index == -1) {
                pf.rope0.data_128 = {0};
                pf.rope1.data_128 = {0};  // 新格式不使用 rope1，仍置零以保持寄存器确定
            } else {
                pf.rope0.data_128 = *((uint32x4_t*)(gK_base + col_idx * 16 + rope_fp8::kRopeOff));
                pf.scales[rope_fp8::kNoPeScales] = *((const float*)(gK_base + rope_fp8::kRopeScaleOff));
                pf.rope1.data_128 = {0};
            }
        } else {
            pf.rope0.data_128 = *((uint32x4_t*)(gK_base + col_idx * 16 * 2 + HEAD_DIM_NOPE + 16));
            pf.rope1.data_128 = *((uint32x4_t*)(gK_base + col_idx * 16 * 2 + 8 * 2 + HEAD_DIM_NOPE + 16));
        }
    } else if constexpr (IS_MODEL1) {
        // MODEL1: 448 fp8 (7 e8m0 scales) + 64 bf16 rope, scales at the block end.
        // The two quantized variants store rope as e4m3 and put its scale in slot 7.
        gK_base = k_ptr + offset_k + rel_idx_in_block * M1_DATA_STRIDE;
        uint8_t* scale_ptr = k_ptr + offset_k + page_block_size * M1_DATA_STRIDE + rel_idx_in_block * M1_SCALE_STRIDE;
        if (token_index == -1) {
            for (int i = 0; i < NUM_SCALES; i++) pf.scales[i] = 0.0f;
            for (int i = 0; i < 4; i++) {
                pf.kA[i].data_128 = {0};
                pf.kB[i].data_128 = {0};
            }
            pf.rope0.data_128 = {0};
            pf.rope1.data_128 = {0};
        } else {
            union Scale_e8m0 {
                __fp16x4_t tmp;
                __hip_fp8_storage_t fp8_e8m0[NUM_SCALES];
            };
            Scale_e8m0 scale_e8m0;
            scale_e8m0.tmp = *(__fp16x4_t*)(scale_ptr);
            union Fp32 {
                uint32_t as_bits;
                float as_value;
            };
            Fp32 fp32;
            for (int i = 0; i < NUM_SCALES - 1; i++) {
                fp32.as_bits = (scale_e8m0.fp8_e8m0[i] << 23);
                pf.scales[i] = fp32.as_value;
            }
            for (int i = 0; i < 3; i++) pf.kA[i].data_128 = *((__fp16x8_t*)(gK_base + col_idx * 16 + (4 + i) * 64));
            for (int i = 0; i < 4; i++) pf.kB[i].data_128 = *((__fp16x8_t*)(gK_base + col_idx * 16 + i * 64));
            if constexpr (IS_M1_ROPE_QUANT) {
                // Both quantized variants: lane's 16 rope dims at M1_ROPE_OFF + col_idx*16.
                pf.rope0.data_128 = *((uint32x4_t*)(gK_base + col_idx * 16 + M1_ROPE_OFF));
                pf.rope1.data_128 = {0};
                if constexpr (IS_M1_E8M0) {
                    // e8m0 variant: rope scale is the last e8m0 byte (same encoding as NoPE).
                    fp32.as_bits = (scale_e8m0.fp8_e8m0[ROPE_SCALE_SLOT_M1] << 23);
                    pf.scales[ROPE_SCALE_SLOT_M1] = fp32.as_value;
                } else {
                    // fp32 variant: rope scale is the fp32 at kRopeScaleOff (+8) in the scale row.
                    pf.scales[ROPE_SCALE_SLOT_M1] = *((const float*)(scale_ptr + model1_rope_fp8::kRopeScaleOff));
                }
            } else {
                pf.rope0.data_128 = *((uint32x4_t*)(gK_base + col_idx * 16 * 2 + HEAD_DIM_NOPE));
                pf.rope1.data_128 = *((uint32x4_t*)(gK_base + col_idx * 16 * 2 + 8 * 2 + HEAD_DIM_NOPE));
            }
        }
    }
    return pf;
}

template<ModelType MODEL_TYPE, int NUM_HEADS, bool HAVE_TOPK_LENGTH>
__device__ __forceinline__ void
KernelTemplate<MODEL_TYPE, NUM_HEADS, HAVE_TOPK_LENGTH>::lds_direct_copy_q(const Element* q_ptr, const SparseAttnDecodeParams& params, Element* s_q,
                                                                          int head_block_idx, int lane_idx, int warp_idx, int k_idx, int offset_k) {
    struct PtrWrapper {
        uint32_t former;
        uint32_t latter;
    };
    PtrWrapper glob_ptr;
    *(uint64_t*)&glob_ptr = reinterpret_cast<uint64_t>(q_ptr);
    uint32x4_t global_addr = {0};
    global_addr[0] = (glob_ptr.former);
    global_addr[1] = (glob_ptr.latter);
    global_addr[2] = 0x80000000;
    global_addr[3] = 0x00020000;
    constexpr int bytes_per_warp = 64 * 8 * 2;
    constexpr int bytes_per_block = bytes_per_warp * 4;
    const int row_idx = lane_idx % 16;
    const int col_idx = lane_idx / 16;
    const int row_offset = row_idx;
    if constexpr (IS_V32_LIKE) {
        int col_offset;
        if (k_idx == 2) {
            col_offset = k_idx * 256 + warp_idx * 8 + col_idx * 16;
        } else {
            col_offset = k_idx * 256 + warp_idx * 64 + col_idx * 16 + offset_k * 8;
        }
        int offset_v = (row_offset * params.stride_q_h_q + col_offset) * 2;
        if (head_block_idx * BLOCK_M + row_idx >= params.h_q) {
            offset_v = -1;
        }
        if (k_idx == 2 && warp_idx >= 2) {
            offset_v = -1;
        }
        __builtin_amdgcn_sched_barrier(0);
#if defined(__gfx928__)
        // gfx928 汇编器不接受 buffer_load...lds，改用寄存器中转。
        // 语义对齐原指令：全局源 = q_ptr + offset_v；LDS 目的 = M0 + lane_idx*16B（lane 连续）；
        // 越界 lane（offset_v<0）写 0。s_q 用元素索引访问，保留 __shared__ 地址空间。
        {
            int pos = (warp_idx * bytes_per_warp + k_idx * bytes_per_block
                       + offset_k * 3 * bytes_per_block) / (int)sizeof(Element) + lane_idx * 8;
            if (offset_v >= 0) {
                const Element* gs = reinterpret_cast<const Element*>(
                    reinterpret_cast<const uint8_t*>(q_ptr) + offset_v);
                for (int i = 0; i < 8; ++i) s_q[pos + i] = gs[i];
            } else {
                for (int i = 0; i < 8; ++i) s_q[pos + i] = (Element)0;
            }
        }
#else
        const int offset_s = 0;
        int ldsAddrPerWave = reinterpret_cast<size_t>(s_q) + warp_idx * bytes_per_warp + k_idx * bytes_per_block
            + offset_k * 3 * bytes_per_block;
        asm volatile(
            "s_mov_b32 m0, %1 \n\t"
            "s_nop 0 \n\t"
            "buffer_load_dwordx4 %0, %2, %3 ,offen  offset:0, lds \n" ::"v"(offset_v),
            "s"(ldsAddrPerWave), "s"(global_addr), "s"(offset_s)
        :);
#endif
        __builtin_amdgcn_sched_barrier(0);
    } else {
        const int col_offset = k_idx * 256 + warp_idx * 64 + col_idx * 16 + offset_k * 8;
        int offset_v = (row_offset * params.stride_q_h_q + col_offset) * 2;
        if (head_block_idx * BLOCK_M + row_idx >= params.h_q) {
            offset_v = -1;
        }
        __builtin_amdgcn_sched_barrier(0);
#if defined(__gfx928__)
        {
            int pos = (warp_idx * bytes_per_warp + k_idx * bytes_per_block
                       + offset_k * 2 * bytes_per_block) / (int)sizeof(Element) + lane_idx * 8;
            if (offset_v >= 0) {
                const Element* gs = reinterpret_cast<const Element*>(
                    reinterpret_cast<const uint8_t*>(q_ptr) + offset_v);
                for (int i = 0; i < 8; ++i) s_q[pos + i] = gs[i];
            } else {
                for (int i = 0; i < 8; ++i) s_q[pos + i] = (Element)0;
            }
        }
#else
        const int offset_s = 0;
        int ldsAddrPerWave = reinterpret_cast<size_t>(s_q) + warp_idx * bytes_per_warp + k_idx * bytes_per_block
            + offset_k * 2 * bytes_per_block;
        asm volatile(
            "s_mov_b32 m0, %1 \n\t"
            "s_nop 0 \n\t"
            "buffer_load_dwordx4 %0, %2, %3 ,offen  offset:0, lds \n" ::"v"(offset_v),
            "s"(ldsAddrPerWave), "s"(global_addr), "s"(offset_s)
        :);
#endif
        __builtin_amdgcn_sched_barrier(0);
    }
}

// 解析本次请求的调度信息（block 范围、是否 no-split、topk_length 等）
template<ModelType MODEL_TYPE, int NUM_HEADS, bool HAVE_TOPK_LENGTH>
__device__ __forceinline__ auto
KernelTemplate<MODEL_TYPE, NUM_HEADS, HAVE_TOPK_LENGTH>::get_cur_req_info(const SparseAttnDecodeParams& params, const DecodingSchedMeta& sched_meta, int batch_idx)
    -> MainloopArgs {
    MainloopArgs args;
    int total_topk_padded;
    if constexpr (HAVE_TOPK_LENGTH) {
        // 动态 topk_length 截断，V32 与 MODEL1 家族共用；<true> 实例保证 topk_length 非空
        int topk_length = __ldg(params.topk_length + batch_idx);
        total_topk_padded = max(ku::ceil(topk_length, (int)TOPK_BLOCK_SIZE), (int)TOPK_BLOCK_SIZE);
        args.topk_length = topk_length;
        args.num_orig_kv_blocks = total_topk_padded / TOPK_BLOCK_SIZE;
    } else {
        // 静态 topk：编译期不生成 topk_length 相关代码，与基线等价（V32 与 MODEL1 家族共用）
        total_topk_padded = params.topk;
        args.num_orig_kv_blocks = params.topk / TOPK_BLOCK_SIZE;
    }
    if constexpr (IS_MODEL1) {
        // extra_kv 仅 MODEL1 家族，与 topk_length 相互独立，静态/动态都需截断 extra_topk_length
        int extra_topk_length = params.extra_topk_length ? __ldg(params.extra_topk_length + batch_idx) : params.extra_topk;
        total_topk_padded += ku::ceil(extra_topk_length, (int)TOPK_BLOCK_SIZE);
        args.extra_topk_length = extra_topk_length;
    }

    args.start_block_idx = batch_idx == sched_meta.begin_req_idx ? sched_meta.begin_block_idx : 0;
    args.end_block_idx = batch_idx == sched_meta.end_req_idx ? sched_meta.end_block_idx : total_topk_padded / TOPK_BLOCK_SIZE;
    args.is_no_split = batch_idx == sched_meta.begin_req_idx ? !sched_meta.is_first_req_splitted : (batch_idx == sched_meta.end_req_idx ? !sched_meta.is_last_req_splitted : true);

    return args;
}

template<ModelType MODEL_TYPE, int NUM_HEADS, bool HAVE_TOPK_LENGTH>
__device__ __forceinline__ uint16_t
KernelTemplate<MODEL_TYPE, NUM_HEADS, HAVE_TOPK_LENGTH>::float2bf16(float s) {
    uint32_t x32 = reinterpret_cast<uint32_t const &>(s);
    #ifndef FLASH_MLA_BF16_TYPE
    #define FLASH_MLA_BF16_TYPE 0
    #endif
    #if FLASH_MLA_BF16_TYPE == 1
    x32 += 0x8000u;
    #endif
    return uint16_t(x32 >> 16);
}

template<ModelType MODEL_TYPE, int NUM_HEADS, bool HAVE_TOPK_LENGTH>
__device__ void KernelTemplate<MODEL_TYPE, NUM_HEADS, HAVE_TOPK_LENGTH>::compute_attn_1rowblock_splitkv_sparse_mla_fp8(const SparseAttnDecodeParams &params, const DecodingSchedMeta& sched_meta, int batch_idx) {
    using Element = hytlass::bfloat16_t;
    using index_t = int64_t;
    const int tidx = threadIdx.x;
    const int lane_idx = tidx % 64;
    const int warp_idx = __builtin_amdgcn_readfirstlane(tidx / 64);
    const int head_block_idx = NUM_M_BLOCKS == 1 ? 0 : blockIdx.x;
    const int s_q_idx = blockIdx.y;
    #if defined(__gfx938__) && FLASH_MLA_M1_BUFFER_LOAD
    constexpr bool model1_packed_output = MODEL_TYPE == ModelType::MODEL1 ||
        (MODEL_TYPE == ModelType::V32 && !HAVE_TOPK_LENGTH && (NUM_HEADS == 32 || NUM_HEADS == 64));
    #else
    constexpr bool model1_packed_output = false;
    #endif
    extern __shared__ char shared_memory[];
    SharedMemoryPlan &plan = *reinterpret_cast<SharedMemoryPlan*>(shared_memory);

    const index_t row_offset_q = (index_t)batch_idx * params.stride_q_b + (index_t)head_block_idx * BLOCK_M * params.stride_q_h_q + (index_t)s_q_idx * params.stride_q_s_q;
    Tensor gQ = make_tensor(make_gmem_ptr(reinterpret_cast<Element *>(params.q) + row_offset_q),
                            Shape<Int<BLOCK_M>, Int<HEAD_DIM_K>>{},
                            make_stride(params.stride_q_h_q, _1{}));
    TiledMMA tiled_mma = TiledMma{};
    auto thr_mma = tiled_mma.get_thread_slice(tidx);
    Tensor tSrQ = thr_mma.partition_fragment_A(gQ);
    MainloopArgs args = get_cur_req_info(params, sched_meta, batch_idx);

    // raw_token_of / token_of / consume_block_pf 依赖的上下文（indices）
    const index_t row_offset_topk =  (index_t)batch_idx * params.stride_indices_b + (index_t)s_q_idx * params.stride_indices_s_q;
    int* gIndices = reinterpret_cast<int *>(params.indices) + row_offset_topk;
    int* gExtraIndices = params.extra_indices + (index_t)batch_idx*params.stride_extra_indices_b + (index_t)s_q_idx*params.stride_extra_indices_s_q; // (extra_topk) : (1)

    // 取 block_idx 对应 lane 的 token：超出 topk_length 的位置按 -1 处理，使 K/V 加载为 0
    // （避免 0 x NaN 在 PV 中传播出 NaN），softmax 前的 mask 也只看这个 token。
    // 读 indices（raw_token_of）与 topk_length 判断（token_of）分开：判断不依赖读出的值。
    auto is_extra_of = [&](int block_idx) -> bool {
        return IS_MODEL1 && block_idx >= args.num_orig_kv_blocks;
    };
    auto raw_token_of = [&](int block_idx) -> int {
        const int off = (lane_idx % 16) + warp_idx * 16;
        int* indices_base = is_extra_of(block_idx)
            ? gExtraIndices + (block_idx - args.num_orig_kv_blocks) * TOPK_BLOCK_SIZE
            : gIndices + block_idx * TOPK_BLOCK_SIZE;
        return indices_base[off];
    };
    auto token_of = [&](int block_idx, int raw_token) -> int {
        const bool is_extra = is_extra_of(block_idx);
        const int off = (lane_idx % 16) + warp_idx * 16;
        [[maybe_unused]] int rel_block_idx = is_extra ? (block_idx - args.num_orig_kv_blocks) : block_idx;
        [[maybe_unused]] int topk_length = is_extra ? args.extra_topk_length : args.topk_length;
        if (is_extra || HAVE_TOPK_LENGTH) {
            if (rel_block_idx * TOPK_BLOCK_SIZE + off >= topk_length) return -1;
        }
        return raw_token;
    };
    // Index prefetch: the first block's index is loaded before Q staging and each block's KV loads
    // are followed by the next block's index load, so no tile waits on a dependent index load.
    // Only the raw index is prefetched; token_of applies topk_length / extra_topk_length where the
    // token is used. Selecting right after the load would make the compiler wait for it there, and
    // vmcnt retires in order, so that wait would also cover the Q staging (prologue) or the
    // current block's KV loads (loop).
    // An empty partition (fixed split > 1) reads no index.
    int next_raw_token = args.start_block_idx < args.end_block_idx ? raw_token_of(args.start_block_idx) : -1;

    // 需要的最大空间为 16 * 576 * 2
    Element* s_q = reinterpret_cast<Element *>(shared_memory);

    if constexpr (IS_V32_LIKE) {
        const auto q_ptr = gQ.data().get();
        lds_direct_copy_q(q_ptr, params, s_q, head_block_idx, lane_idx, warp_idx, 0, 0);
        lds_direct_copy_q(q_ptr, params, s_q, head_block_idx, lane_idx, warp_idx, 1, 0);
        lds_direct_copy_q(q_ptr, params, s_q, head_block_idx, lane_idx, warp_idx, 0, 1);
        lds_direct_copy_q(q_ptr, params, s_q, head_block_idx, lane_idx, warp_idx, 1, 1);
        lds_direct_copy_q(q_ptr, params, s_q, head_block_idx, lane_idx, warp_idx, 2, 0);
        Element* s_q_read_ptr = s_q + lane_idx * 8;
        __builtin_amdgcn_sched_barrier(0);
        FLASH_MLA_Q_SYNC(4);
        __builtin_amdgcn_sched_barrier(0);
        for (int k = 0; k < 4; k++) {
            for (int i = 0; i < 8; i++) {
                tSrQ(i, 0, k) = s_q_read_ptr[i];
            }
            s_q_read_ptr += 16 * 32;
        }
        __builtin_amdgcn_sched_barrier(0);
        FLASH_MLA_Q_SYNC(3);
        __builtin_amdgcn_sched_barrier(0);
        for (int k = 4; k < 8; k++) {
            for (int i = 0; i < 8; i++) {
                tSrQ(i, 0, k) = s_q_read_ptr[i];
            }
            s_q_read_ptr += 16 * 32;
        }
        __builtin_amdgcn_sched_barrier(0);
        FLASH_MLA_Q_SYNC(2);
        __builtin_amdgcn_sched_barrier(0);
        s_q_read_ptr = s_q + lane_idx * 8 + 3 * 4 * 16 * 4 * 8;
        for (int k = 0; k < 4; k++) {
            for (int i = 8; i < 16; i++) {
                tSrQ(i, 0, k) = s_q_read_ptr[i - 8];
            }
            s_q_read_ptr += 16 * 32;
        }
        __builtin_amdgcn_sched_barrier(0);
        FLASH_MLA_Q_SYNC(1);
        __builtin_amdgcn_sched_barrier(0);
        for (int k = 4; k < 8; k++) {
            for (int i = 8; i < 16; i++) {
                tSrQ(i, 0, k) = s_q_read_ptr[i - 8];
            }
            s_q_read_ptr += 16 * 32;
        }
        __builtin_amdgcn_sched_barrier(0);
        FLASH_MLA_Q_SYNC(0);
        __builtin_amdgcn_sched_barrier(0);
        s_q_read_ptr = s_q + lane_idx * 8 + 2 * 4 * 16 * 4 * 8;
        for (int k = 8; k < 9; k++) {
            for (int i = 0; i < 8; i++) {
                tSrQ(i, 0, k) = s_q_read_ptr[i];
            }
            s_q_read_ptr += 16 * 32;
        }
        for (int k = 8; k < 9; k++) {
            for (int i = 8; i < 16; i++) {
                tSrQ(i, 0, k) = s_q_read_ptr[i-8];
            }
            s_q_read_ptr += 16 * 32;
        }
        __builtin_amdgcn_sched_barrier(0);
        asm volatile("s_waitcnt lgkmcnt(0) \n s_barrier"); 
        __builtin_amdgcn_sched_barrier(0);

    } else {
        const auto q_ptr = gQ.data().get();
        lds_direct_copy_q(q_ptr, params, s_q, head_block_idx, lane_idx, warp_idx, 0, 0);
        lds_direct_copy_q(q_ptr, params, s_q, head_block_idx, lane_idx, warp_idx, 1, 0);
        lds_direct_copy_q(q_ptr, params, s_q, head_block_idx, lane_idx, warp_idx, 0, 1);
        lds_direct_copy_q(q_ptr, params, s_q, head_block_idx, lane_idx, warp_idx, 1, 1);

        Element* s_q_read_ptr = s_q + lane_idx * 8;
        __builtin_amdgcn_sched_barrier(0);
        FLASH_MLA_Q_SYNC(3);
        __builtin_amdgcn_sched_barrier(0);
        for (int k = 0; k < 4; k++) {
            for (int i = 0; i < 8; i++) {
                tSrQ(i, 0, k) = s_q_read_ptr[i];
            }
            s_q_read_ptr += 16 * 32;
        }
        __builtin_amdgcn_sched_barrier(0);
        FLASH_MLA_Q_SYNC(2);
        __builtin_amdgcn_sched_barrier(0);
        for (int k = 4; k < 8; k++) {
            for (int i = 0; i < 8; i++) {
                tSrQ(i, 0, k) = s_q_read_ptr[i];
            }
            s_q_read_ptr += 16 * 32;
        }
        __builtin_amdgcn_sched_barrier(0);
        FLASH_MLA_Q_SYNC(1);
        __builtin_amdgcn_sched_barrier(0);
        for (int k = 0; k < 4; k++) {
            for (int i = 8; i < 16; i++) {
                tSrQ(i, 0, k) = s_q_read_ptr[i - 8];
            }
            s_q_read_ptr += 16 * 32;
        }
        __builtin_amdgcn_sched_barrier(0);
        FLASH_MLA_Q_SYNC(0);
        __builtin_amdgcn_sched_barrier(0);
        for (int k = 4; k < 8; k++) {
            for (int i = 8; i < 16; i++) {
                tSrQ(i, 0, k) = s_q_read_ptr[i - 8];
            }
            s_q_read_ptr += 16 * 32;
        }
        __builtin_amdgcn_sched_barrier(0);
        asm volatile("s_waitcnt lgkmcnt(0) \n s_barrier"); 
        __builtin_amdgcn_sched_barrier(0);
    }
   
    Tensor gK = make_tensor(make_gmem_ptr(reinterpret_cast<uint8_t *>(params.kv)),
                            Shape<Int<TOPK_BLOCK_SIZE>, Int<HEAD_DIM_K>>{},
                            make_stride(params.stride_kv_row, _1{}));
    Tensor tSrK  = thr_mma.partition_fragment_B(gK); 
    TiledMMA tiled_mma_16x16x32 = TiledMma_16_16_32{};
    auto smem_tiled_copy_K = make_tiled_copy_B(Copy_Atom<DefaultCopy, Element>{}, tiled_mma_16x16x32);
    auto smem_thr_copy_K = smem_tiled_copy_K.get_thread_slice(tidx);
    Tensor sK = make_tensor(make_smem_ptr(plan.smem_v.data()), SmemLayoutK{});
    Tensor tOsV = smem_thr_copy_K.partition_S(sK);

    TiledMMA tiled_mma_o = TiledMma_O{};
    auto thr_mma_o = tiled_mma_o.get_thread_slice(tidx);
    auto smem_tiled_copy_V = make_tiled_copy_B(Copy_Atom<flash_mla::hytlass_ext::GFX928_DS_READ_DS_M32x16_B16, Element>{}, tiled_mma_o);
    auto smem_thr_copy_V = smem_tiled_copy_V.get_thread_slice(tidx);
    Tensor sV = make_tensor(make_smem_ptr(plan.smem_v.data()), SmemLayoutV{});
    Tensor sVt = make_tensor(sV.data(), SmemLayoutVtransposed{});
    Tensor tOsVt = smem_thr_copy_V.partition_S(sVt);
    Tensor tOrVt  = thr_mma_o.partition_fragment_B(sVt);
    Tensor tOrVt_copy_view = smem_thr_copy_V.retile_D(tOrVt);

    Tensor acc_o = partition_fragment_C(tiled_mma_o, Shape<Int<BLOCK_M>, Int<HEAD_DIM_V>>{});
    clear(acc_o);
    flash::Softmax<size<1>(acc_o)> softmax;
    // softmax 状态显式置 0。非空分区的首个 block 以 Is_first（zero_init 归约）覆盖 row_max/row_sum；
    // 空分区（fixed_num_splits > 1 时可能出现）不进入主循环，normalize_softmax_lse<Split=true> 对 sum==0
    // 给出 lse=-inf、缩放 1（此分支不取 row_max），acc_o 已清零，写回的即是 combine 的单位元，不读未初始化寄存器。
    // row_max 取 0 而非 -inf：结果相同，且不额外生成常量。
    #pragma unroll
    for (int mi = 0; mi < size(softmax.row_max); ++mi) {
        softmax.row_max(mi) = 0.f;
        softmax.row_sum(mi) = 0.f;
    }
    Tensor sP = make_tensor(make_smem_ptr(plan.smem_p.data()), SmemLayoutP{});
    Tensor sRow_max_reduce_buffer = make_tensor(make_smem_ptr(plan.smem_row_max.data()), SmemLayoutRow{});
    Tensor sRow_sum_reduce_buffer = make_tensor(make_smem_ptr(plan.smem_row_sum.data()), SmemLayoutRow{});

    struct IsOrigBlock {};
    struct IsExtraBlock {};

    // 消费一个已预取到寄存器的 block：QK -> mask -> softmax -> PV
    auto consume_block_pf = [&](int block_idx, const PfKV& pf, int token, auto is_extra_block_t) {
        // Permit independent LDS reads to overlap on gfx938. Keep all wave
        // waits and workgroup barriers; only compiler scheduling changes.
        #if defined(__gfx938__)
        constexpr bool relax_v32_reads = MODEL_TYPE == ModelType::V32 && !HAVE_TOPK_LENGTH;
        constexpr bool relax_local_schedule = IS_V32_LIKE && NUM_HEADS == 64 && !HAVE_TOPK_LENGTH;
        #else
        constexpr bool relax_v32_reads = false;
        constexpr bool relax_local_schedule = false;
        #endif
        [[maybe_unused]] static constexpr bool IS_EXTRA_BLOCK = std::is_same_v<decltype(is_extra_block_t), IsExtraBlock>;

        // After the PV read at the end of the previous block, there is no barrier; before overwriting the LDS, we must wait for all waves to finish reading.
        __builtin_amdgcn_sched_barrier(0);
        asm volatile("s_waitcnt lgkmcnt(0) \n\t s_barrier" ::: "memory");
        __builtin_amdgcn_sched_barrier(0);

        Tensor acc_s = partition_fragment_C(tiled_mma, Shape<Int<BLOCK_M>, Int<TOPK_BLOCK_SIZE>>{});
        clear(acc_s);

        constexpr bool early_mask = relax_v32_reads && (NUM_HEADS == 32 || NUM_HEADS == 64);
        const uint64_t prefetched_mask = early_mask ? __ballot(token == -1) : 0;
        // QK A: V32/V32_ROPE_FP8 -> k_idx 4..7 (dims 256..511)；MODEL1 家族 -> k_idx 4..6 (dims 256..447)
        constexpr int k_idx_a_end = IS_V32_LIKE ? 8 : 7;
        for (int k_idx = 4; k_idx < k_idx_a_end; k_idx++) {
            for (int j = 0; j < 16; j += 4) {
                auto [rst0, rst1, rst2, rst3] = dequant_fp8_to_bf16(pf.kA[k_idx - 4], pf.scales[IS_V32_LIKE ? k_idx / 2 : k_idx], j);
                tSrK(j, 0, k_idx) = rst0;
                tSrK(j + 1, 0, k_idx) = rst1;
                tSrK(j + 2, 0, k_idx) = rst2;
                tSrK(j + 3, 0, k_idx) = rst3;
            }
            #pragma unroll
            for (int j = 0; j < 8; j++) {
                tOsV(j, 0, (k_idx - 4) * 2) = tSrK(j, 0, k_idx);
            }
            #pragma unroll
            for (int j = 8; j < 16; j++) {
                tOsV(j - 8, 0, (k_idx - 4) * 2 + 1) = tSrK(j, 0, k_idx);
            }
            hute::gemm(tiled_mma, tSrQ(_, _, k_idx), tSrK(_, _, k_idx), acc_s);
        }
        if constexpr (IS_MODEL1) {
            // MODEL1 family: k_idx 7 = rope (dims 448..511), which also belongs to V.
            if constexpr (IS_M1_ROPE_QUANT) {
                // Quantized variants: dequantize with the single rope scale.
                Fp8_storage rs;
                rs.data_128_raw = pf.rope0.data_128;
                const float rope_scale = pf.scales[ROPE_SCALE_SLOT_M1];
                #pragma unroll
                for (int j = 0; j < 16; j += 4) {
                    auto [rst0, rst1, rst2, rst3] = dequant_fp8_to_bf16(rs, rope_scale, j);
                    tSrK(j, 0, 7) = rst0;
                    tSrK(j + 1, 0, 7) = rst1;
                    tSrK(j + 2, 0, 7) = rst2;
                    tSrK(j + 3, 0, 7) = rst3;
                }
            } else {
                for (int j = 0; j < 8; j++) {
                    tSrK(j, 0, 7) = hytlass::bfloat16_t::bitcast(pf.rope0.data_array[j]);
                }
                for (int j = 8; j < 16; j++) {
                    tSrK(j, 0, 7) = hytlass::bfloat16_t::bitcast(pf.rope1.data_array[j - 8]);
                }
            }
            hute::gemm(tiled_mma, tSrQ(_, _, 7), tSrK(_, _, 7), acc_s);
            #pragma unroll
            for (int j = 0; j < 8; j++) {
                tOsV(j, 0, 6) = tSrK(j, 0, 7);
            }
            #pragma unroll
            for (int j = 8; j < 16; j++) {
                tOsV(j - 8, 0, 7) = tSrK(j, 0, 7);
            }
        }
        __syncthreads();
        if constexpr (!(relax_v32_reads && (NUM_HEADS == 32))) __builtin_amdgcn_sched_barrier(0);
        flash::__ds_read_m32x16_row_col_rrow_alt<0, 0, 2>(tOsVt, tOrVt_copy_view);
        flash::__ds_read_m32x16_row_col_rrow_alt<0, 1, 2>(tOsVt, tOrVt_copy_view);
        flash::__ds_read_m32x16_row_col_rrow_alt<0, 2, 2>(tOsVt, tOrVt_copy_view);
        flash::__ds_read_m32x16_row_col_rrow_alt<0, 3, 2>(tOsVt, tOrVt_copy_view);
        flash::__ds_read_m32x16_row_col_rrow_alt<1, 0, 3>(tOsVt, tOrVt_copy_view);
        flash::__ds_read_m32x16_row_col_rrow_alt<1, 1, 3>(tOsVt, tOrVt_copy_view);
        flash::__ds_read_m32x16_row_col_rrow_alt<1, 2, 3>(tOsVt, tOrVt_copy_view);
        flash::__ds_read_m32x16_row_col_rrow_alt<1, 3, 3>(tOsVt, tOrVt_copy_view);
        __builtin_amdgcn_sched_barrier(0);
        __syncthreads();
        if constexpr (!(relax_v32_reads && (NUM_HEADS == 32 || NUM_HEADS == 64))) __builtin_amdgcn_sched_barrier(0);

        // QK B: k_idx 0..3 (dims 0..255)
        for (int k_idx = 0; k_idx < 4; k_idx++) {
            for (int j = 0; j < 16; j += 4) {
                auto [rst0, rst1, rst2, rst3] = dequant_fp8_to_bf16(pf.kB[k_idx], pf.scales[IS_V32_LIKE ? k_idx / 2 : k_idx], j);
                tSrK(j, 0, k_idx) = rst0;
                tSrK(j + 1, 0, k_idx) = rst1;
                tSrK(j + 2, 0, k_idx) = rst2;
                tSrK(j + 3, 0, k_idx) = rst3;
            }
            #pragma unroll
            for (int j = 0; j < 8; j++) {
                tOsV(j, 0, k_idx * 2) = tSrK(j, 0, k_idx);
            }
            #pragma unroll
            for (int j = 8; j < 16; j++) {
                tOsV(j - 8, 0, k_idx * 2 + 1) = tSrK(j, 0, k_idx);
            }
            hute::gemm(tiled_mma, tSrQ(_, _, k_idx), tSrK(_, _, k_idx), acc_s);
        }
        __syncthreads();
        if constexpr (!(relax_v32_reads && (NUM_HEADS == 32 || NUM_HEADS == 64))) __builtin_amdgcn_sched_barrier(0);
        flash::__ds_read_m32x16_row_col_rrow_alt<0, 0, 0>(tOsVt, tOrVt_copy_view);
        flash::__ds_read_m32x16_row_col_rrow_alt<0, 1, 0>(tOsVt, tOrVt_copy_view);
        flash::__ds_read_m32x16_row_col_rrow_alt<0, 2, 0>(tOsVt, tOrVt_copy_view);
        flash::__ds_read_m32x16_row_col_rrow_alt<0, 3, 0>(tOsVt, tOrVt_copy_view);
        if constexpr (!relax_local_schedule && !(relax_v32_reads && NUM_HEADS == 32)) __builtin_amdgcn_sched_barrier(0);
        if constexpr (IS_ROPE_FP8) {
            // V32_ROPE_FP8: k_idx 8 = rope; not part of V, so no tOsV write.
            Fp8_storage rs;
            rs.data_128_raw = pf.rope0.data_128;
            const float rope_scale = pf.scales[rope_fp8::kNoPeScales];
            #pragma unroll
            for (int j = 0; j < 16; j += 4) {
                auto [rst0, rst1, rst2, rst3] = dequant_fp8_to_bf16(rs, rope_scale, j);
                tSrK(j, 0, 8) = rst0;
                tSrK(j + 1, 0, 8) = rst1;
                tSrK(j + 2, 0, 8) = rst2;
                tSrK(j + 3, 0, 8) = rst3;
            }
            hute::gemm(tiled_mma, tSrQ(_, _, 8), tSrK(_, _, 8), acc_s);
        } else if constexpr (IS_V32_LIKE) {
            // V32: k_idx 8 = rope (dims 512..575)，不属于 V
            for (int j = 0; j < 8; j++) {
                tSrK(j, 0, 8) = hytlass::bfloat16_t::bitcast(pf.rope0.data_array[j]);
            }
            for (int j = 8; j < 16; j++) {
                tSrK(j, 0, 8) = hytlass::bfloat16_t::bitcast(pf.rope1.data_array[j - 8]);
            }
            hute::gemm(tiled_mma, tSrQ(_, _, 8), tSrK(_, _, 8), acc_s);
        }
        __builtin_amdgcn_sched_barrier(0);
        asm volatile("s_waitcnt lgkmcnt(0) \n\t s_barrier\n\t");
        __builtin_amdgcn_sched_barrier(0);

        // mask + softmax. Column col of this wave's 16 columns belongs to the token held by lanes
        // with lane % 16 == col % 16 (token_of), which is already -1 past topk_length / extra_topk_length.
        const uint64_t masked = early_mask ? prefetched_mask : __ballot(token == -1);
        if (!(relax_v32_reads && (NUM_HEADS == 32 || NUM_HEADS == 64)) || masked != 0) {
            Tensor cS = make_identity_tensor(Shape<Int<BLOCK_M>, Int<TOPK_BLOCK_SIZE>>{});
            Tensor tScS = thr_mma.partition_C(cS);
            for (int i = 0; i < size(acc_s); ++i) {
                const int col = int(get<1>(tScS(i)));
                if ((masked >> (col % 16)) & 1) acc_s(i) = -INFINITY;
            }
        }
        block_idx == args.start_block_idx
        ? softmax.template softmax_rescale_o_prefill<true, Is_causal, model1_packed_output>(acc_s, acc_o, sRow_max_reduce_buffer, params.sm_scale_div_log2)
        : softmax.template softmax_rescale_o_prefill<false, Is_causal, model1_packed_output>(acc_s, acc_o, sRow_max_reduce_buffer, params.sm_scale_div_log2);
        Tensor rP = flash::convert_type<Element>(acc_s);
        Tensor tOrP = flash::convert_layout_acc_Aregs(tiled_mma, tiled_mma_o, rP, sP);

        // PV
        {
            flash::__ds_read_m32x16_row_col_alt<1, 0>(tOsVt, tOrVt_copy_view);
            flash::__ds_read_m32x16_row_col_alt<1, 1>(tOsVt, tOrVt_copy_view);
            auto read_tail = [&]() {
                flash::__ds_read_m32x16_row_col_alt<1, 2>(tOsVt, tOrVt_copy_view);
                flash::__ds_read_m32x16_row_col_alt<1, 3>(tOsVt, tOrVt_copy_view);
            };
            #if defined(__gfx938__)
            constexpr bool early_v = MODEL_TYPE == ModelType::V32 && !HAVE_TOPK_LENGTH && (NUM_HEADS == 64);
            #else
            constexpr bool early_v = false;
            #endif
            if constexpr (early_v) read_tail();
            hute::gemm(tiled_mma_o, tOrP(_, _, 0), tOrVt(_, _, 0), acc_o);
            hute::gemm(tiled_mma_o, tOrP(_, _, 1), tOrVt(_, _, 1), acc_o);
            if constexpr (!early_v) read_tail();
            hute::gemm(tiled_mma_o, tOrP(_, _, 2), tOrVt(_, _, 2), acc_o);
            hute::gemm(tiled_mma_o, tOrP(_, _, 3), tOrVt(_, _, 3), acc_o);
        }
    };

    const int col_idx_pf = lane_idx / 16;
    #if defined(__gfx938__)
    constexpr bool early_index = MODEL_TYPE == ModelType::V32 && !HAVE_TOPK_LENGTH && (NUM_HEADS == 32 || NUM_HEADS == 64);
    #else
    constexpr bool early_index = false;
    #endif
    constexpr bool lookahead = early_index && (NUM_HEADS == 32 || NUM_HEADS == 64);
    int following_token = -1;
    if constexpr (lookahead) {
        if (args.start_block_idx + 1 < args.end_block_idx)
            following_token = raw_token_of(args.start_block_idx + 1);
    }
    if constexpr (IS_V32_LIKE) {
        for (int block_idx = args.start_block_idx; block_idx < args.end_block_idx; ++block_idx) {
            const int token = token_of(block_idx, next_raw_token);
            if constexpr (lookahead) {
                next_raw_token = following_token;
                if (block_idx + 2 < args.end_block_idx)
                    following_token = raw_token_of(block_idx + 2);
            } else if constexpr (early_index) {
                if (block_idx + 1 < args.end_block_idx) next_raw_token = raw_token_of(block_idx + 1);
            }
            PfKV pf = issue_kv_loads(params, token, col_idx_pf, false);
            if constexpr (!early_index) { if (block_idx + 1 < args.end_block_idx) next_raw_token = raw_token_of(block_idx + 1); }
            consume_block_pf(block_idx, pf, token, IsOrigBlock{});
        }
    } else {
        for (int block_idx = args.start_block_idx; block_idx < min(args.num_orig_kv_blocks, args.end_block_idx); ++block_idx) {
            const int token = token_of(block_idx, next_raw_token);
            PfKV pf = issue_kv_loads(params, token, col_idx_pf, false);
            if (block_idx + 1 < args.end_block_idx) next_raw_token = raw_token_of(block_idx + 1);
            consume_block_pf(block_idx, pf, token, IsOrigBlock{});
        }
        for (int block_idx = max(args.start_block_idx, args.num_orig_kv_blocks); block_idx < args.end_block_idx; ++block_idx) {
            const int token = token_of(block_idx, next_raw_token);
            PfKV pf = issue_kv_loads(params, token, col_idx_pf, true);
            if (block_idx + 1 < args.end_block_idx) next_raw_token = raw_token_of(block_idx + 1);
            consume_block_pf(block_idx, pf, token, IsExtraBlock{});
        }
    }
    
    if (args.is_no_split) {
        int start_head_idx = head_block_idx*BLOCK_M;
        Tensor lse = softmax.template normalize_softmax_lse<false, false, false, model1_packed_output>(acc_o, sRow_sum_reduce_buffer, params.sm_scale);
        const index_t row_offset_o = (index_t)batch_idx * params.stride_o_b + (index_t)start_head_idx * params.stride_o_h_q + (index_t)s_q_idx * params.stride_o_s_q ;
        Tensor gO = make_tensor(make_gmem_ptr(reinterpret_cast<Element *>(params.out) + row_offset_o),
                                        Shape<Int<BLOCK_M>, Int<HEAD_DIM_V>>{},
                                        make_stride(params.stride_o_h_q, _1{}));
        if (params.attn_sink != nullptr) {
            float rAttn_sink = __ldg((float*)params.attn_sink + start_head_idx + lane_idx % 16); 
            if (flash::is_positive_infinity(rAttn_sink)) {
                for (int i = 0; i < size(acc_o); i++) {
                    acc_o(i) = 0.0f;
                } 
            }
            else
            {
                if (!flash::is_positive_infinity(lse(0)))
                {
                    // Stable sigmoid(LSE - sink): never exponentiate a positive value.
                    float sink_delta = (lse[0] - rAttn_sink) * CUDART_L2E_F;
                    float sink_exp_neg_abs = __builtin_amdgcn_exp2f(-fabsf(sink_delta));
                    float o_scale = (sink_delta >= 0.0f ? 1.0f : sink_exp_neg_abs)
                        / (1.0f + sink_exp_neg_abs);
                    for (int i = 0; i < size(acc_o); i++)
                    {
                        acc_o(i) *= o_scale;
                    }
                }
            }

        }
        float* gSoftmaxLse = (float*)params.lse + (index_t)batch_idx * params.stride_lse_b + start_head_idx + (index_t)s_q_idx * params.stride_lse_s_q;	// (BLOCK_M) : (1)
        {
            using result_type = hytlass::Array<Element, 2>;
            int row, col;
            const int warpId = tidx / 64;
            const int laneId = tidx % 64;
            for (int mi = 0; mi < size<1>(acc_o); ++mi) {
                row = mi * BLOCK_M + laneId % 16;
                if (row < params.h_q) {
                    for (int ni = 0; ni < size<2>(acc_o); ++ni) {
                        // 为了使用global_loadx4指令, V矩阵吸入lds的时候 N方向发生了了交换
                        /*
                        ------------------- N 方向----------------------
                        |0 1 ... 7 16 ... 31 40 ... 47 56... 64 8 .. 15 32 ... 39
                        |
                        |
                        k
                        方向
                        |
                        |
                        |
                        */
                        col = (laneId / 16) * 2 + ni * 128 + (warpId % 2) * 8 + (warpId / 2) * 64;
                        for (int i = 0; i < 4; i ++) {

                            #if defined(__gfx938__)
                            auto d =  __builtin_hcu_cvt_pk_bf16_f32(0, acc_o(i, mi, ni), 0, acc_o(i + 4, mi, ni), 0);
                            auto res = reinterpret_cast<result_type const &>(d);
                            #else
                            result_type res;
                            Element e0, e1;
                            e0.storage = float2bf16(acc_o(i, mi, ni));
                            e1.storage = float2bf16(acc_o(i + 4, mi, ni));
                            res[0] = e0;
                            res[1] = e1;
                            #endif
                            *(result_type*)(&gO(row, col)) = res;
                            col += 16;    
                        }
                    }
                    if (tidx / 16 == 0)
                        gSoftmaxLse[row] = lse(mi);
                }
            }
        }
    } else {
        int start_head_idx = head_block_idx*BLOCK_M;
        Tensor lse = softmax.template normalize_softmax_lse<false, true, false, model1_packed_output>(acc_o, sRow_sum_reduce_buffer, params.sm_scale);
        int n_split_idx = batch_idx == sched_meta.begin_req_idx ? sched_meta.begin_split_idx : 0;
        int split_idx = params.use_fixed_split
            ? batch_idx * params.fixed_num_splits + n_split_idx
            : __ldg(params.num_splits_ptr + batch_idx) + n_split_idx;
        float* oaccum_ptr = (float*)params.o_accum + (index_t)split_idx*params.stride_o_accum_split + (index_t)s_q_idx*params.stride_o_accum_s_q + (index_t)start_head_idx*params.stride_o_accum_h_q;	// (BLOCK_M, HEAD_DIM_V) : (params.stride_o_accum_h_q, 1)
        Tensor gOaccum = make_tensor(make_gmem_ptr(oaccum_ptr), make_layout(
            Shape<Int<BLOCK_M>, Int<HEAD_DIM_V>>{},
            make_stride(params.stride_o_accum_h_q, _1{})
        ));
        float* gSoftmaxLseAccum = (float*)params.lse_accum + (index_t)split_idx*params.stride_lse_accum_split + (index_t)s_q_idx*params.stride_lse_accum_s_q + start_head_idx;	// (BLOCK_M) : (1)
        {
            int row, col;
            const int warpId = tidx / 64;
            const int laneId = tidx % 64;
            for (int mi = 0; mi < size<1>(acc_o); ++mi) {
                row = mi * BLOCK_M + laneId % 16;
                if (row < params.h_q) {
                    for (int ni = 0; ni < size<2>(acc_o); ++ni) {
                        col = (laneId / 16) * 2 + ni * 128 + (warpId % 2) * 8 + (warpId / 2) * 64;
                        for (int i = 0; i < 4; i ++) {
#if defined(__gfx938__)
                            if constexpr (MODEL_TYPE == ModelType::MODEL1) {
                                using FloatPair = float __attribute__((ext_vector_type(2)));
                                *reinterpret_cast<FloatPair*>(&gOaccum(row, col)) =
                                    FloatPair{acc_o(i, mi, ni), acc_o(i + 4, mi, ni)};
                            } else
#endif
                            {
                                gOaccum(row, col) = acc_o(i, mi, ni);
                                gOaccum(row, col + 1) = acc_o(i + 4, mi, ni);
                            }
                            col += 16;
                        }
                    }
                    if (tidx / 16 == 0)
                        gSoftmaxLseAccum[row] = lse(mi);
                }
            }
        }
    }

}


template<ModelType MODEL_TYPE, int NUM_HEADS, bool HAVE_TOPK_LENGTH>
__device__ void KernelTemplate<MODEL_TYPE, NUM_HEADS, HAVE_TOPK_LENGTH>::devfunc(const SparseAttnDecodeParams &params) {
    const int partition_idx = blockIdx.z;
    DecodingSchedMeta sched_meta = params.tile_scheduler_metadata_ptr[partition_idx];

    if (sched_meta.begin_req_idx >= params.b) return;
    for (int batch_idx = sched_meta.begin_req_idx; batch_idx <= sched_meta.end_req_idx; ++batch_idx) {
        if (batch_idx > sched_meta.begin_req_idx) {
            __syncthreads();  
        }
        compute_attn_1rowblock_splitkv_sparse_mla_fp8(params, sched_meta, batch_idx);
    }
}

template<ModelType MODEL_TYPE, int NUM_HEADS, bool HAVE_TOPK_LENGTH>
__device__ void KernelTemplate<MODEL_TYPE, NUM_HEADS, HAVE_TOPK_LENGTH>::devfunc_fixed_split(
    const SparseAttnDecodeParams &params) {
    const int split_linear_idx = blockIdx.z;
    const int split_idx = split_linear_idx % params.fixed_num_splits;
    const int batch_idx = split_linear_idx / params.fixed_num_splits;
    if (batch_idx >= params.b) return;

    // 逐请求有效 token 数：动态 topk 时按 topk_length 截断，否则回到全量 topk。
    // max(...,1) 保证零有效 token 也至少调度 1 个 block，由 lane 掩码产出 lse=+inf。
    int total_blocks;
    if constexpr (HAVE_TOPK_LENGTH) {
        const int req_topk = std::min((int)params.topk_length[batch_idx], params.topk);
        total_blocks = std::max(hute::ceil_div(req_topk, TOPK_BLOCK_SIZE), 1);
    } else {
        total_blocks = params.topk / TOPK_BLOCK_SIZE;
    }
    if constexpr (IS_MODEL1) {
        // Original and extra caches occupy consecutive ranges in the same loop.
        const int extra_length = params.extra_topk_length
            ? params.extra_topk_length[batch_idx] : params.extra_topk;
        total_blocks += hute::ceil_div(extra_length, TOPK_BLOCK_SIZE);
    }
    const int blocks_per_split = hute::ceil_div(total_blocks, params.fixed_num_splits);

    DecodingSchedMeta fixed_meta{};
    fixed_meta.begin_req_idx = batch_idx;
    fixed_meta.end_req_idx = batch_idx;
    fixed_meta.begin_block_idx = split_idx * blocks_per_split;
    fixed_meta.end_block_idx = min(total_blocks, fixed_meta.begin_block_idx + blocks_per_split);
    fixed_meta.begin_split_idx = split_idx;
    fixed_meta.is_first_req_splitted = params.fixed_num_splits > 1;
    fixed_meta.is_last_req_splitted = params.fixed_num_splits > 1;

    compute_attn_1rowblock_splitkv_sparse_mla_fp8(params, fixed_meta, batch_idx);
}

template<typename Kernel>
__global__ void __launch_bounds__(Kernel::NUM_THREADS, 1)
flash_fwd_splitkv_mla_fp8_sparse_kernel(const SparseAttnDecodeParams params) {
#if defined(__gfx936__) || defined(__gfx938__) || defined(__gfx928__) || defined(__gfx92a__)
    Kernel::devfunc(params);
#endif
}

template<typename Kernel>
__global__ void __launch_bounds__(Kernel::NUM_THREADS, 1)
flash_fwd_fixed_splitkv_mla_fp8_sparse_kernel(const SparseAttnDecodeParams params) {
#if defined(__gfx936__) || defined(__gfx938__)
    Kernel::devfunc_fixed_split(params);
#endif
}

template<ModelType MODEL_TYPE, int NUM_HEADS, bool HAVE_TOPK_LENGTH>
void KernelTemplate<MODEL_TYPE, NUM_HEADS, HAVE_TOPK_LENGTH>::run(const SparseAttnDecodeParams &params) {
    KU_ASSERT(params.h_kv == 1);
    KU_ASSERT(params.topk % TOPK_BLOCK_SIZE == 0);
    KU_ASSERT(params.d_qk == HEAD_DIM_K);
    KU_ASSERT(params.d_v == HEAD_DIM_V);
    if constexpr (IS_MODEL1) {
        if constexpr (IS_M1_ROPE_QUANT) {
            // 两个 512 维量化变体：528 = MODEL1_ROPE_FP8（fp32 RoPE scale），
            // 520 = MODEL1_ROPE_E8M0（e8m0 RoPE scale，scale 行 8 B）。
            constexpr int BYTES_PER_TOKEN = IS_M1_E8M0
                ? model1_rope_e8m0::kBytesPerToken
                : model1_rope_fp8::kBytesPerToken;
            KU_ASSERT(params.stride_kv_row == BYTES_PER_TOKEN,
                      "Each page block in KV cache must be the e4m3-RoPE MODEL1-family row of this format (kv_format_rope_fp8.h)");
            if (params.extra_kv != nullptr) {
                KU_ASSERT(params.stride_extra_kv_row == BYTES_PER_TOKEN,
                          "Each page block in extra KV cache must be the e4m3-RoPE MODEL1-family row of this format (kv_format_rope_fp8.h)");
            }
        } else {
            constexpr int BYTES_PER_TOKEN = HEAD_DIM_NOPE + 2*HEAD_DIM_ROPE + 8;
            KU_ASSERT(params.stride_kv_row == BYTES_PER_TOKEN, "Each page block in KV cache must be contiguous for head64 sparse fp8 decoding attention in MODEL1");
            if (params.extra_kv != nullptr) {
                KU_ASSERT(params.stride_extra_kv_row == BYTES_PER_TOKEN, "Each page block in extra KV cache must be contiguous for head64 sparse fp8 decoding attention in MODEL1");
            }
        }
    } else if constexpr (IS_ROPE_FP8) {
        KU_ASSERT(params.extra_kv == nullptr, "V3.2 RoPE-FP8 does not support extra KV cache");
        KU_ASSERT((params.topk_length != nullptr) == HAVE_TOPK_LENGTH, "V3.2 RoPE-FP8 topk_length must match the HAVE_TOPK_LENGTH instantiation");
        KU_ASSERT(params.stride_kv_row == rope_fp8::kBytesPerToken,
                  "Each page block in KV cache must be the 608 B RoPE-FP8 row (kv_format_rope_fp8.h)");
    } else {
        // V32: bf16 RoPE，每 token 656 B
        KU_ASSERT(params.extra_kv == nullptr, "V3.2 does not support extra KV cache");
        KU_ASSERT((params.topk_length != nullptr) == HAVE_TOPK_LENGTH, "V3.2 topk_length must match the HAVE_TOPK_LENGTH instantiation");
        KU_ASSERT(params.stride_kv_row == 656);
    }
    auto mla_kernel = &flash_fwd_splitkv_mla_fp8_sparse_kernel<KernelTemplate<MODEL_TYPE, NUM_HEADS, HAVE_TOPK_LENGTH>>;
    constexpr size_t smem_size = 32768; // lds复用
    mla_kernel<<<dim3(NUM_M_BLOCKS, params.s_q, params.num_sm_parts), NUM_THREADS, smem_size, params.stream>>>(params);
}

template<ModelType MODEL_TYPE, int NUM_HEADS, bool HAVE_TOPK_LENGTH>
void KernelTemplate<MODEL_TYPE, NUM_HEADS, HAVE_TOPK_LENGTH>::run_fixed_split(
    const SparseAttnDecodeParams &params) {
    KU_ASSERT(params.h_kv == 1);
    KU_ASSERT(params.topk % TOPK_BLOCK_SIZE == 0);
    KU_ASSERT(params.d_qk == HEAD_DIM_K);
    KU_ASSERT(params.d_v == HEAD_DIM_V);
    KU_ASSERT(params.use_fixed_split);
    KU_ASSERT(params.fixed_num_splits >= 1);
    KU_ASSERT(params.fixed_partition_size >= TOPK_BLOCK_SIZE);
    KU_ASSERT(params.fixed_partition_size % TOPK_BLOCK_SIZE == 0);

    if constexpr (IS_MODEL1) {
        if constexpr (IS_M1_ROPE_QUANT) {
            // 两个 512 维量化变体：528 = MODEL1_ROPE_FP8（fp32 RoPE scale），
            // 520 = MODEL1_ROPE_E8M0（e8m0 RoPE scale，scale 行 8 B）。
            constexpr int BYTES_PER_TOKEN = IS_M1_E8M0
                ? model1_rope_e8m0::kBytesPerToken
                : model1_rope_fp8::kBytesPerToken;
            KU_ASSERT(params.stride_kv_row == BYTES_PER_TOKEN,
                      "Each page block in KV cache must be the e4m3-RoPE MODEL1-family row of this format (kv_format_rope_fp8.h)");
            if (params.extra_kv != nullptr) {
                KU_ASSERT(params.stride_extra_kv_row == BYTES_PER_TOKEN,
                          "Each page block in extra KV cache must be the e4m3-RoPE MODEL1-family row of this format (kv_format_rope_fp8.h)");
            }
        } else {
            constexpr int BYTES_PER_TOKEN = HEAD_DIM_NOPE + 2*HEAD_DIM_ROPE + 8;
            KU_ASSERT(params.stride_kv_row == BYTES_PER_TOKEN);
            if (params.extra_kv != nullptr) {
                KU_ASSERT(params.stride_extra_kv_row == BYTES_PER_TOKEN);
            }
            KU_ASSERT((params.topk_length != nullptr) == HAVE_TOPK_LENGTH,
                      "MODEL1 topk_length must match the compiled length specialization");
        }
    } else if constexpr (IS_ROPE_FP8) {
        KU_ASSERT(params.extra_kv == nullptr, "V3.2 RoPE-FP8 does not support extra KV cache");
        KU_ASSERT((params.topk_length != nullptr) == HAVE_TOPK_LENGTH, "V3.2 RoPE-FP8 topk_length must match the HAVE_TOPK_LENGTH instantiation");
        KU_ASSERT(params.stride_kv_row == rope_fp8::kBytesPerToken,
                  "Each page block in KV cache must be the 608 B RoPE-FP8 row (kv_format_rope_fp8.h)");
    } else {
        // V32: bf16 RoPE，每 token 656 B
        KU_ASSERT(params.extra_kv == nullptr, "V3.2 does not support extra KV cache");
        KU_ASSERT((params.topk_length != nullptr) == HAVE_TOPK_LENGTH, "V3.2 topk_length must match the HAVE_TOPK_LENGTH instantiation");
        KU_ASSERT(params.stride_kv_row == 656);
    }

    auto mla_kernel =
        &flash_fwd_fixed_splitkv_mla_fp8_sparse_kernel<KernelTemplate<MODEL_TYPE, NUM_HEADS, HAVE_TOPK_LENGTH>>;
    constexpr size_t smem_size = 32768;
    mla_kernel<<<dim3(NUM_M_BLOCKS, params.s_q, params.b * params.fixed_num_splits),
                 NUM_THREADS, smem_size, params.stream>>>(params);
    CHECK_CUDA_KERNEL_LAUNCH();
}

template<ModelType MODEL_TYPE, int NUM_HEADS>
void run_flash_splitkv_mla_fp8_sparse_kernel(const SparseAttnDecodeParams &params) {
    // V32 / V32_ROPE_FP8 / MODEL1 / MODEL1_ROPE_FP8 / MODEL1_ROPE_E8M0 统一：
    // 有 topk_length 走动态特化，否则走静态特化（与基线等价）
    if (params.topk_length != nullptr) {
        KernelTemplate<MODEL_TYPE, NUM_HEADS, true>::run(params);
    } else {
        KernelTemplate<MODEL_TYPE, NUM_HEADS, false>::run(params);
    }
}

} // original namespace
#include "headshare8_kernel.cuh"
namespace gfx93::decode::sparse_fp8 {
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
// 调用方已用 CUDAGuard 切到 q 所在设备；按设备号缓存架构判断，避免每次调用都查询设备属性。
inline bool current_device_is_gfx938() {
    int device = -1;
    if (hipGetDevice(&device) != hipSuccess || device < 0) return false;
    constexpr int kMaxCachedDevices = 64;
    static std::atomic<int8_t> cache[kMaxCachedDevices];  // 0 未知，1 是，2 否（静态存储零初始化）
    if (device < kMaxCachedDevices) {
        const int8_t cached = cache[device].load(std::memory_order_relaxed);
        if (cached != 0) return cached == 1;
    }
    hipDeviceProp_t props{};
    const bool is_gfx938 = hipGetDeviceProperties(&props, device) == hipSuccess
        && std::strncmp(props.gcnArchName, "gfx938", 6) == 0
        && (props.gcnArchName[6] == '\0' || props.gcnArchName[6] == ':');
    if (device < kMaxCachedDevices) cache[device].store(is_gfx938 ? 1 : 2, std::memory_order_relaxed);
    return is_gfx938;
}
#endif

#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
// GROUPS 2 = hs8, GROUPS 1 = gpf (headshare8_config.h).
template<ModelType MODEL_TYPE, int NUM_HEADS, int GROUPS>
void run_headshare8_fixed_split(const SparseAttnDecodeParams &params, Hs8Addr addr) {
    switch (addr) {
    case Hs8Addr::Fold42640:
        headshare8::KernelTemplate<MODEL_TYPE, NUM_HEADS, false, Hs8Addr::Fold42640, GROUPS>::run_fixed_split(params);
        break;
    case Hs8Addr::Contig:
        headshare8::KernelTemplate<MODEL_TYPE, NUM_HEADS, false, Hs8Addr::Contig, GROUPS>::run_fixed_split(params);
        break;
    case Hs8Addr::Paged:
        headshare8::KernelTemplate<MODEL_TYPE, NUM_HEADS, false, Hs8Addr::Paged, GROUPS>::run_fixed_split(params);
        break;
    }
}
#endif

// Launches the main kernel the API picked (fixed_split_policy.h: params.fixed_kernel and, for the
// specialised kernels, params.fixed_kv_addr). The split and the combine workspace were sized for
// that choice, so nothing is re-decided here; an instantiation that cannot run the requested kernel
// is an error rather than a silent fallback.
template<ModelType MODEL_TYPE, int NUM_HEADS>
void run_flash_fixed_splitkv_mla_fp8_sparse_kernel(const SparseAttnDecodeParams &params) {
    const FixedKernel kernel = static_cast<FixedKernel>(params.fixed_kernel);
    if (kernel != FixedKernel::Generic) {
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
        if constexpr (MODEL_TYPE == ModelType::V32 && NUM_HEADS == 64) {
            if (!current_device_is_gfx938()) {
                THROW_KU_EXCEPTION("FlashMLA", "fixed split kernel ", kernel_name(kernel), " needs gfx938");
            }
            if (kernel == FixedKernel::Hs8) {
                run_headshare8_fixed_split<MODEL_TYPE, NUM_HEADS, 2>(params, static_cast<Hs8Addr>(params.fixed_kv_addr));
                return;
            }
            if (kernel == FixedKernel::Gpf) {
                run_headshare8_fixed_split<MODEL_TYPE, NUM_HEADS, 1>(params, static_cast<Hs8Addr>(params.fixed_kv_addr));
                return;
            }
        }
#endif
        THROW_KU_EXCEPTION("FlashMLA", "fixed split kernel ", kernel_name(kernel), " is not available for this instantiation");
    }
    if (params.topk_length != nullptr) {
        KernelTemplate<MODEL_TYPE, NUM_HEADS, true>::run_fixed_split(params);
    } else {
        KernelTemplate<MODEL_TYPE, NUM_HEADS, false>::run_fixed_split(params);
    }
}

}
