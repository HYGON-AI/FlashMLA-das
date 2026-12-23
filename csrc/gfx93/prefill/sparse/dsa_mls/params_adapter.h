// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>
#include <cstring>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <cmath>
#include <limits>

#include <hip/hip_runtime_api.h>

#include "../../../../params.h"
#include "legacy/include/flash.h"

namespace gfx93::fwd::dsa_mls::detail {

static inline bool can_run_resident512_prefill(const SparseAttnFwdParams& p) {
    return p.d_qk == 512 && p.d_v == 512 && p.h_q == 64 && p.h_kv == 1 &&
        p.topk > 0 && p.topk % 64 == 0 && p.s_q > 0 &&
        p.s_q <= std::numeric_limits<int>::max() / 64 && p.s_kv > 0 &&
        p.sm_scale > 0.0f && std::isfinite(p.sm_scale) && std::isfinite(p.sm_scale_div_log2) &&
        p.stride_q_h_q > 0 && p.stride_q_h_q % 8 == 0 &&
        p.stride_q_s_q > 0 && p.stride_q_s_q % 8 == 0 &&
        p.stride_kv_s_kv > 0 && p.stride_kv_s_kv < 8192 && p.stride_kv_s_kv % 8 == 0 &&
        p.stride_indices_s_q > 0 &&
        reinterpret_cast<uintptr_t>(p.q) % 16 == 0 &&
        reinterpret_cast<uintptr_t>(p.kv) % 16 == 0;
}

static inline bool can_run_resident576_prefill(const SparseAttnFwdParams& params) {
    const char* resident = std::getenv("FLASH_MLA_ENABLE_MLS_RESIDENT_PREFILL");
    if ((resident == nullptr || std::strcmp(resident, "1") == 0) &&
        params.d_qk == 576 && params.d_v == 512 && params.h_q == 64 && params.h_kv == 1 &&
        params.topk == 2048 && params.topk_length == nullptr &&
        params.q8 == nullptr && params.k8 == nullptr &&
        params.s_q > 0 && params.s_kv > 0 &&
        params.stride_q_h_q > 0 && params.stride_q_s_q > 0 &&
        params.stride_kv_s_kv > 0 && params.stride_kv_s_kv < 8192 &&
        params.stride_indices_s_q > 0) {
        int device;
        hipDeviceProp_t properties;
        return hipGetDevice(&device) == hipSuccess &&
            hipGetDeviceProperties(&properties, device) == hipSuccess &&
            std::strncmp(properties.gcnArchName, "gfx938", 6) == 0;
    }
    return false;
}

static inline bool can_run(const SparseAttnFwdParams& params) {
    if (params.d_qk == 512 && params.d_v == 512 && params.h_q == 64 &&
        params.h_kv == 1 && params.topk > 0 && params.topk % 64 == 0) {
        return can_run_resident512_prefill(params);
    }
    if (can_run_resident512_prefill(params)) return true;
    if (params.d_v != 512) return false;
    if (params.d_qk != 512 && params.d_qk != 576) return false;
    if (params.h_kv != 1) return false;
    if (params.h_q != 64 && params.h_q != 128) return false;
    if (!(params.topk <= 1024 || params.topk == 2048)) return false;
    if ((params.q8 != nullptr) != (params.k8 != nullptr)) return false;
    if (params.q8 != nullptr && (params.q_scale == nullptr || params.k_scale == nullptr)) return false;
    if (params.topk == 2048) {
        if (params.topk_length != nullptr) return false;
        const bool qk_ready = params.q8 != nullptr && params.k8 != nullptr &&
                              params.q_scale != nullptr && params.k_scale != nullptr &&
                              params.d_qk == 576 && params.s_kv >= 24576;
        if (params.attn_sink != nullptr && !qk_ready && !can_run_resident576_prefill(params)) return false;
    }
    return true;
}

static inline bool can_run_qk_fp8(const SparseAttnFwdParams& params) {
    if (params.d_qk != 576 || params.d_v != 512) return false;
    if (params.h_kv != 1) return false;
    if (params.h_q != 64 && params.h_q != 128) return false;
    if (params.topk != 2048 || params.topk_length != nullptr) return false;
    if (params.s_q <= 0 || params.s_kv < 24576) return false;
    if (params.stride_q_s_q <= 0 || params.stride_q_h_q <= 0) return false;
    if (params.stride_kv_s_kv <= 0 || params.stride_kv_h_kv <= 0) return false;
    if (params.stride_indices_s_q <= 0 || params.stride_indices_h_kv <= 0) return false;
    if (params.stride_q_h_q < params.d_qk) return false;
    if ((int64_t)params.stride_q_s_q < (int64_t)params.h_q * params.stride_q_h_q) return false;
    if (params.stride_kv_s_kv < params.d_qk) return false;
    if (params.stride_kv_s_kv % 8 != 0) return false;
    if (params.stride_indices_s_q < params.topk) return false;
    if (params.stride_indices_s_q % 4 != 0) return false;
    if (params.stride_indices_h_kv % 4 != 0) return false;
    constexpr int64_t kIntMax = 2147483647;
    constexpr int64_t kAddrMargin = 16;
    const int64_t seqlen_q = (int64_t)params.s_q * params.h_q;
    if (seqlen_q > kIntMax - 63) return false;
    if ((int64_t)(params.s_kv - 1) * (params.d_qk / 4) > kIntMax - kAddrMargin) return false;
    if ((int64_t)(params.s_kv - 1) * params.stride_kv_s_kv * 2 > kIntMax - kAddrMargin) return false;
    if ((int64_t)params.s_q * params.stride_indices_s_q > kIntMax) return false;
    return true;
}

static inline bool should_run(const SparseAttnFwdParams& params) {
    if (!can_run(params)) return false;
    if (can_run_resident512_prefill(params)) return true;

    if (can_run_resident576_prefill(params)) return true;

    if (params.d_qk == 512 && params.h_q == 64 && params.topk == 512 &&
        params.s_kv >= 28672) {
        return true;
    }

    if (params.d_qk == 512 && params.h_q == 128 && params.topk == 1024 &&
        params.s_kv >= 26624) {
        return true;
    }

    if (params.d_qk == 576 && params.topk == 2048 &&
        params.s_kv >= 24576) {
        return true;
    }

    return false;
}

static inline Flash_fwd_mla_params_dsa make_kernel_params(const SparseAttnFwdParams& src) {
    if (!can_run(src)) {
        throw std::runtime_error(
            "DSA MLS sparse prefill only supports d_qk=512/576, d_v=512, "
            "h_kv=1, h_q=64/128, topk<=1024, or topk=2048 without topk_length "
            "(topk=2048 with attn_sink requires gfx938 D576 H64 resident or QK-FP8 buffers); "
            "gfx938 D512 H64 resident prefill additionally supports positive multiples of 64");
    }

    Flash_fwd_mla_params_dsa dst;
    std::memset(&dst, 0, sizeof(dst));

    dst.layout = 1;
    dst.b = 1;
    dst.h = 1;
    dst.h_k = src.h_kv;
    dst.h_h_k_ratio = dst.h / dst.h_k;
    dst.mtp = 1;
    dst.ngroups = src.h_q / src.h_kv;
    dst.topk = src.topk;
    dst.d = src.d_qk;
    dst.d_v = src.d_v;
    dst.scale_softmax = src.sm_scale;
    dst.scale_softmax_log2 = src.sm_scale_div_log2;

    dst.cu_seqlens_q = nullptr;
    dst.cu_seqlens_k = nullptr;
    dst.cu_seqlens_k_new = nullptr;
    dst.topk_length = src.topk_length;
    dst.attn_sink = src.attn_sink;

    dst.q_ptr = src.q;
    dst.k_ptr = src.kv;
    dst.v_ptr = src.kv;
    dst.o_ptr = src.out;
    dst.sparse_indices = src.indices;
    dst.softmax_lse_ptr = src.lse;
    dst.scores_max_ptr = src.max_logits;
    dst.scores_sum_ptr = nullptr;

    dst.block_table = nullptr;
    dst.block_table_batch_stride = 0;
    dst.page_block_size = 0;
    dst.is_causal = false;

    dst.q_batch_stride = 0;
    dst.q_token_stride = src.stride_q_s_q;
    dst.q_head_stride = src.stride_q_h_q;
    dst.q_row_stride = dst.q_head_stride;

    dst.k_batch_stride = 0;
    dst.k_row_stride = src.stride_kv_s_kv;
    dst.k_head_stride = src.stride_kv_h_kv;
    dst.v_batch_stride = 0;
    dst.v_row_stride = src.stride_kv_s_kv;
    dst.v_head_stride = src.stride_kv_h_kv;

    dst.o_batch_stride = 0;
    dst.o_row_stride = src.h_q * src.d_v;
    dst.o_head_stride = src.d_v;

    dst.sparse_indices_batch_stride = 0;
    dst.sparse_indices_row_stride = src.stride_indices_s_q;
    dst.sparse_indices_head_stride = src.stride_indices_h_kv;
    dst.sparse_indices_topk_stride = 1;

    dst.seqlen_q = src.s_q * dst.ngroups;
    dst.seqlen_k = src.s_kv;
    dst.max_seqlen = src.s_q;
    dst.is_bf16 = true;
    dst.is_e4m3 = false;
    dst.is_int8 = false;
    dst.cu_count = src.num_sm;
    dst.seqlenq_ngroups_swapped = true;
    dst.is_seqlens_k_cumulative = false;
    dst.splitkv_use_fp32_as_accum = false;
    dst.num_splits = 0;
    dst.partition_size = src.topk;

    // QK-FP8（q8/k8 为空则走原 bf16 路径）
    dst.q8_ptr = src.q8;
    dst.k8_ptr = src.k8;
    dst.scales_q_ptr = src.q_scale;
    dst.scales_k_ptr = src.k_scale;
    dst.fp8_flags = 1;
    if (const char* v = std::getenv("FLASH_MLA_DSA_FP8_FLAGS")) dst.fp8_flags = std::atoi(v);

    return dst;
}

}  // namespace gfx93::fwd::dsa_mls::detail
