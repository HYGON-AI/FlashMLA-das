// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include <hip/hip_runtime.h>

#include "legacy/include/flash.h"
#include "kernels.h"

namespace gfx93::fwd::dsa_mls {

static constexpr uint32_t kDsaMlsH64SmemBytes = 21 * 1024;

template<
    typename Kernel_traits,
    bool Is_dropout,
    bool IsEvenMNConst,
    bool Is_MTP,
    bool Is_causal,
    bool Has_extra,
    bool DecodeCLoad>
static inline void launch_dsa_decode_one_split(Flash_fwd_mla_params_dsa& params,
                                               dim3 dimGrid,
                                               dim3 dimBlock,
                                               hipStream_t stream) {
    // Use the guarded direct splitkv implementation for one-split decode so
    // small topk cases share the same index bounds handling as split decode.
    flash::flash_mla_dsa_decode_h64_splitkv_direct_kernel<
        Kernel_traits, true, Is_dropout, false, Is_causal,
        IsEvenMNConst, true, false, Is_MTP, 0, DecodeCLoad, Has_extra, Flash_fwd_mla_params_dsa>
        <<<dimGrid, dimBlock, kDsaMlsH64SmemBytes, stream>>>(params);
}

template<
    typename Kernel_traits,
    bool Is_dropout,
    bool IsEvenMNConst,
    bool Is_MTP,
    bool Is_causal,
    bool Has_extra,
    bool DecodeCLoad>
static inline void launch_dsa_decode_splitkv(Flash_fwd_mla_params_dsa& params,
                                             dim3 dimGrid,
                                             dim3 dimBlock,
                                             hipStream_t stream) {
    if (params.splitkv_use_meta_dispatch) {
        flash::flash_mla_dsa_decode_h64_splitkv_meta_kernel<
            Kernel_traits, true, Is_dropout, false, Is_causal,
            IsEvenMNConst, true, false, Is_MTP, 0, DecodeCLoad, Has_extra, Flash_fwd_mla_params_dsa>
            <<<dimGrid, dimBlock, kDsaMlsH64SmemBytes, stream>>>(params);
    } else {
        flash::flash_mla_dsa_decode_h64_splitkv_kernel<
            Kernel_traits, true, Is_dropout, false, Is_causal,
            IsEvenMNConst, true, false, Is_MTP, 0, DecodeCLoad, Has_extra, Flash_fwd_mla_params_dsa>
            <<<dimGrid, dimBlock, kDsaMlsH64SmemBytes, stream>>>(params);
    }
}

template<
    typename Kernel_traits,
    int Headdim,
    int HeaddimV,
    bool Is_dropout,
    bool IsEvenMNConst,
    bool Is_MTP,
    bool Is_causal>
static inline void launch_dsa_prefill(Flash_fwd_mla_params_dsa& params,
                                      dim3 dimGrid,
                                      dim3 dimBlock,
                                      hipStream_t stream) {
    if (params.topk == 2048) {
        constexpr bool CanUseFastTopk2048 = Headdim == 576 && HeaddimV == 512;
        if constexpr (CanUseFastTopk2048) {
            if (std::getenv("FLASH_MLA_DSA_FP8_DEBUG") != nullptr) {
                fprintf(stderr, "[FP8_DEBUG] launch_dsa_prefill q8=%p k8=%p seqlen_k=%d topk=%d flags=%d\n",
                        (void*)params.q8_ptr, (void*)params.k8_ptr, (int)params.seqlen_k, (int)params.topk, params.fp8_flags);
            }
            // The resident tile follows sparse TopK; KV bounds are runtime parameters.
            if constexpr (!Is_causal && !Is_MTP) {
                const char* resident = std::getenv("FLASH_MLA_ENABLE_MLS_RESIDENT_PREFILL");
                if (params.q8_ptr == nullptr && params.ngroups == 64 && params.seqlen_q > 0 && params.seqlen_q % 64 == 0 &&
                    params.seqlen_k > 0 &&
                    (resident == nullptr || std::strcmp(resident, "1") == 0) &&
                    params.softmax_lse_ptr != nullptr && params.scores_max_ptr != nullptr &&
                    params.q_head_stride > 0 && params.q_token_stride > 0 &&
                    params.k_row_stride > 0 && params.k_row_stride < 8192 &&
                    params.v_row_stride == params.k_row_stride &&
                    params.sparse_indices_row_stride > 0) {
                    int device;
                    hipDeviceProp_t properties;
                    if (hipGetDevice(&device) == hipSuccess &&
                        hipGetDeviceProperties(&properties, device) == hipSuccess &&
                        std::strncmp(properties.gcnArchName, "gfx938", 6) == 0) {
                        if (params.attn_sink != nullptr) {
                            flash::mls_resident16_kernel<576, true>
                                <<<dimGrid, dimBlock, kDsaMlsH64SmemBytes, stream>>>(params);
                        } else {
                            flash::mls_resident16_kernel<>
                                <<<dimGrid, dimBlock, kDsaMlsH64SmemBytes, stream>>>(params);
                        }
                        return;
                    }
                }
            }
            if (params.k8_ptr != nullptr && params.q8_ptr != nullptr &&
                params.scales_q_ptr != nullptr && params.scales_k_ptr != nullptr &&
                params.seqlen_k >= params.topk) {
                // QK 用 fp8（FLASH_MLA_DSA_FP8_QK=1 时由 sparse_fwd.h 填 q8/k8）
                flash::flash_mla_dsa_prefill_h64_topk2048_fast_fp8qk_kernel<
                    Kernel_traits, true, Is_dropout, false, Is_causal,
                    IsEvenMNConst, true, false, Is_MTP, 0, Flash_fwd_mla_params_dsa>
                    <<<dimGrid, dimBlock, kDsaMlsH64SmemBytes, stream>>>(params);
            } else if (params.seqlen_k < params.topk) {
                flash::flash_mla_dsa_prefill_h64_topk2048_fast_kernel<
                    Kernel_traits, true, Is_dropout, false, Is_causal,
                    IsEvenMNConst, true, false, Is_MTP, 0, true, Flash_fwd_mla_params_dsa>
                    <<<dimGrid, dimBlock, kDsaMlsH64SmemBytes, stream>>>(params);
            } else {
                flash::flash_mla_dsa_prefill_h64_topk2048_fast_kernel<
                    Kernel_traits, true, Is_dropout, false, Is_causal,
                    IsEvenMNConst, true, false, Is_MTP, 0, false, Flash_fwd_mla_params_dsa>
                    <<<dimGrid, dimBlock, kDsaMlsH64SmemBytes, stream>>>(params);
            }
        } else {
            flash::flash_mla_dsa_prefill_h64_kernel<
                Kernel_traits, true, Is_dropout, false, Is_causal,
                IsEvenMNConst, true, false, Is_MTP, 0, Flash_fwd_mla_params_dsa>
                <<<dimGrid, dimBlock, kDsaMlsH64SmemBytes, stream>>>(params);
        }
    } else {
        flash::flash_mla_dsa_prefill_h64_topk1024_kernel<
            Kernel_traits, true, Is_dropout, false, Is_causal,
            IsEvenMNConst, true, false, Is_MTP, 0, Flash_fwd_mla_params_dsa>
            <<<dimGrid, dimBlock, kDsaMlsH64SmemBytes, stream>>>(params);
    }
}

}  // namespace gfx93::fwd::dsa_mls
