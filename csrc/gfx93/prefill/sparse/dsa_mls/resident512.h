#pragma once

#include <cstdint>
#include <cmath>
#include <limits>
#include <hip/hip_runtime_api.h>
#include "legacy/include/flash.h"

namespace gfx93::fwd::dsa_mls {

inline constexpr uint32_t kResident512SmemBytes = 16 * 1024 + 64 * sizeof(int);

static inline bool resident512_cache_supported(const void* pointer, int tokens,
                                               int page, int block_stride, int row_stride) {
    if (pointer == nullptr || tokens <= 0 || row_stride <= 0 || row_stride >= 8192 ||
        row_stride % 8 != 0 || reinterpret_cast<uintptr_t>(pointer) % 16 != 0) return false;
    if (page == 0) return true;
    if (page < 0 || tokens % page != 0 || block_stride < int64_t(page) * row_stride ||
        block_stride % row_stride != 0) return false;
    const int64_t records = int64_t(tokens / page - 1) * (block_stride / row_stride) + page;
    return records <= std::numeric_limits<int>::max();
}

static inline bool can_run_resident512(const Flash_fwd_mla_params_dsa& p,
                                      bool split_decode = false) {
    if (!p.is_bf16 || p.d != 512 || p.d_v != 512 || p.h_k != 1 || p.ngroups != 64 ||
        p.mtp != 1 || p.is_causal || !(p.scale_softmax > 0.0f) ||
        !std::isfinite(p.scale_softmax) || !std::isfinite(p.scale_softmax_log2) ||
        p.seqlen_q <= 0 || p.seqlen_q % 64 != 0 ||
        p.topk <= 0 || p.topk % 64 != 0 || p.extra_topk < 0 || p.extra_topk % 64 != 0 ||
        p.sparse_indices == nullptr || p.sparse_indices_row_stride <= 0 ||
        p.sparse_indices_topk_stride != 1 ||
        p.q_ptr == nullptr || reinterpret_cast<uintptr_t>(p.q_ptr) % 16 != 0 ||
        p.q_head_stride <= 0 || p.q_head_stride % 8 != 0 ||
        p.q_token_stride <= 0 || p.q_token_stride % 8 != 0 || p.q_batch_stride % 8 != 0 ||
        p.o_ptr == nullptr || p.o_head_stride != 512 || p.o_row_stride != 64 * 512 ||
        p.k_ptr != p.v_ptr || p.k_row_stride != p.v_row_stride ||
        p.k_batch_stride != p.v_batch_stride ||
        !resident512_cache_supported(p.k_ptr, p.seqlen_k, p.page_block_size,
                                     p.k_batch_stride, p.k_row_stride)) return false;
    if (p.page_block_size > 0) {
        if (p.decode_use_c_load ||
            (!split_decode && (p.num_splits != 1 || p.max_seqlen < 128))) return false;
    } else if (p.num_splits != 0 || p.b != 1 || p.extra_topk != 0) {
        return false;
    }
    return p.extra_topk == 0 ||
        (p.extra_sparse_indices != nullptr && p.extra_sparse_indices_row_stride > 0 &&
         p.extra_sparse_indices_topk_stride == 1 && p.extra_k_ptr == p.extra_v_ptr &&
         p.extra_k_row_stride == p.extra_v_row_stride &&
         p.extra_k_batch_stride == p.extra_v_batch_stride &&
         resident512_cache_supported(p.extra_k_ptr, p.extra_seqlen_k, p.extra_page_block_size,
                                     p.extra_k_batch_stride, p.extra_k_row_stride));
}

void run_resident512(const Flash_fwd_mla_params_dsa& params, hipStream_t stream);
int resident512_decode_splits(const Flash_fwd_mla_params_dsa& params);
void run_resident512_decode(const Flash_fwd_mla_params_dsa& params,
                                  float* workspace, int splits, hipStream_t stream);

}  // namespace gfx93::fwd::dsa_mls
