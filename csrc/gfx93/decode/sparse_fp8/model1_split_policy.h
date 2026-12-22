#pragma once

#include "params.h"

namespace gfx93::decode::sparse_fp8 {

// Called for aligned MODEL1 windows on gfx938. Inspect only the host-side
// shape and pointer presence so graph replay can change lengths freely.
inline bool model1_auto_fixed(const SparseAttnDecodeParams& p, int cus) {
    if (cus != 72 || p.extra_topk_length) return false;
    if (!p.topk_length) {
        return !(p.h_q == 64 && p.s_q == 1 && p.topk == 128 && p.extra_topk == 2048 &&
                 p.b > 40 && p.b != 64 && p.b != 128);
    }

    // The main window needs one or two tiles, while the extra window
    // always contributes 8 or 32. With at most one unsplit wave, the
    // one-tile imbalance costs less than runtime scheduling on gfx938.
    const int64_t rows = int64_t(p.b) * p.s_q;
    return p.h_q == 64 && (p.s_q == 1 || p.s_q == 6) &&
           p.topk == 128 && (p.extra_topk == 512 || p.extra_topk == 2048) &&
           p.page_block_size == 256 && p.extra_page_block_size == 64 &&
           !p.attn_sink && rows >= 5 && rows * 4 <= 2 * cus;
}

// Zero preserves the balanced fallback. Measured on 72-CU gfx938;
// only MODEL1 h64, SQ=1 and the validated sparse windows use this table.
inline constexpr int kModel1Splits512[41] = {
    0, 0, 5, 5, 4, 0, 0, 5, 0, 4,
    0, 3, 3, 0, 0, 0, 0, 2, 2, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0,
};
inline constexpr int kModel1Splits2048[41] = {
    0, 0, 9, 12, 9, 7, 6, 5, 0, 4,
    0, 3, 3, 0, 0, 0, 0, 2, 2, 3,
    3, 3, 3, 3, 3, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 3, 3, 3,
    2,
};

inline int model1_measured_split(const SparseAttnDecodeParams& p,
                                 bool is_gfx938, int cus) {
    if (!is_gfx938 || cus != 72 || p.model_type != ModelType::MODEL1 ||
        p.h_q != 64 || p.s_q != 1 || p.b < 1 || p.b > 40 ||
        p.topk != 128 || p.topk_length || p.extra_topk_length || p.attn_sink ||
        p.page_block_size != 256 || p.extra_page_block_size != 64)
        return 0;
    if (p.extra_topk == 512) return kModel1Splits512[p.b];
    if (p.extra_topk == 2048) return kModel1Splits2048[p.b];
    return 0;
}

} // namespace gfx93::decode::sparse_fp8
