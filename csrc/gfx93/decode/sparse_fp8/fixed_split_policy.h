#pragma once

// Host-only kernel and split selection for the gfx938 FP8 sparse decode fixed split-KV path.
// The API (csrc/api/sparse_decode.h) calls choose_fixed_split() once per call, sizes the combine
// workspace from the returned split and passes kernel and KV addressing to the dispatcher in
// params.fixed_kernel / params.fixed_kv_addr, so the launch and the workspace always agree.
//
// Environment:
//   FLASH_MLA_FP8_KERNEL       auto (default) | generic | hs8 | gpf. A forced kernel the input
//                              cannot run is an error naming the reason.
//   FLASH_MLA_FP8_FIXED_SPLITS positive integer: requested split, kept as given (effective split =
//                              requested clamped to [1, total_blocks]; empty partitions are valid).
//   FLASH_MLA_FP8_SPLIT_POLICY table (default) | legacy. legacy = the original formula
//                              max(target_ctas / (b * s_q * head_groups), 1), target 32 (h_q > 16)
//                              or 128 (h_q <= 16), reproducible independent of the table.
// Split precedence: FIXED_SPLITS, else legacy policy, else the measured policy (lookup for small
// b * s_q on 64 CUs, rules elsewhere; for a forced kernel, that kernel's split). Inputs outside the
// measured policy (not V32 h_q 64 topk 2048, or topk_length / attn_sink) keep the legacy split.
// Kernel: the forced one; else the policy's kernel; for a forced or legacy split, hs8 where it beats
// generic at that split. gpf is only picked by the lookup.

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#include "params.h"

namespace gfx93::decode::sparse_fp8 {

// Byte offset of token t's 656-byte row on the gfx938 V32 h64 path, chosen on the host from the KV view.
enum class Hs8Addr : int {
    Fold42640 = 0,  // page 64, page stride 42640: (t + t / 64) * 656
    Contig = 1,     // page stride == page_block_size * 656: t * 656
    Paged = 2,      // power-of-two page size, other page stride: (t / P) * page_stride + (t % P) * 656
};

// Fixed split main kernels. Hs8 and Gpf are the gfx938 V32 h64 specialisations; both copy the
// next tile's high half to LDS during the current tile (headshare8_kernel.cuh).
enum class FixedKernel : int {
    Generic = 0,  // BLOCK_M 16, 256 threads, 32 KiB LDS, 2 CTAs/CU, any head count / feature
    Hs8 = 1,      // headshare8: BLOCK_M 32 (two head groups share K/V), 512 threads, 64 KiB LDS
    Gpf = 2,      // BLOCK_M 16, 256 threads, 64 KiB LDS (1 CTA/CU): hs8's pipeline at generic's grid
};

enum class KernelRequest { Invalid = -1, Auto, Generic, Hs8, Gpf };

inline const char* kernel_name(FixedKernel k) {
    switch (k) {
    case FixedKernel::Generic: return "generic";
    case FixedKernel::Hs8: return "hs8";
    case FixedKernel::Gpf: return "gpf";
    }
    return "?";
}

inline const char* addr_name(Hs8Addr addr) {
    switch (addr) {
    case Hs8Addr::Fold42640: return "fold42640";
    case Hs8Addr::Contig: return "contig";
    case Hs8Addr::Paged: return "paged";
    }
    return "?";
}

// nullptr if the KV view admits addressing mode `addr`, else the reason. Rows are addressed with a
// 32-bit buffer voffset, so the byte range the kernel can touch (the buffer num_records) must be
// < 2^31. The range is the view's real extent: num_blocks * stride is not used for zero or
// overlapping page strides.
inline const char* kv_view_reject_reason(const SparseAttnDecodeParams& p, Hs8Addr addr) {
    if (p.stride_kv_row != 656) return "kv row stride != 656";
    if (p.num_blocks <= 0 || p.page_block_size <= 0) return "empty kv cache";
    if (p.stride_kv_block < 0) return "negative kv page stride";
    if (reinterpret_cast<uintptr_t>(p.kv) % 16 != 0) return "kv base not 16-byte aligned";
    if (p.stride_kv_block % 16 != 0) return "kv page stride not a multiple of 16 bytes";
    const int64_t nb = p.num_blocks, page = p.page_block_size, stride = p.stride_kv_block;
    int64_t range = 0;
    switch (addr) {
    case Hs8Addr::Fold42640:
        if (page != 64 || stride != 42640) return "fold42640 needs page_block_size 64 and page stride 42640";
        range = nb * 42640;
        break;
    case Hs8Addr::Contig:
        if (stride != page * 656 && nb != 1) return "contig needs page stride == page_block_size * 656";
        range = nb * page * 656;
        break;
    case Hs8Addr::Paged:
        if ((page & (page - 1)) != 0) return "paged needs a power-of-two page_block_size";
        range = (nb - 1) * stride + page * 656;
        break;
    }
    if (range >= (int64_t(1) << 31)) return "kv byte range >= 2^31 (32-bit buffer offset)";
    return nullptr;
}

// Addressing mode for the KV view, preferring the original fold, then contiguous, then general
// paged. Returns nullptr and sets *addr, or returns the reason no mode fits.
inline const char* select_kv_addr(const SparseAttnDecodeParams& p, Hs8Addr* addr) {
    for (Hs8Addr a : {Hs8Addr::Fold42640, Hs8Addr::Contig, Hs8Addr::Paged}) {
        if (kv_view_reject_reason(p, a) == nullptr) {
            *addr = a;
            return nullptr;
        }
    }
    const bool contiguous = p.num_blocks == 1
        || static_cast<int64_t>(p.stride_kv_block) == static_cast<int64_t>(p.page_block_size) * 656;
    return kv_view_reject_reason(p, contiguous ? Hs8Addr::Contig : Hs8Addr::Paged);
}

// Conditions of the specialised kernels (gfx938, V32 h64 instantiation, static topk 2048 index row).
inline const char* specialised_reject_reason(const SparseAttnDecodeParams& p, bool is_gfx938, Hs8Addr* addr) {
    if (!is_gfx938) return "device is not gfx938";
    if (p.model_type != ModelType::V32) return "not V32";
    if (p.h_q != 64) return "h_q != 64";
    if (p.topk != 2048) return "topk != 2048";
    if (p.topk_length) return "topk_length";
    if (p.attn_sink) return "attn_sink";
    if (p.extra_kv) return "extra_kv";
    return select_kv_addr(p, addr);
}

inline int legacy_split(int b, int s_q, int h_q) {
    const int head_groups = h_q > 64 ? (h_q + 63) / 64 : 1;
    const int target_ctas = h_q <= 16 ? 128 : 32;
    const int64_t work = std::max<int64_t>(int64_t(b) * s_q * head_groups, 1);
    return static_cast<int>(std::max<int64_t>(target_ctas / work, 1));
}

// ---- Auto policy (V32, h_q 64, topk 2048, no topk_length / attn_sink). n = b * s_q. ----
// Measured on gfx938 with 64 CUs (P4c dense sweep, results/p4/sweep_P4c_dense: full calls of every
// kernel at every split without empty partitions, n = 1..256, three processes; the derivation is in
// table.md there). The lookup holds for n <= kTableMaxN on that CU count; everything else uses the
// rules below, fitted on the same data. The rules use the CU count of q's device.
inline bool table_applies(const SparseAttnDecodeParams& p) {
    return p.model_type == ModelType::V32 && p.h_q == 64 && p.topk == 2048 && !p.topk_length && !p.attn_sink;
}

struct TableEntry {
    FixedKernel kernel;
    int split;
};

constexpr int kTableCus = 64;
constexpr int kTableMaxN = 40;
// Best kernel and split when the specialised kernels can run (index n).
constexpr TableEntry kAutoTable[kTableMaxN + 1] = {
    {FixedKernel::Generic, 1},  // n = 0, unused
    {FixedKernel::Generic, 16},  // n = 1
    {FixedKernel::Generic, 8},  // n = 2
    {FixedKernel::Gpf, 5},  // n = 3
    {FixedKernel::Generic, 8},  // n = 4
    {FixedKernel::Hs8, 6},  // n = 5
    {FixedKernel::Hs8, 5},  // n = 6
    {FixedKernel::Hs8, 4},  // n = 7
    {FixedKernel::Hs8, 4},  // n = 8
    {FixedKernel::Hs8, 3},  // n = 9
    {FixedKernel::Hs8, 3},  // n = 10
    {FixedKernel::Hs8, 2},  // n = 11
    {FixedKernel::Hs8, 2},  // n = 12
    {FixedKernel::Hs8, 2},  // n = 13
    {FixedKernel::Hs8, 2},  // n = 14
    {FixedKernel::Hs8, 2},  // n = 15
    {FixedKernel::Hs8, 2},  // n = 16
    {FixedKernel::Hs8, 3},  // n = 17
    {FixedKernel::Hs8, 3},  // n = 18
    {FixedKernel::Hs8, 3},  // n = 19
    {FixedKernel::Hs8, 3},  // n = 20
    {FixedKernel::Hs8, 3},  // n = 21
    {FixedKernel::Hs8, 1},  // n = 22
    {FixedKernel::Hs8, 1},  // n = 23
    {FixedKernel::Hs8, 1},  // n = 24
    {FixedKernel::Hs8, 1},  // n = 25
    {FixedKernel::Hs8, 1},  // n = 26
    {FixedKernel::Hs8, 1},  // n = 27
    {FixedKernel::Hs8, 1},  // n = 28
    {FixedKernel::Hs8, 1},  // n = 29
    {FixedKernel::Hs8, 1},  // n = 30
    {FixedKernel::Hs8, 1},  // n = 31
    {FixedKernel::Hs8, 1},  // n = 32
    {FixedKernel::Generic, 3},  // n = 33
    {FixedKernel::Generic, 2},  // n = 34
    {FixedKernel::Generic, 2},  // n = 35
    {FixedKernel::Generic, 2},  // n = 36
    {FixedKernel::Generic, 2},  // n = 37
    {FixedKernel::Generic, 2},  // n = 38
    {FixedKernel::Generic, 2},  // n = 39
    {FixedKernel::Generic, 2},  // n = 40
};
// Best split of the generic kernel (specialised kernels refused, or generic forced), index n;
// rows of 11: n = 0..10, 11..21, 22..32, 33..40.
constexpr int kGenericSplit[kTableMaxN + 1] = {
    1, 16, 8, 5, 8, 6, 5, 4, 4, 3, 3,
    4, 4, 2, 2, 2, 2, 3, 3, 3, 3, 3,
    2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1,
    3, 2, 2, 2, 2, 2, 2, 2,
};

// Rule constants, in tiles of 64 tokens: the fixed cost of a CTA (prologue, Q load, partial
// write-back) next to its per-tile cost. A generic CTA alone on a CU (a last wave of at most one
// CTA per CU) costs kGenericAloneEighths / 8 of one sharing the CU with a second CTA.
constexpr int kPhiHs8 = 8;
constexpr int kPhiGpf = 8;
constexpr int kPhiGeneric = 7;
constexpr int kGenericAloneEighths = 6;
// hs8 needs this many tiles per partition for its next-tile prefetch to beat generic.
constexpr int kHs8MinTiles = 8;

inline int64_t ceil_div64(int64_t a, int64_t b) { return (a + b - 1) / b; }

// s is regularised if it is the smallest split with partition size ceil(total / s): no empty partition.
inline bool regularised_split(int s, int total_blocks) {
    return ceil_div64(total_blocks, ceil_div64(total_blocks, s)) == s;
}

// Kernels at one CTA per CU (hs8: 2 CTAs per (b, s_q, split), gpf: 4): the regularised split with
// the fewest units = waves * (tiles per partition + phi), ties to the smaller split.
inline int one_per_cu_rule_split(int64_t ctas_per_split, int num_sms, int total_blocks, int phi) {
    int best_split = 1;
    int64_t best_units = INT64_MAX;
    for (int s = 1; s <= total_blocks; ++s) {
        if (!regularised_split(s, total_blocks)) continue;
        const int64_t units = ceil_div64(ctas_per_split * s, num_sms) * (ceil_div64(total_blocks, s) + phi);
        if (units < best_units) {
            best_units = units;
            best_split = s;
        }
    }
    return best_split;
}

// Generic: one CTA per head tile, two CTAs per CU. Defaults preserve V32 h64;
// MODEL1 supplies its head tiles and measured fixed cost separately.
inline int generic_rule_split(int64_t n, int num_sms, int total_blocks,
                              int head_tiles = 4, int phi = kPhiGeneric) {
    int best_split = 1;
    int64_t best_units = INT64_MAX;
    for (int s = 1; s <= total_blocks; ++s) {
        if (!regularised_split(s, total_blocks)) continue;
        const int64_t ctas = head_tiles * n * s, slots = 2 * int64_t(num_sms);
        const int64_t rem = ctas % slots;
        const int64_t eighths = ctas / slots * 8 + (rem == 0 ? 0 : rem <= num_sms ? kGenericAloneEighths : 8);
        const int64_t units = eighths * (ceil_div64(total_blocks, s) + phi);
        if (units < best_units) {
            best_units = units;
            best_split = s;
        }
    }
    return best_split;
}

// hs8 against generic at a given effective split (a forced or legacy split with the kernel left to
// auto, or a rule split). hs8 runs 2 * n * split CTAs at one per CU against generic's 4 * n * split
// at two per CU: it wins with enough tiles per partition when its CTAs cover more than half of the
// CUs and its last wave is empty or more than half full; with the whole topk in one partition it
// wins or ties at any wave count. Elsewhere generic is faster or equal.
inline bool hs8_beats_generic(int64_t n, int split, int total_blocks, int num_sms) {
    const int64_t tiles = ceil_div64(total_blocks, split);
    if (tiles < kHs8MinTiles) return false;
    const int64_t ctas = 2 * n * split;
    if (2 * ctas <= num_sms) return false;
    if (split == 1) return true;
    const int64_t tail = ctas % num_sms;
    return tail == 0 || 2 * tail > num_sms;
}

inline bool table_covers(int64_t n, int num_sms) { return num_sms == kTableCus && n >= 1 && n <= kTableMaxN; }

// Split of a forced kernel when the split is not forced. *mode: "table" or "rule".
inline int auto_split_for(FixedKernel k, int64_t n, int num_sms, int total_blocks, const char** mode) {
    if (k == FixedKernel::Generic && table_covers(n, num_sms)) {
        *mode = "table";
        return kGenericSplit[n];
    }
    *mode = "rule";
    switch (k) {
    case FixedKernel::Hs8: return one_per_cu_rule_split(2 * n, num_sms, total_blocks, kPhiHs8);
    case FixedKernel::Gpf: return one_per_cu_rule_split(4 * n, num_sms, total_blocks, kPhiGpf);
    case FixedKernel::Generic: break;
    }
    return generic_rule_split(n, num_sms, total_blocks);
}

// Kernel and split when neither is forced.
inline void auto_choice(int64_t n, int num_sms, int total_blocks, bool specialised_ok, FixedKernel* k, int* split,
                        const char** mode) {
    if (specialised_ok && table_covers(n, num_sms)) {
        *mode = "table";
        *k = kAutoTable[n].kernel;
        *split = kAutoTable[n].split;
        return;
    }
    if (specialised_ok) {
        const int s = one_per_cu_rule_split(2 * n, num_sms, total_blocks, kPhiHs8);
        if (hs8_beats_generic(n, s, total_blocks, num_sms)) {
            *mode = "rule";
            *k = FixedKernel::Hs8;
            *split = s;
            return;
        }
    }
    *k = FixedKernel::Generic;
    *split = auto_split_for(FixedKernel::Generic, n, num_sms, total_blocks, mode);
}

struct FixedChoice {
    FixedKernel kernel;
    Hs8Addr addr;
    int requested_split;
    const char* split_mode;   // forced / legacy / table / rule
    const char* kernel_mode;  // forced / auto
    const char* reason;       // why the specialised kernel was not used (nullptr if it was)
};

inline KernelRequest parse_kernel_request(const char** name) {
    const char* value = std::getenv("FLASH_MLA_FP8_KERNEL");
    *name = value ? value : "auto";
    if (value == nullptr || std::strcmp(value, "auto") == 0) return KernelRequest::Auto;
    if (std::strcmp(value, "generic") == 0) return KernelRequest::Generic;
    if (std::strcmp(value, "hs8") == 0) return KernelRequest::Hs8;
    if (std::strcmp(value, "gpf") == 0) return KernelRequest::Gpf;
    return KernelRequest::Invalid;
}

// Returns false with *error set when the request is invalid or a forced kernel cannot run.
// forced_split <= 0 means FLASH_MLA_FP8_FIXED_SPLITS is unset. num_sms: CU count of q's device.
inline bool choose_fixed_split(const SparseAttnDecodeParams& p, bool is_gfx938, int num_sms, int forced_split,
                               bool legacy_policy, int total_blocks, FixedChoice* c, const char** error) {
    const char* req_name = nullptr;
    const KernelRequest req = parse_kernel_request(&req_name);
    if (req == KernelRequest::Invalid) {
        *error = "FLASH_MLA_FP8_KERNEL must be auto, generic, hs8 or gpf";
        return false;
    }
    c->addr = Hs8Addr::Fold42640;
    const char* spec_reason = specialised_reject_reason(p, is_gfx938, &c->addr);
    const bool spec_ok = spec_reason == nullptr;
    if ((req == KernelRequest::Hs8 || req == KernelRequest::Gpf) && !spec_ok) {
        *error = spec_reason;
        return false;
    }
    num_sms = std::max(num_sms, 1);
    total_blocks = std::max(total_blocks, 1);
    // n is clamped so the rules' CTA and unit products stay far inside int64 (they pick split 1 long before).
    const int64_t n = std::min<int64_t>(std::max<int64_t>(int64_t(p.b) * p.s_q, 1), int64_t(1) << 40);
    const bool use_table = table_applies(p);
    const FixedKernel forced_kernel = req == KernelRequest::Hs8 ? FixedKernel::Hs8
        : req == KernelRequest::Gpf ? FixedKernel::Gpf : FixedKernel::Generic;
    bool kernel_done = false;

    if (forced_split > 0) {
        c->requested_split = forced_split;
        c->split_mode = "forced";
    } else if (legacy_policy || !use_table) {
        c->requested_split = legacy_split(p.b, p.s_q, p.h_q);
        c->split_mode = "legacy";
    } else if (req == KernelRequest::Auto) {
        auto_choice(n, num_sms, total_blocks, spec_ok, &c->kernel, &c->requested_split, &c->split_mode);
        kernel_done = true;
    } else {
        c->requested_split = auto_split_for(forced_kernel, n, num_sms, total_blocks, &c->split_mode);
    }
    if (req != KernelRequest::Auto) {
        c->kernel = forced_kernel;
        c->kernel_mode = "forced";
        c->reason = c->kernel == FixedKernel::Generic ? "requested" : nullptr;
        return true;
    }
    if (!kernel_done) {
        // Forced or legacy split: the kernel follows the effective split.
        const int eff = std::max(1, std::min(c->requested_split, total_blocks));
        c->kernel = use_table && spec_ok && hs8_beats_generic(n, eff, total_blocks, num_sms)
            ? FixedKernel::Hs8 : FixedKernel::Generic;
    }
    c->kernel_mode = "auto";
    c->reason = !spec_ok ? spec_reason : c->kernel != FixedKernel::Generic ? nullptr : "generic faster at this split";
    return true;
}

}  // namespace gfx93::decode::sparse_fp8
