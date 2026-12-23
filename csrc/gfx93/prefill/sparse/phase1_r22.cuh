// R25: tile16 column-wave PV, private gfx938 D576 fixed2048 generic prefill.
#pragma once
#if defined(__gfx938__)
typedef __bf16 phase1_bf16x8_t __attribute__((ext_vector_type(8)));
typedef char R22LdsChar __attribute__((address_space(3)));
typedef int R22LdsInt __attribute__((address_space(3)));
typedef phase1_bf16x8_t R22LdsBf16x8 __attribute__((address_space(3)));
typedef phase1_bf16x4_t R25LdsBf16x4 __attribute__((address_space(3)));
typedef float R25LdsFloat __attribute__((address_space(3)));
typedef float R27Float4 __attribute__((ext_vector_type(4)));
typedef R27Float4 R27LdsFloat4 __attribute__((address_space(3)));

// Resident 16-token tile pipeline (gfx938, d576): a tile is fetched as 9 chunk pairs (2 x 32 cols = 128 B per row)
// so that one LDS-direct load covers 8 rows x 128 B. A pair slot is 2 KB: [row half 0..1][chunk 0..1][8 rows x 64 B],
// i.e. each 16x32 chunk tile of the old K layout is split into two 512 B half tiles (rows 0-7, rows 8-15)
// whose bank alignment is unchanged. The same resident tile feeds QK (K cols 0..575) and PV (V = cols 0..511).
// One 32-col K chunk of the resident 16-token tile (byte offset IMM from k_ptr) against the Q fragment.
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

// R25: one V32 fragment is reused for all four head groups in this wave.
template<int IMM, int SLAB>
__forceinline__ __device__ void r25_pv_slab(
    const phase1_bf16x4_t& p0, const phase1_bf16x4_t& p1,
    const phase1_bf16x4_t& p2, const phase1_bf16x4_t& p3,
    int v_addr, v4f* acc_o)
{
    union Bf16_storage {
        phase1_bf16x8_t data_128;
        phase1_bf16x4_t data_64[2];
    };
    Bf16_storage v_reg;
    v_reg.data_128 = __builtin_amdgcn_ds_read_m32x16f16_alt(
        (__attribute__((address_space(3))) __fp16*)(v_addr), IMM);
#if defined(__gfx938__) && __has_builtin(__builtin_hcu_mmac_f32_16x16x16_bf16_lit_lts)
    #define R25_PV_HEAD(H) \
        acc_o[(H) * 8 + SLAB * 2] = __builtin_hcu_mmac_f32_16x16x16_bf16_lit_lts( \
            p##H, v_reg.data_64[0], acc_o[(H) * 8 + SLAB * 2], true, false); \
        acc_o[(H) * 8 + SLAB * 2 + 1] = __builtin_hcu_mmac_f32_16x16x16_bf16_lit_lts( \
            p##H, v_reg.data_64[1], acc_o[(H) * 8 + SLAB * 2 + 1], true, false);
#else
    #define R25_PV_HEAD(H) \
        acc_o[(H) * 8 + SLAB * 2] = __builtin_amdgcn_mmac_f32_16x16x16bf16( \
            p##H, v_reg.data_64[0], acc_o[(H) * 8 + SLAB * 2]); \
        acc_o[(H) * 8 + SLAB * 2 + 1] = __builtin_amdgcn_mmac_f32_16x16x16bf16( \
            p##H, v_reg.data_64[1], acc_o[(H) * 8 + SLAB * 2 + 1]);
#endif
    R25_PV_HEAD(0)
    R25_PV_HEAD(1)
    R25_PV_HEAD(2)
    R25_PV_HEAD(3)
    #undef R25_PV_HEAD
}

// Same paired FP32 multiplication as R13, scoped to one32-value head group.
__forceinline__ __device__ void r25_multiply_o32(v4f* acc_o, float scale)
{
#if __has_builtin(__builtin_hcu_pk_mul_f32)
    const flash::r13::Float2 factor = {scale, scale};
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const flash::r13::Float2 xy = {acc_o[i].x, acc_o[i].y};
        const flash::r13::Float2 zw = {acc_o[i].z, acc_o[i].w};
        const flash::r13::Float2 result_xy = __builtin_hcu_pk_mul_f32(xy, factor);
        const flash::r13::Float2 result_zw = __builtin_hcu_pk_mul_f32(zw, factor);
        acc_o[i].x = result_xy.x;
        acc_o[i].y = result_xy.y;
        acc_o[i].z = result_zw.x;
        acc_o[i].w = result_zw.y;
    }
#else
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        acc_o[i].x *= scale;
        acc_o[i].y *= scale;
        acc_o[i].z *= scale;
        acc_o[i].w *= scale;
    }
#endif
}

template<int D_QK, bool HAVE_TOPK_LENGTH, bool IS_TOPK_2048,
         bool USE_ATTN_SINK, bool CACHE_INDICES_IN_LDS>
__device__ __forceinline__ void r22_prefill_devfunc(const SparseAttnFwdParams& params) {
    using Base = KernelTemplate_B_H_64<D_QK, HAVE_TOPK_LENGTH, IS_TOPK_2048,
                                     USE_ATTN_SINK, CACHE_INDICES_IN_LDS>;
    using Element = typename Base::Element;
    using index_t = typename Base::index_t;
    static constexpr int B_H = Base::B_H, B_TOPK = Base::B_TOPK, D_V = Base::D_V;
    static constexpr bool SPLIT_KV = false, DECODE_C_LOAD = false;
    static_assert(D_QK == 576, "R22 requires D576 prefill");
    static_assert(IS_TOPK_2048, "R22e requires the static TopK2048 specialization");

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
    // R25: dynamic20KiB unchanged; P replaces the former2KiB index ring.
    R25LdsBf16x4* const r25_p = (R25LdsBf16x4*)(reinterpret_cast<size_t>(smem) + 18432);
    __shared__ float r25_row_scale[16][4] __attribute__((aligned(16)));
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
    // R18: the original empty-prefill contract is O=+0, LSE=+inf, max=-inf.
    // This condition is uniform across the whole CTA. No Q/K/indices loads or
    // barriers have been issued yet; sink values do not change empty output.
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

    Bf16_storage q_reg[18];
    static constexpr int kQkChunks = D_QK / 32;
    for (int i = 0; i < kQkChunks; i++)
    {
        constexpr int elements_per_thread = 8;
        int row = lane_idx % 16;
        int col = lane_idx / 16;
        int row_offset = row + warp_idx * 16;
        int col_offset = col * 8;
        int offset_v = col_offset * 2 + i * 32 * 2;
        q_reg[i].data_128 = __builtin_amdgcn_buffer_load_dwordx4(global_addr_q, row_offset, offset_v, false, false);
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
    // ---------------------------------------------------------------------------------------------
    // Resident 16-token tile pipeline (kPairPipe). Ring = 9 pair slots of 2 KB (slot (8 - P) holds K pair P = chunks
    // 2P, 2P+1), followed by2KiB of BF16 P; indices stay in registers.
    //   QK of tile t reads pairs 8..0 in chunk order 17..0; PV reads pairs 7..0 (V cols 0..511) from the same slots.
    //   Tile t+1's pair P is loaded into slot (8 - P) as soon as tile t's last read of that slot is behind a barrier:
    //   pair 8 after the 5th QK step, R26 pairs 7..4 / 3..0 after the 1st..2nd PV group.
    //   Loads of one tile are issued by two waves per pair half (class 0: even P, class 1: odd P; h = warp & 1 selects
    //   rows 8h..8h+7), always as 8 rows x 128 B per instruction (lanes 0-31: chunk 2P, lanes 32-63: chunk 2P+1).
    // ---------------------------------------------------------------------------------------------
    typedef uint32_t pp_u32x2_t __attribute__((ext_vector_type(2)));
    const int pp_lane32 = lane_idx % 32;
    // global byte offset inside the row: chunk-in-pair * 64 + swizzled 16 B piece
    const int pp_voff = (lane_idx / 32) * 64 + (((pp_lane32 / 8) ^ (lane_idx % 4)) & 3) * 16;
    // LDS read lane offsets (bytes): K reads 16 rows x 4 pieces, V reads through the K swizzle
    const int pp_k_lane = ((lane_idx % 16) / 8) * 1024 + ((lane_idx % 16) % 8) * 64 +
                          ((((lane_idx % 16) / 2) ^ (lane_idx / 16)) & 3) * 16;
    const int pp_v_lane = 16 * (lane_idx ^ ((lane_idx >> 3) & 3)) + (lane_idx >= 32 ? 512 : 0);
    const int pp_eff_len = HAVE_TOPK_LENGTH ? topk_length : params.topk;
    // Every wave independently loads the current 16 logical indices. Only the
    // first sixteen lanes read global memory; every shuffle source is one of them.
    // No index LDS is used. The final2KiB of the launch allocation holds P.
    auto pp_load_indices = [&] (const int tile, unsigned& valid_mask) -> int {
        const int slot = tile * 16 + lane_idx;
        int raw = -1;
        if (lane_idx < 16 && slot < pp_eff_len && slot < params.topk) {
            raw = __ldg(gIndices + slot);
        }
        const bool valid = lane_idx < 16 && raw >= 0 && raw < params.s_kv;
        valid_mask = static_cast<unsigned>(__ballot(valid)) & 0xffffu;
        const int safe_row = valid ? raw : params.s_kv;
        return __shfl(safe_row, (warp_idx & 1) * 8 + (lane_idx & 31) / 4, 64);
    };

    auto pp_issue = [&] (auto pair_c, const pp_u32x2_t io) {
        constexpr int pair = decltype(pair_c)::value;
        if ((warp_idx >> 1) == ((8 - pair) & 1)) {
            int lds_addr = static_cast<int>(reinterpret_cast<size_t>(smem)) + (8 - pair) * 2048 + (warp_idx & 1) * 1024;
            lds_addr = __builtin_amdgcn_readfirstlane(lds_addr);
            const int offset_s = pair * 128;
            __builtin_amdgcn_sched_barrier(0);
            asm volatile(
                "s_mov_b32 m0, %1 \n\t"
                "s_nop 0 \n\t"
                "buffer_load_dwordx4 %0, %2, %3 , idxen offen  offset:0, lds \n" ::"v"(io),
                "s"(lds_addr), "s"(global_addr_k), "s"(offset_s)
            : "m0", "memory");
            __builtin_amdgcn_sched_barrier(0);
        }
    };

    auto run_tiles = [&] () {
        const int num_tiles = (pp_eff_len + 15) / 16;
        if (num_tiles <= 0) {
            return;
        }
        const R22LdsChar* const smem_c = (const R22LdsChar*)reinterpret_cast<size_t>(smem);
        const int smem_i = static_cast<int>(reinterpret_cast<size_t>(smem));
        // Prologue: publish no index LDS; retain the original initial CTA fence.
        pp_u32x2_t io;
        io[1] = pp_voff;
        unsigned current_valid_mask = 0;
        io[0] = pp_load_indices(0, current_valid_mask);
        asm volatile("s_waitcnt vmcnt(0) \n\t s_barrier\n\t" ::: "memory");
        pp_issue(std::integral_constant<int, 8>{}, io);
        pp_issue(std::integral_constant<int, 7>{}, io);
        pp_issue(std::integral_constant<int, 6>{}, io);
        pp_issue(std::integral_constant<int, 5>{}, io);
        pp_issue(std::integral_constant<int, 4>{}, io);
        pp_issue(std::integral_constant<int, 3>{}, io);
        pp_issue(std::integral_constant<int, 2>{}, io);
        pp_issue(std::integral_constant<int, 1>{}, io);
        pp_issue(std::integral_constant<int, 0>{}, io);

        for (int t = 0; t < num_tiles; ++t) {
            const bool has_next = (t + 1) < num_tiles;
            v4f accs;
            accs.x = 0.0f;
            accs.y = 0.0f;
            accs.z = 0.0f;
            accs.w = 0.0f;

            // pairs 8..4 of tile t must have landed (the last two loads of this wave, pairs 3..0, may be in flight)
            __builtin_amdgcn_sched_barrier(0);
            asm volatile("s_waitcnt vmcnt(2) \n\t s_barrier\n\t" ::: "memory");
            __builtin_amdgcn_sched_barrier(0);

            const R22LdsChar* const k_ptr = smem_c + pp_k_lane;
            #define PP_QK(P) \
                r22_qk_tile_chunk<(8 - (P)) * 2048 + 512>(q_reg[2 * (P) + 1].data_128, k_ptr, accs); \
                r22_qk_tile_chunk<(8 - (P)) * 2048>(q_reg[2 * (P)].data_128, k_ptr, accs);
            PP_QK(8)
            PP_QK(7)
            PP_QK(6)
            PP_QK(5)
            PP_QK(4)
            // pairs 3..0 landed; slot 0 (pair 8) has been read by every wave: refill it for tile t + 1
            __builtin_amdgcn_sched_barrier(0);
            asm volatile("s_waitcnt vmcnt(0) \n\t s_barrier\n\t" ::: "memory");
            __builtin_amdgcn_sched_barrier(0);
            unsigned next_valid_mask = 0;
            if (has_next) {
                io[0] = pp_load_indices(t + 1, next_valid_mask);
                // Extra index VMEM must finish before the future K FIFO starts.
                // Compiler-visible load/ballot/shuffle dependencies also protect io.
                asm volatile("s_waitcnt vmcnt(0) \n\t" ::: "memory");
                pp_issue(std::integral_constant<int, 8>{}, io);
            }
            PP_QK(3)
            PP_QK(2)
            PP_QK(1)
            PP_QK(0)
            #undef PP_QK

            // ---- online softmax on this tile's 16 scores (4 per lane: tokens (lane / 16) * 4 + i) ----
            const unsigned valid_bits = current_valid_mask >> ((lane_idx >> 4) * 4);
            Tensor scores = make_tensor<float>(Shape<_1, _4>{});
            scores(0, 0) = (valid_bits & 1u) ? accs.x : -INFINITY;
            scores(0, 1) = (valid_bits & 2u) ? accs.y : -INFINITY;
            scores(0, 2) = (valid_bits & 4u) ? accs.z : -INFINITY;
            scores(0, 3) = (valid_bits & 8u) ? accs.w : -INFINITY;
            float r25_tile_alpha = 1.0f;
            if (t == 0) {
                flash::template reduce_max</*zero_init=*/true>(scores, softmax.row_max);
                flash::scale_apply_exp2(scores, softmax.row_max, params.sm_scale_div_log2);
                flash::reduce_sum</*zero_init=*/true>(scores, softmax.row_sum);
            } else {
                const float max_prev = softmax.row_max(0);
                flash::template reduce_max</*zero_init=*/false>(scores, softmax.row_max);
                const float max_cur = softmax.row_max(0) == -INFINITY ? 0.0f : softmax.row_max(0);
                r25_tile_alpha = __builtin_amdgcn_exp2f((max_prev - max_cur) * params.sm_scale_div_log2);
                softmax.row_sum(0) *= r25_tile_alpha;
                flash::scale_apply_exp2(scores, softmax.row_max, params.sm_scale_div_log2);
                flash::reduce_sum</*zero_init=*/false>(scores, softmax.row_sum);
            }
            Bf16_storage_x4 p;
            p.data_32[0] = __builtin_hcu_cvt_pk_bf16_f32(0, scores(0, 0), 0, scores(0, 1), 0);
            p.data_32[1] = __builtin_hcu_cvt_pk_bf16_f32(0, scores(0, 2), 0, scores(0, 3), 0);

            // R25 P is 64heads x16tokens BF16; former index LDS is unused.
            r25_p[warp_idx * 64 + lane_idx] = p.data_64;
            if (lane_idx < 16) {
                r25_row_scale[lane_idx][warp_idx] = r25_tile_alpha;
            }
            // Publish compiler-visible DS stores without draining future pair8.
            __builtin_amdgcn_sched_barrier(0);
            asm volatile("s_waitcnt lgkmcnt(0) \n\t s_barrier\n\t" ::: "memory");
            __builtin_amdgcn_sched_barrier(0);
            if (t != 0) {
                const R27LdsFloat4* const r27_alpha_ptr = reinterpret_cast<const R27LdsFloat4*>(
                    reinterpret_cast<size_t>(r25_row_scale) + (lane_idx % 16) * 16);
                const R27Float4 r27_alpha = *r27_alpha_ptr;
                #pragma unroll
                for (int h = 0; h < 4; ++h) {
                    const float alpha = r27_alpha[h];
                    // Same16-head wave predicate as the original QK owner h.
                    if (__any(alpha != 1.0f)) {
                        r25_multiply_o32(acco_f32 + h * 8, alpha);
                    }
                }
            }
            const phase1_bf16x4_t r25_p0 = r25_p[0 * 64 + lane_idx];
            const phase1_bf16x4_t r25_p1 = r25_p[1 * 64 + lane_idx];
            const phase1_bf16x4_t r25_p2 = r25_p[2 * 64 + lane_idx];
            const phase1_bf16x4_t r25_p3 = r25_p[3 * 64 + lane_idx];

            // Nonnegative base plus immediate equals the original resident
            // address for chunk4*SLAB+warp: pair2*SLAB+warp/2, half warp%2.
            const int v_addr = smem_i + pp_v_lane +
                (1 - (warp_idx >> 1)) * 2048 + (warp_idx & 1) * 512;
            #define R25_PV_SLAB(S) \
                r25_pv_slab<(7 - 2 * (S)) * 2048, (S)>( \
                    r25_p0, r25_p1, r25_p2, r25_p3, v_addr, acco_f32);
            // R26: release two slabs together; keep each wave's refill FIFO.
            #define PP_FREE4(PA, PB, PC, PD) \
                __builtin_amdgcn_sched_barrier(0); \
                asm volatile("s_barrier\n\t" ::: "memory"); \
                __builtin_amdgcn_sched_barrier(0); \
                if (has_next) { \
                    pp_issue(std::integral_constant<int, (PA)>{}, io); \
                    pp_issue(std::integral_constant<int, (PB)>{}, io); \
                    pp_issue(std::integral_constant<int, (PC)>{}, io); \
                    pp_issue(std::integral_constant<int, (PD)>{}, io); \
                }
            R25_PV_SLAB(3)
            R25_PV_SLAB(2)
            PP_FREE4(7, 6, 5, 4)
            R25_PV_SLAB(1)
            R25_PV_SLAB(0)
            PP_FREE4(3, 2, 1, 0)
            #undef R25_PV_SLAB
            #undef PP_FREE4
            current_valid_mask = next_valid_mask;
        }
    };


    run_tiles();

    // QK owners retain the original row state. PV owners contain four head
    // groups, so exchange inv_sum and sink separately instead of normalizing
    // all128 O elements with this wave's own QK-head factor.
    flash::SumOp<float> r25_sum_op;
    flash::quad_allreduce_(softmax.row_sum, softmax.row_sum, r25_sum_op);
    const float sum = softmax.row_sum(0);
    const float inv_sum = (sum == 0.f || sum != sum) ? 1.f : 1.f / sum;
    const float lse = (sum == 0.f || sum != sum) ? INFINITY :
        softmax.row_max(0) * params.sm_scale + __logf(sum);

    float attn_sink_o_scale = 1.0f;
    if constexpr (USE_ATTN_SINK) {
        float rAttn_sink = __ldg((float*)params.attn_sink + bidh * kBlockM + lane_idx % 16 + warp_idx * 16);
        if (flash::is_positive_infinity(rAttn_sink)) {
            attn_sink_o_scale = 0.0f;
        } else if (!flash::is_positive_infinity(lse)) {
            // Stable sigmoid(LSE - sink): never exponentiate a positive value.
            float sink_delta = (lse - rAttn_sink) * CUDART_L2E_F;
            float sink_exp_neg_abs = __builtin_amdgcn_exp2f(-fabsf(sink_delta));
            attn_sink_o_scale = (sink_delta >= 0.0f ? 1.0f : sink_exp_neg_abs)
                / (1.0f + sink_exp_neg_abs);
        }
    }
    // Final slab's CTA release precedes this alias of dead P storage.
    R25LdsFloat* const r25_final_sink = reinterpret_cast<R25LdsFloat*>(r25_p);
    if (lane_idx < 16) {
        const int head = warp_idx * 16 + lane_idx;
        r25_row_scale[lane_idx][warp_idx] = inv_sum;
        if constexpr (USE_ATTN_SINK) r25_final_sink[head] = attn_sink_o_scale;
        const index_t stat_offset = s_q_idx * static_cast<index_t>(params.h_q) +
                                    bidh * kBlockM + head;
        reinterpret_cast<float*>(params.lse)[stat_offset] = lse;
        reinterpret_cast<float*>(params.max_logits)[stat_offset] =
            HAVE_TOPK_LENGTH && topk_length == 0 ? -INFINITY : softmax.row_max(0) * params.sm_scale;
    }
    __builtin_amdgcn_sched_barrier(0);
    asm volatile("s_waitcnt lgkmcnt(0) \n\t s_barrier\n\t" ::: "memory");
    __builtin_amdgcn_sched_barrier(0);
    const R27LdsFloat4* const r27_inv_ptr = reinterpret_cast<const R27LdsFloat4*>(
        reinterpret_cast<size_t>(r25_row_scale) + (lane_idx % 16) * 16);
    const R27Float4 r27_final_inv = *r27_inv_ptr;
    #pragma unroll
    for (int h = 0; h < 4; ++h) {
        const int head = h * 16 + lane_idx % 16;
        const float inv = r27_final_inv[h];
        r25_multiply_o32(acco_f32 + h * 8, inv);
        float sink = 1.0f;
        if constexpr (USE_ATTN_SINK) sink = r25_final_sink[head];
        auto maybe_apply_attn_sink = [&] (float value) -> float {
            if constexpr (USE_ATTN_SINK) return value * sink;
            else return value;
        };
        #pragma unroll
        for (int slab = 0; slab < 4; ++slab) {
            const index_t row = bidh * kBlockM + head;
            const index_t row_offset =
                s_q_idx * static_cast<index_t>(params.h_q * params.d_v) + row * params.d_v;
#if FLASH_MLA_USE_LIT_MMA_LAYOUT
            Bf16_storage res;
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                res.data_32[e] = __builtin_hcu_cvt_pk_bf16_f32(
                    0, maybe_apply_attn_sink(acco_f32[h * 8 + slab * 2][e]),
                    0, maybe_apply_attn_sink(acco_f32[h * 8 + slab * 2 + 1][e]), 0);
            }
            const int col = slab * 128 + warp_idx * 32 + (lane_idx / 16) * 8;
            *reinterpret_cast<__fp16x8_t*>(reinterpret_cast<Element*>(params.out) + row_offset + col) = res.data_128;
#else
            const int col = slab * 128 + warp_idx * 32 + (lane_idx / 16) * 2;
            using result_type = hytlass::Array<Element, 2>;
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                result_type res;
                Element e0, e1;
                e0.storage = float2bf16(maybe_apply_attn_sink(acco_f32[h * 8 + slab * 2][e]));
                e1.storage = float2bf16(maybe_apply_attn_sink(acco_f32[h * 8 + slab * 2 + 1][e]));
                res[0] = e0;
                res[1] = e1;
                *reinterpret_cast<result_type*>(reinterpret_cast<Element*>(params.out) + row_offset + col + e * 8) = res;
            }
#endif
        }
    }

}


#endif // __gfx938__
