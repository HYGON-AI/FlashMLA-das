#pragma once
#include "mls_resident512_kernel.h"
namespace flash::mls512_detail {
// Keep MLS's 16-head wave ownership; share one resident K/V tile between GEMMs.
template<int Splits, bool BufferQ, bool Interleaved = false,
         bool HasExtra = false, bool LinearKV = true>
__global__ void __launch_bounds__(256, 1)
mls_resident512_split_kernel(const Flash_fwd_mla_params_dsa params, const MlsPageDivisors page_divisors,float* partial_stats) {
#if defined(__gfx938__)
    constexpr int Group = Interleaved ? 4 : 1;
    using E = BFloat16;
    constexpr bool Power2Pages=false;
    const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x / 64);
    const int lane = threadIdx.x % 64;
    const int64_t query = blockIdx.x;
    const int64_t batch = blockIdx.z;

    const int partition=blockIdx.y;
    const int64_t row_count=int64_t(params.b)*(params.seqlen_q/64);
    const int64_t row=batch*(params.seqlen_q/64)+query;
    auto partial_output=static_cast<float*>(params.o_ptr)+((partition/Group)*row_count+row)*32768*Group+(partition%Group)*4;
    auto partial_state=partial_stats+((partition/Group)*row_count+row)*128*Group+(partition%Group)*2;

    const bool paged = params.page_block_size > 0;
    const int length_row = paged ? static_cast<int>(batch) : static_cast<int>(query);
    const int main_length = params.topk_length
        ? max(0, min(params.topk_length[length_row], params.topk)) : params.topk;
    const int extra_length = HasExtra
        ? (params.extra_topk_length
            ? max(0, min(params.extra_topk_length[length_row], params.extra_topk)) : params.extra_topk) : 0;
    const int main_tiles = (main_length + 15) / 16;
    const int total_tiles=main_tiles+(extra_length+15)/16;
    const int partition_begin=int64_t(total_tiles)*partition/Splits;
    const int tile_count=int64_t(total_tiles)*(partition+1)/Splits;
    if(partition_begin==tile_count) {
        const int head=wave*16+lane%16;
        #pragma unroll
        for(int chunk=0;chunk<16;++chunk) {
            float* target=partial_output+(int64_t(head)*512+chunk*32+(lane/16)*8)*Group;
            *reinterpret_cast<vec4_fp32*>(target)=vec4_fp32{};
            *reinterpret_cast<vec4_fp32*>(target+Group*4)=vec4_fp32{};
        }
        if(lane<16) {partial_state[head*2*Group]=-INFINITY;partial_state[head*2*Group+1]=0;}
        return;
    }
    extern __shared__ E mls_smem[];
    const int shared_base = static_cast<int>(reinterpret_cast<size_t>(mls_smem));
    const E* q = static_cast<const E*>(params.q_ptr)
        + batch * params.q_batch_stride + query * params.q_token_stride
        + int64_t(wave * 16 + lane % 16) * params.q_head_stride;
    union_vec4_f16x2<E> q_reg[16];
    const uint64_t query_base = reinterpret_cast<uint64_t>(static_cast<const E*>(params.q_ptr)
        + batch * params.q_batch_stride + query * params.q_token_stride);
    const vec4_uint query_resource = {static_cast<uint32_t>(query_base),
        static_cast<uint32_t>(query_base >> 32)
            | ((static_cast<uint32_t>(params.q_head_stride) * 2u) << 16) | 0x40000000u,
        64, 0x00020000};
    const MlsU32x2 query_io = {static_cast<uint32_t>(wave * 16 + lane % 16),
        static_cast<uint32_t>((lane / 16) * 16)};
    auto load_query = [&](auto chunk_c) {
        constexpr int chunk = decltype(chunk_c)::value;
        // Large head strides use the original 64-bit global address calculation.
        if constexpr (!BufferQ) {
            return *reinterpret_cast<const union_vec4_f16x2<E>*>(q + chunk * 32 + (lane / 16) * 8);
        }
        union_vec4_f16x2<E> value;
        if constexpr (LinearKV) {
            const auto raw = __builtin_hcu_buffer_load_dwordx4(
                query_resource, query_io[0], query_io[1] + chunk * 64, 1, 1);
            value.f32 = __builtin_bit_cast(vec4_fp32, raw);
        } else {
        asm("buffer_load_dwordx4 %0,%1,%2,0,idxen offen offset:%3"
            : "=v"(value.f32) : "v"(query_io), "s"(query_resource), "n"(chunk * 64) : "memory");
        }
        return value;
    };
    vec4_uint descriptor;
    const int* main_indices = params.sparse_indices
        + batch * params.sparse_indices_batch_stride + query * params.sparse_indices_row_stride;
    const int* extra_indices = HasExtra ? params.extra_sparse_indices
        + batch * params.extra_sparse_indices_batch_stride + query * params.extra_sparse_indices_row_stride : nullptr;
    const int voffset = (lane / 32) * 64 + (((lane % 32 / 8) ^ (lane % 4)) & 3) * 16;
    const int k_lane = ((lane % 16) / 8) * 1024 + (lane % 8) * 64
        + ((((lane % 16) / 2) ^ (lane / 16)) & 3) * 16;
    const int v_lane = 16 * (lane ^ ((lane >> 3) & 3)) + (lane >= 32 ? 512 : 0);

    int spare_slot=16384;
    int top_k_lane=k_lane,top_v_lane=v_lane;
    uint32_t loaded_valid_mask = 0xffff;
    int cached_index_batch=0;
    using MlsLdsInt = int __attribute__((address_space(3)));
    auto index_smem = reinterpret_cast<MlsLdsInt*>(shared_base + (HasExtra && !LinearKV && Power2Pages ? 20 : 16) * 1024);
    bool index_pending = false;
    int index_batch_start = 0;
    uint64_t cached_index_valid_mask=0;
    int current_index_batch_slot=0;
    int current_scope_length=0;
    int current_scope_skv=0;
    int current_scope_page=0;
    int current_scope_row_stride=0;
    int current_scope_block_stride=0;
    int current_scope_block_rows=0;
    const auto main_page_div=page_divisors.main;
    const auto extra_page_div=page_divisors.extra;
    hytlass::FastDivmod current_page_div;
    auto power2_shift=[](int page) {
        return page>0 && (page&(page-1))==0 ? __ffs(page)-1 : -1;
    };
    const int main_page_shift=LinearKV ? -1 : power2_shift(params.page_block_size);
    const int extra_page_shift=LinearKV || !HasExtra ? -1 : power2_shift(params.extra_page_block_size);
    int current_scope_page_shift=-1;
    const int main_block_rows=LinearKV ? 0 : page_divisors.main_rows;
    const int extra_block_rows=LinearKV ? 0 : page_divisors.extra_rows;
    auto make_descriptor=[](const void* pointer,int stride,int skv,int page,int block_rows) {
        const uint64_t base=reinterpret_cast<uint64_t>(pointer);
        const int64_t records=page>0 && skv>0 ? int64_t(skv/page-1)*block_rows+page : skv;
        return vec4_uint{static_cast<uint32_t>(base),
            static_cast<uint32_t>(base>>32) | ((stride*2)<<16) | 0x40000000,
            static_cast<uint32_t>(records),0x00020000};
    };
    const vec4_uint main_descriptor=make_descriptor(params.k_ptr,params.k_row_stride,params.seqlen_k,LinearKV ? 0 : params.page_block_size,main_block_rows);
    const vec4_uint extra_descriptor=HasExtra ? make_descriptor(params.extra_k_ptr,params.extra_k_row_stride,params.extra_seqlen_k,LinearKV ? 0 : params.extra_page_block_size,extra_block_rows) : main_descriptor;
    auto fetch_indices = [&](int tile, auto scope_c) {
        constexpr int scope = decltype(scope_c)::value;
        const bool extra = HasExtra && (scope >= 0 ? scope == 1 : tile >= main_tiles);
        const int scope_tile = extra ? tile - main_tiles : tile;
        current_index_batch_slot=scope_tile&3;
        current_scope_length=extra ? extra_length : main_length;
        current_scope_skv=extra ? params.extra_seqlen_k : params.seqlen_k;
        current_scope_page=LinearKV ? 0 : (extra ? params.extra_page_block_size : params.page_block_size);
        current_scope_row_stride=extra ? params.extra_k_row_stride : params.k_row_stride;
        current_scope_block_stride=extra ? params.extra_k_batch_stride : params.k_batch_stride;
        descriptor=extra ? extra_descriptor : main_descriptor;
        current_scope_block_rows=extra ? extra_block_rows : main_block_rows;
        current_page_div=extra ? extra_page_div : main_page_div;
        current_scope_page_shift=extra ? extra_page_shift : main_page_shift;
        if((scope_tile&3)==0 || tile==partition_begin) {
            const int* indices = extra ? extra_indices : main_indices;
            index_pending = true;
            index_batch_start = (scope_tile & ~3) * 16;
            // The middle VMEM wait and CTA barrier publish this batch to all waves.
            if (wave == 0) {
                const uint64_t pointer = reinterpret_cast<uint64_t>(indices + index_batch_start);
                const vec4_uint resource = {static_cast<uint32_t>(pointer),
                    static_cast<uint32_t>(pointer >> 32), 256, 0x00020000};
                const int index_address = __builtin_amdgcn_readfirstlane(shared_base + (HasExtra && !LinearKV && Power2Pages ? 20 : 16) * 1024);
                const int index_offset = lane * 4;
                asm volatile("s_mov_b32 m0,%1\n\ts_nop 0\n\t"
                    "buffer_load_dword %0,%2,0,offen,lds\n"
                    :: "v"(index_offset), "s"(index_address), "s"(resource) : "m0", "memory");
            }
        }
        return cached_index_batch;
    };
    auto arrange_indices = [&](int value) {
        if constexpr(LinearKV) {
        if (index_pending) {
            cached_index_batch = index_smem[lane];
            if (index_batch_start + lane >= current_scope_length) cached_index_batch = -1;
            cached_index_valid_mask = static_cast<uint64_t>(__ballot(
                static_cast<uint32_t>(cached_index_batch) < static_cast<uint32_t>(current_scope_skv)));
            index_pending = false;
        }
        value = cached_index_batch;
        loaded_valid_mask=static_cast<uint32_t>(cached_index_valid_mask>>(current_index_batch_slot*16))&0xffffu;
        const int index_row = (wave & 1) * 8 + (lane & 31) / 4;
        const int index_slot = current_index_batch_slot * 16 + index_row;
        int index = index_smem[index_slot];
        if (!(loaded_valid_mask & (1u << index_row))) return -1;
        if (current_scope_page > 0 && current_scope_block_stride != current_scope_page*current_scope_row_stride) {
            int64_t block;
            int within;
            if constexpr(Power2Pages) {
                block=static_cast<uint32_t>(index)>>current_scope_page_shift;
                within=index&(current_scope_page-1);
            } else {
                int quotient;
                current_page_div.fast_divmod(quotient,within,index);
                block=quotient;
            }
            index=static_cast<int>(block*current_scope_block_rows+within);
        }
        return index;
        } else {
        if (index_pending) {
            cached_index_batch = index_smem[lane];
            if (index_batch_start + lane >= current_scope_length) cached_index_batch = -1;
            cached_index_valid_mask = static_cast<uint64_t>(__ballot(
                static_cast<uint32_t>(cached_index_batch) < static_cast<uint32_t>(current_scope_skv)));
            int index = cached_index_batch;
            if (static_cast<uint32_t>(index) < static_cast<uint32_t>(current_scope_skv)) {
        if (current_scope_page > 0 && current_scope_block_stride != current_scope_page*current_scope_row_stride) {
            int64_t block;
            int within;
            if constexpr(Power2Pages) {
                block=static_cast<uint32_t>(index)>>current_scope_page_shift;
                within=index&(current_scope_page-1);
            } else {
                int quotient;
                current_page_div.fast_divmod(quotient,within,index);
                block=quotient;
            }
            index=static_cast<int>(block*current_scope_block_rows+within);
        }
            }
            cached_index_batch = index;
            index_pending = false;
        }
        value = cached_index_batch;
        loaded_valid_mask=static_cast<uint32_t>(cached_index_valid_mask>>(current_index_batch_slot*16))&0xffffu;
        const int index_row = (wave & 1) * 8 + (lane & 31) / 4;
        const int index_slot = current_index_batch_slot * 16 + index_row;
        int index = __builtin_amdgcn_ds_bpermute(index_slot*4, cached_index_batch);
        if (!(loaded_valid_mask & (1u << index_row))) return -1;
        return index;
        }
    };
    auto load_indices = [&](int tile) {
        const int value = fetch_indices(tile, std::integral_constant<int, -1>{});
        __builtin_amdgcn_s_waitcnt(0x0f70);
        asm volatile("s_barrier\n" ::: "memory");
        return arrange_indices(value);
    };
    // Panel 7 starts at LDS offset 0; its source offset must not make M0 negative.
    auto issue = [&](auto pair_c, MlsU32x2 io) {
        constexpr int pair = decltype(pair_c)::value;
        if ((wave >> 1) == ((8 - pair) & 1)) {
            const int address = __builtin_amdgcn_readfirstlane(
                shared_base + (7 - pair) * 2048 + (wave & 1) * 1024 - ((((110u >> pair) & 1u) != 0) ? pair*128 : 0));
            const int column = pair * 128;
            __builtin_amdgcn_sched_barrier(0);
            if constexpr(((110u >> pair) & 1u) != 0) {
            asm volatile(
                "s_mov_b32 m0, %1\n\ts_nop 0\n\t"
                "buffer_load_dwordx4 %0, %2, 0, idxen offen offset:%3, lds\n"
                :: "v"(io), "s"(address), "s"(descriptor), "n"(column)
                : "m0", "memory");
            } else {
            asm volatile(
                "s_mov_b32 m0, %1\n\ts_nop 0\n\t"
                "buffer_load_dwordx4 %0, %2, %3, idxen offen offset:0, lds\n"
                :: "v"(io), "s"(address), "s"(descriptor), "s"(column)
                : "m0", "memory");
            }
            __builtin_amdgcn_sched_barrier(0);
        }
    };
    // The two wave pairs load adjacent panels with one common instruction.
    auto issue_shared = [&](auto panel_c, MlsU32x2 io) {
        constexpr int panel = decltype(panel_c)::value;
        constexpr int immediate = 0;
        const int pair = panel + (wave >> 1);
        const int address = __builtin_amdgcn_readfirstlane(
            shared_base + (HasExtra && !LinearKV && Power2Pages && panel==6 ? spare_slot : 0) + (7 - pair) * 2048 + (wave & 1) * 1024 - immediate);
        const int column = __builtin_amdgcn_readfirstlane(pair * 128 - immediate);
        __builtin_amdgcn_sched_barrier(0);
        asm volatile("s_mov_b32 m0,%1\n\ts_nop 0\n\t"
                     "buffer_load_dwordx4 %0,%2,%3,idxen offen offset:%4,lds\n"
                     :: "v"(io), "s"(address), "s"(descriptor), "s"(column), "n"(immediate)
                     : "m0", "memory");
        __builtin_amdgcn_sched_barrier(0);
    };
    auto read_k = [&](auto chunk_c) {
        constexpr int chunk = decltype(chunk_c)::value;
        const MlsLdsByte* address = reinterpret_cast<const MlsLdsByte*>(
            shared_base + (HasExtra && !LinearKV && Power2Pages && chunk>=12 ? top_k_lane : k_lane) + (7 - chunk / 2) * 2048 + (chunk % 2) * 512);
        union {
            MlsBf16x8 raw;
            union_vec4_f16x2<E> value;
        } k;
        k.raw = *reinterpret_cast<const MlsLdsBf16x8*>(address);
        return k.value;
    };
    auto consume_k = [&](auto chunk_c, union_vec4_f16x2<E> k, vec4_fp32& scores) {
        constexpr int chunk = decltype(chunk_c)::value;
        scores = mmac_4interleave<E, float>(q_reg[chunk].f16x4[0], k.f16x4[0], scores);
        scores = mmac_4interleave<E, float>(q_reg[chunk].f16x4[1], k.f16x4[1], scores);
    };
    vec4_Accum<float> acc_o[16][2];
    #pragma unroll
    for (int chunk = 0; chunk < 16; ++chunk) {
        acc_o[chunk][0].f32 = vec4_fp32{0, 0, 0, 0};
        acc_o[chunk][1].f32 = vec4_fp32{0, 0, 0, 0};
    }
    float row_max = -INFINITY;
    float row_sum = 0;
    MlsU32x2 io = {static_cast<uint32_t>(load_indices(partition_begin)), static_cast<uint32_t>(voffset)};
    #define MLS_ISSUE(P) issue(std::integral_constant<int, P>{}, io)
    q_reg[15] = load_query(std::integral_constant<int, 15>{});
    q_reg[14] = load_query(std::integral_constant<int, 14>{});
    q_reg[13] = load_query(std::integral_constant<int, 13>{});
    q_reg[12] = load_query(std::integral_constant<int, 12>{});
    q_reg[11] = load_query(std::integral_constant<int, 11>{});
    q_reg[10] = load_query(std::integral_constant<int, 10>{});
    q_reg[9] = load_query(std::integral_constant<int, 9>{});
    q_reg[8] = load_query(std::integral_constant<int, 8>{});
    if (tile_count > 0) {
        MLS_ISSUE(7);
        MLS_ISSUE(6);
        MLS_ISSUE(5);
        MLS_ISSUE(4);
        MLS_ISSUE(3);
        MLS_ISSUE(2);
        MLS_ISSUE(1);
        MLS_ISSUE(0);
    }
    q_reg[7] = load_query(std::integral_constant<int, 7>{});
    q_reg[6] = load_query(std::integral_constant<int, 6>{});
    q_reg[5] = load_query(std::integral_constant<int, 5>{});
    q_reg[4] = load_query(std::integral_constant<int, 4>{});
    q_reg[3] = load_query(std::integral_constant<int, 3>{});
    q_reg[2] = load_query(std::integral_constant<int, 2>{});
    q_reg[1] = load_query(std::integral_constant<int, 1>{});
    q_reg[0] = load_query(std::integral_constant<int, 0>{});





        auto read_v_uncached = [&](auto chunk_c) {
            constexpr int chunk = decltype(chunk_c)::value;
            constexpr int offset = (7 - chunk / 2) * 2048 + (chunk % 2) * 512;
            using Raw = decltype(__builtin_amdgcn_ds_read_m32x16f16_alt(
                reinterpret_cast<MlsLdsHalf*>(shared_base + (HasExtra && !LinearKV && Power2Pages && chunk>=12 ? top_v_lane : v_lane)), offset));
            union {
                Raw raw;
                union_vec4_f16x2<E> value;
            } v;
            v.raw = __builtin_amdgcn_ds_read_m32x16f16_alt(
                reinterpret_cast<MlsLdsHalf*>(shared_base + (HasExtra && !LinearKV && Power2Pages && chunk>=12 ? top_v_lane : v_lane)), offset);
            return v.value;
        };

    auto xor16=[](float x) {
        union { float f; int i; } value;
        value.f=x;
        value.i=__builtin_amdgcn_ds_swizzle(value.i,0x401f);
        return value.f;
    };
    auto xor32=[&](float x) {
        union { float f; int i; } value;
        value.f=x;
        value.i=__builtin_amdgcn_ds_bpermute((lane^32)*4,value.i);
        return value.f;
    };
    auto xor48=[&](float x) {
        union {float f; int i;} value;
        value.f=x;
        value.i=__builtin_amdgcn_ds_bpermute((lane^48)*4,value.i);
        return value.f;
    };
    auto process_tile=[&](auto next_c, int tile, auto next_scope_c) __attribute__((always_inline)) {
        constexpr bool next=decltype(next_c)::value;
        // The ring refill loads the next mask before this tile's softmax.
        const uint32_t valid_mask = loaded_valid_mask;
        vec4_fp32 scores = {0, 0, 0, 0};
        __builtin_amdgcn_sched_barrier(0);
        __builtin_amdgcn_s_waitcnt(0x0f72); asm volatile("s_barrier\n" ::: "memory");
        __builtin_amdgcn_sched_barrier(0);
        // Hide the next index load behind the current tile's first QK group.
        const int next_indices = next ? fetch_indices(tile + 1, next_scope_c) : 0;
        // Prefetch K fragments while preserving the original MMAC order.
        if constexpr(LinearKV) asm volatile("s_setprio 3" ::: "memory");
        auto qk_pipeline=[&]<size_t... I>(std::index_sequence<I...>,auto first_c,auto depth_c)
                __attribute__((always_inline)) {
            constexpr int first=decltype(first_c)::value;
            constexpr int depth=decltype(depth_c)::value;
            constexpr int count=sizeof...(I);
            union_vec4_f16x2<E> ring[depth];
            [&]<size_t... J>(std::index_sequence<J...>) {
                ((ring[J]=read_k(std::integral_constant<int,first-static_cast<int>(J)>{})),...);
            }(std::make_index_sequence<depth>{});
            __builtin_amdgcn_sched_barrier(next && LinearKV ? 6 : 0);
            ([&] {
                constexpr int step=static_cast<int>(I);
                constexpr int slot=step%depth;
                consume_k(std::integral_constant<int,first-step>{},ring[slot],scores);
                if constexpr(step+depth<count) {
                    ring[slot]=read_k(std::integral_constant<int,first-step-depth>{});
                }
                if constexpr((step+1)%2==0 || step==count-1) {
                    __builtin_amdgcn_sched_barrier(next && LinearKV ? 6 : 0);
                }
            }(),...);
        };
        qk_pipeline(std::make_index_sequence<8>{},std::integral_constant<int,15>{},std::integral_constant<int,4>{});
        __builtin_amdgcn_sched_barrier(0);
        __builtin_amdgcn_s_waitcnt(0x0f70); asm volatile("s_barrier\n" ::: "memory");
        __builtin_amdgcn_sched_barrier(0);
        if constexpr(next) {
            io[0]=arrange_indices(next_indices);
        }
        qk_pipeline(std::make_index_sequence<8>{},std::integral_constant<int,7>{},std::integral_constant<int,4>{});

        if (__builtin_expect(valid_mask != 0xffff,0)) {
            const uint32_t mask4=valid_mask >> ((lane / 16) * 4);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                scores[i] = (mask4 & (1u << i)) ? scores[i] : -INFINITY;
            }
        }

        if constexpr(!LinearKV) asm volatile("s_setprio 0" ::: "memory");
        auto mx2=[](float a,float b){float c;asm("v_max_f32 %0,%1,%2":"=v"(c):"v"(a),"v"(b));return c;};
        auto mx3=[](float a,float b,float c){float d;asm("v_max3_f32 %0,%1,%2,%3":"=v"(d):"v"(a),"v"(b),"v"(c));return d;};
        float alpha=1.0f;
        // Skip the cross-lane reduction when this tile cannot increase any maximum.
        const float local_max=mx2(mx3(scores[0],scores[1],scores[2]),scores[3]);
        const bool do_rescale=__ballot(local_max>row_max)!=0;
        if(__builtin_expect(do_rescale,0)) {
            const float p16=xor16(local_max);
            const float p32=xor32(local_max);
            const float p48=xor48(local_max);
            __builtin_amdgcn_sched_barrier(0);
            float maximum=mx3(mx3(local_max,p16,p32),p48,row_max);
            alpha=__builtin_amdgcn_exp2f((row_max-maximum)*params.scale_softmax_log2);
            row_sum *= alpha;
            row_max=maximum;
        }
        __builtin_amdgcn_sched_barrier(0);
        if constexpr(LinearKV) asm volatile("s_setprio 0" ::: "memory");
        if constexpr(next && HasExtra && !LinearKV && Power2Pages) issue_shared(std::integral_constant<int,6>{},io);
        auto early_v15=read_v_uncached(std::integral_constant<int,15>{});
        auto early_v14=read_v_uncached(std::integral_constant<int,14>{});
        union_vec4_f16x2<E> bottom_v[2];
        auto read_v=[&](auto c) {
            constexpr int chunk=decltype(c)::value;
            if constexpr(chunk==15) return early_v15;
            else if constexpr(chunk==14) return early_v14;
            else if constexpr(chunk==7) return bottom_v[0];
            else if constexpr(chunk==5) return bottom_v[1];
            else return read_v_uncached(c);
        };
        float sum = 0;
        union_vec2_f16x2<E> probability;
        union_vec2_f16x2<E> probability_low;
        const float shifted_max = row_max == -INFINITY ? 0.0f : row_max;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            scores[i] = __builtin_amdgcn_exp2f(scores[i] * params.scale_softmax_log2
                                             - shifted_max * params.scale_softmax_log2);
        }
        const __float2 low = {scores[0], scores[1]};
        const __float2 high = {scores[2], scores[3]};
        probability.f16x2[0] = DownCastPair<float, E>(low);
        probability.f16x2[1] = DownCastPair<float, E>(high);
        const __float2 residual_low={scores[0]-UpCast<E,float>(probability.f16[0]),
            scores[1]-UpCast<E,float>(probability.f16[1])};
        const __float2 residual_high={scores[2]-UpCast<E,float>(probability.f16[2]),
            scores[3]-UpCast<E,float>(probability.f16[3])};
        probability_low.f16x2[0]=DownCastPair<float,E>(residual_low);
        probability_low.f16x2[1]=DownCastPair<float,E>(residual_high);
        // Identical addition order, with separate operand lifetimes.
        asm("v_add_f32 %0,%1,%2" : "=v"(sum) : "v"(scores[1]),"v"(scores[0]));
        asm("v_add_f32 %0,%0,%1" : "+v"(sum) : "v"(scores[2]));
        asm("v_add_f32 %0,%0,%1" : "+v"(sum) : "v"(scores[3]));
        asm("v_add_f32 %0,%1,%0" : "+v"(row_sum) : "v"(sum));

        struct MlsFinalState {
            float inverse;
            vec4_uint resource;
            MlsU32x2 io;
        };
        MlsFinalState final_state{};
        if constexpr(!next) {
    const float sum16=xor16(row_sum);
    const float sum32=xor32(row_sum);
    const float sum48=xor48(row_sum);
    float pair0,pair1,total;
    asm volatile("v_add_f32 %0,%3,%4\n\t"
                 "v_add_f32 %1,%5,%6\n\t"
                 "v_add_f32 %2,%0,%1"
                 : "=&v"(pair0),"=&v"(pair1),"=&v"(total)
                 : "v"(row_sum),"v"(sum16),"v"(sum32),"v"(sum48));
    row_sum=total;
    const int64_t head = wave * 16 + lane % 16;
    float denominator=row_sum;
    if (params.attn_sink != nullptr && row_sum != 0.0f) {
        denominator += expf(params.attn_sink[head] - row_max * params.scale_softmax);
    }
    const float inverse = row_sum == 0 ? 0.0f : 1.0f / denominator;
    const uint64_t output_base = reinterpret_cast<uint64_t>(static_cast<E*>(params.o_ptr)
        + batch * params.o_batch_stride + query * params.o_row_stride);
    // Dispatch guarantees a contiguous 512-element output head.
    const vec4_uint output_resource = {static_cast<uint32_t>(output_base),
        static_cast<uint32_t>(output_base >> 32) | (1024u << 16) | 0x40000000u,
        64, 0x00020000};
    const MlsU32x2 output_io = {static_cast<uint32_t>(head), static_cast<uint32_t>((lane / 16) * 16)};
            final_state={inverse,output_resource,output_io};
        }
        auto store_final_chunk=[&](auto chunk_c) __attribute__((always_inline)) {
            constexpr int chunk=decltype(chunk_c)::value;
            const int head=wave*16+lane%16;
            float* target=partial_output+(int64_t(head)*512+chunk*32+(lane/16)*8)*Group;
            const auto a=acc_o[chunk][0].f32,b=acc_o[chunk][1].f32;
            *reinterpret_cast<vec4_fp32*>(target)=vec4_fp32{a[0],b[0],a[1],b[1]};
            *reinterpret_cast<vec4_fp32*>(target+Group*4)=vec4_fp32{a[2],b[2],a[3],b[3]};
        };
        auto consume_v = [&](auto chunk_c, union_vec4_f16x2<E> v) {
            constexpr int chunk = decltype(chunk_c)::value;
            acc_o[chunk][0].f32 = mmac_4interleave<E, float>(
                probability.f16x4, v.f16x4[0], acc_o[chunk][0].f32);
            acc_o[chunk][0].f32 = mmac_4interleave<E, float>(
                probability_low.f16x4, v.f16x4[0], acc_o[chunk][0].f32);
            acc_o[chunk][1].f32 = mmac_4interleave<E, float>(
                probability.f16x4, v.f16x4[1], acc_o[chunk][1].f32);
            acc_o[chunk][1].f32 = mmac_4interleave<E, float>(
                probability_low.f16x4, v.f16x4[1], acc_o[chunk][1].f32);
        };
        auto pv_group=[&]<size_t... I>(std::index_sequence<I...>,auto first_c) __attribute__((always_inline)) {
            constexpr int first=decltype(first_c)::value;
            union_vec4_f16x2<E> operands[sizeof...(I)];
            ((operands[I]=read_v(std::integral_constant<int,first-static_cast<int>(I)>{})),...);
            // Overlap LDS reads with scaling only the outputs consumed by this group.
            if(__builtin_expect(do_rescale,0)) {
                const __float2 factor={alpha,alpha};
                ([&] {
                    constexpr int chunk=first-static_cast<int>(I);
                    #pragma unroll
                    for(int half=0;half<2;++half) {
                        #pragma unroll
                        for(int pair=0;pair<2;++pair) {
                            acc_o[chunk][half].u64[pair]=__builtin_hcu_pk_mul_f32(acc_o[chunk][half].u64[pair],factor);
                        }
                    }
                }(),...);
            }
            __builtin_amdgcn_sched_barrier(0);
            (consume_v(std::integral_constant<int,first-static_cast<int>(I)>{},operands[I]),...);
        };
        pv_group(std::make_index_sequence<4>{},std::integral_constant<int,15>{});
        if constexpr(!next) {
            asm volatile("s_setprio 0" ::: "memory");
            store_final_chunk(std::integral_constant<int,15>{});
            store_final_chunk(std::integral_constant<int,14>{});
            store_final_chunk(std::integral_constant<int,13>{});
            store_final_chunk(std::integral_constant<int,12>{});
        }
        pv_group(std::make_index_sequence<4>{},std::integral_constant<int,11>{});
        if constexpr(!next) {
            asm volatile("s_setprio 0" ::: "memory");
            store_final_chunk(std::integral_constant<int,11>{});
            store_final_chunk(std::integral_constant<int,10>{});
            store_final_chunk(std::integral_constant<int,9>{});
            store_final_chunk(std::integral_constant<int,8>{});
        }
        __builtin_amdgcn_sched_barrier(0);
        // Balance QK and PV/refill waves from different resident blocks.
        asm volatile("s_setprio 1" ::: "memory");
        bottom_v[0]=read_v_uncached(std::integral_constant<int,7>{});
        bottom_v[1]=read_v_uncached(std::integral_constant<int,5>{});
        __builtin_amdgcn_sched_barrier(0);
        __builtin_amdgcn_sched_barrier(0);
        if constexpr(next) { asm volatile("s_barrier\n" ::: "memory"); }
        __builtin_amdgcn_sched_barrier(0);
        if constexpr(next) {
            if constexpr(!HasExtra || LinearKV || !Power2Pages) issue_shared(std::integral_constant<int,6>{},io);
            issue_shared(std::integral_constant<int,4>{}, io);
        }
        pv_group(std::make_index_sequence<4>{},std::integral_constant<int,7>{});
        if constexpr(!next) {
            asm volatile("s_setprio 0" ::: "memory");
            store_final_chunk(std::integral_constant<int,7>{});
            store_final_chunk(std::integral_constant<int,6>{});
            store_final_chunk(std::integral_constant<int,5>{});
            store_final_chunk(std::integral_constant<int,4>{});
        }
        pv_group(std::make_index_sequence<4>{},std::integral_constant<int,3>{});
        if constexpr(!next) {
            asm volatile("s_setprio 0" ::: "memory");
            store_final_chunk(std::integral_constant<int,3>{});
            store_final_chunk(std::integral_constant<int,2>{});
            store_final_chunk(std::integral_constant<int,1>{});
            store_final_chunk(std::integral_constant<int,0>{});
        }
        if constexpr(!next) {
            if(lane<16) {
                const int head=wave*16+lane;
                partial_state[head*2*Group]=row_max;
                partial_state[head*2*Group+1]=row_sum;
            }
        }
        __builtin_amdgcn_sched_barrier(0);
        if constexpr(next) { asm volatile("s_barrier\n" ::: "memory"); }
        __builtin_amdgcn_sched_barrier(0);
        if constexpr(next) {
            // Retain the measured producer spacing.
            if((wave >> 1) == 0) { asm volatile("s_nop 7" ::: "memory"); }
            issue_shared(std::integral_constant<int,2>{}, io);
            issue_shared(std::integral_constant<int,0>{}, io);
        }
        if constexpr(HasExtra && !LinearKV && Power2Pages) {top_k_lane^=16384;top_v_lane^=16384;spare_slot^=16384;}
    };
    #pragma unroll 1
    for(int tile=partition_begin;tile<tile_count-1;++tile) {
        process_tile(std::true_type{},tile,std::integral_constant<int,HasExtra ? -1 : 0>{});
    }
    process_tile(std::false_type{},tile_count-1,std::integral_constant<int,HasExtra ? -1 : 0>{});
    asm volatile("s_setprio 0" ::: "memory");
    #undef MLS_ISSUE
#endif
}


template<int Splits>
__global__ void __launch_bounds__(256)
mls512_split_merge(const Flash_fwd_mla_params_dsa params,const float* partial,const float* states) {

    using E=BFloat16;
    const int head=(blockIdx.y/32)*64+threadIdx.x/4,quarter=threadIdx.x%4;
    const int feature_begin=(blockIdx.y%32)*16;
    const int64_t query=blockIdx.x,batch=blockIdx.z;
    const int64_t rows=int64_t(params.b)*(params.seqlen_q/64);
    const int64_t row=batch*(params.seqlen_q/64)+query;
    float weights[Splits];
    float maximum=-INFINITY;
    #pragma unroll
    for(int part=0;part<Splits;++part) {
        const float* state=states+(part*rows+row)*128+head*2;
        maximum=fmaxf(maximum,state[0]);
    }
    float sum=0;
    #pragma unroll
    for(int part=0;part<Splits;++part) {
        const float* state=states+(part*rows+row)*128+head*2;
        const float part_sum=state[1];
        weights[part]=part_sum==0 ? 0 : exp2f((state[0]-maximum)*params.scale_softmax_log2);
        sum+=part_sum*weights[part];
    }
    float denominator=sum;
    if(params.attn_sink && sum!=0) denominator+=expf(params.attn_sink[head]-maximum*params.scale_softmax);
    const float inverse=sum==0 ? 0 : 1.0f/denominator;
    #pragma unroll
    for(int part=0;part<Splits;++part) weights[part]*=inverse;
    E* output=static_cast<E*>(params.o_ptr)+batch*params.o_batch_stride+query*params.o_row_stride+head*params.o_head_stride;
    #pragma unroll 1
    for(int chunk=0;chunk<1;++chunk) {
        vec4_fp32 value={};
        #pragma unroll
        for(int part=0;part<Splits;++part) {
            const auto x=*reinterpret_cast<const vec4_fp32*>(partial+(part*rows+row)*32768+head*512+feature_begin+chunk*16+quarter*4);
            value+=x*weights[part];
        }
        union_vec2_f16x2<E> packed;
        packed.f16x2[0]=DownCastPair<float,E>(__float2{value[0],value[1]});
        packed.f16x2[1]=DownCastPair<float,E>(__float2{value[2],value[3]});
        *reinterpret_cast<vec2_fp32*>(output+feature_begin+chunk*16+quarter*4)=packed.f32;
    }
    if(quarter==0 && blockIdx.y%32==0) {
        const bool paged=params.page_block_size>0;
        const int64_t offset=paged ? (batch*64+head)*params.max_seqlen+query : query*64+head;
        if(params.softmax_lse_ptr) static_cast<float*>(params.softmax_lse_ptr)[offset]=sum==0 ? INFINITY : maximum*params.scale_softmax+logf(sum);
        if(params.scores_max_ptr) params.scores_max_ptr[(batch*params.max_seqlen+query)*64+head]=maximum*params.scale_softmax;
    }
}

}  // namespace flash::mls512_detail
