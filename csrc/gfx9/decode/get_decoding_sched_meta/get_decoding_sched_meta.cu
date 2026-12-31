#include "get_decoding_sched_meta.h"

#include <algorithm>
#include <cstdint>
#include <cuda_runtime_api.h>
#include <hytlass/fast_math.h>
#include <kerutils/kerutils.cuh>

#include "utils.h"

namespace gfx9::decode {

__device__ __forceinline__ int model1_uniform_splits(const GetDecodeSchedMetaParams& p,
                                                   int blocks) {
    const int limit = min(blocks, p.num_sm_parts / p.b);
    if (limit == 1) return 1;
    int best = 1;
    int64_t best_cost = INT64_MAX;
    for (int split = threadIdx.x + 1; split <= limit; split += 64) {
        const int tiles = (blocks + split - 1) / split;
        if ((blocks + tiles - 1) / tiles != split) continue;
        const int64_t ctas = int64_t(p.b) * p.s_q * p.model1_scheduler_head_tiles * split;
        const int64_t slots = 2 * int64_t(p.model1_scheduler_cus), tail = ctas % slots;
        const int64_t eighths = ctas / slots * 8 +
            (tail == 0 ? 0 : tail <= p.model1_scheduler_cus ? 6 : 8);
        const int64_t cost = eighths * (tiles + 2);
        if (cost < best_cost || (cost == best_cost && split < best)) {
            best_cost = cost;
            best = split;
        }
    }
    for (int offset = 32; offset >= 1; offset /= 2) {
        const int64_t other_cost = __shfl_xor(best_cost, offset);
        const int other_split = __shfl_xor(best, offset);
        if (other_cost < best_cost || (other_cost == best_cost && other_split < best)) {
            best_cost = other_cost;
            best = other_split;
        }
    }
    return best;
}

template<bool Model1Adaptive = false>
__global__ void __launch_bounds__(64, 1)
get_mla_metadata_kernel(const GetDecodeSchedMetaParams params) {
    int *seqlens_k_ptr = params.seqlens_k_ptr;
    DecodingSchedMeta *tile_scheduler_metadata_ptr = params.tile_scheduler_metadata_ptr;
    int *num_splits_ptr = params.num_splits_ptr;
    int batch_size = params.b;
    int block_size_n = params.block_size_n;
    int fixed_overhead_num_blocks = params.fixed_overhead_num_blocks;
    int num_sm_parts = params.num_sm_parts;

    extern __shared__ int shared_mem[];
    int* num_blocks_shared = shared_mem; // [batch_size]
    int* num_splits_shared = shared_mem + batch_size; // [batch_size+1]
    int* seqlens_k_shared = shared_mem + batch_size*2+1; // [batch_size]
    int* first_block_idx_shared = shared_mem + batch_size*3+1; // [batch_size]
    int* last_block_idx_shared = shared_mem + batch_size*4+1; // [batch_size]

    int total_num_blocks = 0;
    for (int i = threadIdx.x; i < batch_size; i += 64) {
        int cur_s_k;
        if (params.topk == -1) {
            // Dense model, cur_s_k = actual s_k
            cur_s_k = __ldg(seqlens_k_ptr + i);
        } else {
            // Sparse model, cur_s_k = topk (+ extra topk)
            cur_s_k = params.topk_length ? __ldg(params.topk_length + i) : params.topk;
            if (cur_s_k == 0) cur_s_k = 1;  // Ensure the main loop will never be empty
            if (params.extra_topk) {
                cur_s_k = ku::ceil(cur_s_k, block_size_n);
                cur_s_k += params.extra_topk_length ? __ldg(params.extra_topk_length + i) : params.extra_topk;
            }
        }
        seqlens_k_shared[i] = cur_s_k;
        int first_token_idx = 0;
        int last_token_idx = max(cur_s_k-1, 0);
        int cur_first_block_idx = first_token_idx / block_size_n;
        int cur_last_block_idx = last_token_idx / block_size_n;
        // NOTE Should attend to tokens [first_token_idx, last_token_idx], i.e. blocks [cur_first_block_idx, cur_last_block_idx]
        // NOTE if seqlens_k is 0, then first_token_idx == last_token_idx == cur_first_block_idx == cur_last_block_idx == 0. So the sequence will have 1 block. We will correct this later in this kernel.
        int num_blocks = cur_last_block_idx - cur_first_block_idx + 1;
        total_num_blocks += num_blocks + fixed_overhead_num_blocks;
        num_blocks_shared[i] = num_blocks;
        first_block_idx_shared[i] = cur_first_block_idx;
        last_block_idx_shared[i] = cur_last_block_idx;
    }
    for (int offset = 32; offset >= 1; offset /= 2) {
        total_num_blocks += __shfl_xor(total_num_blocks, offset);
    }
    __syncthreads();
    if constexpr (Model1Adaptive) {
        bool uniform = true;
        for (int i = threadIdx.x; i < batch_size; i += 64) {
            uniform = uniform && num_blocks_shared[i] == num_blocks_shared[0];
        }
        if (__all(uniform) && batch_size <= num_sm_parts) {
            const int splits = model1_uniform_splits(params, num_blocks_shared[0]);
            const int blocks = num_blocks_shared[0];
            const int tiles = (blocks + splits - 1) / splits;
            for (int part = threadIdx.x; part < num_sm_parts; part += 64) {
                DecodingSchedMeta meta{};
                meta.begin_req_idx = batch_size;
                meta.end_req_idx = batch_size - 1;
                if (part < batch_size * splits) {
                    meta.begin_req_idx = meta.end_req_idx = part / splits;
                    meta.begin_split_idx = part % splits;
                    meta.begin_block_idx = meta.begin_split_idx * tiles;
                    meta.end_block_idx = min(blocks, meta.begin_block_idx + tiles);
                    meta.is_first_req_splitted = meta.is_last_req_splitted = splits > 1;
                }
                tile_scheduler_metadata_ptr[part] = meta;
            }
            for (int i = threadIdx.x; i <= batch_size; i += 64)
                num_splits_ptr[i] = i * splits;
            return;
        }
        int max_blocks = 0;
        for (int i = threadIdx.x; i < batch_size; i += 64)
            max_blocks = max(max_blocks, num_blocks_shared[i]);
        for (int offset = 32; offset >= 1; offset /= 2)
            max_blocks = max(max_blocks, __shfl_xor(max_blocks, offset));
        const int actual_blocks = total_num_blocks - batch_size * fixed_overhead_num_blocks;
        // With enough requests to fill the device, retain persistent packing
        // unless a long tail dominates the average request length.
        const bool underfilled_or_skewed = batch_size * 2 <= num_sm_parts ||
            int64_t(max_blocks) * batch_size >= int64_t(actual_blocks) * 4;
        const bool supported_window = max_blocks <= 256 ||
            (max_blocks <= 1024 &&
             int64_t(max_blocks) * batch_size >= int64_t(actual_blocks) * 3);
        if (batch_size <= num_sm_parts && supported_window && underfilled_or_skewed) {
            // Search tile sizes in parallel, assigning each request its own
            // number of partitions while respecting the existing workspace.
            int best_tiles = 0;
            int64_t best_cost = INT64_MAX;
            for (int tiles = threadIdx.x + 1; tiles <= max_blocks; tiles += 64) {
                int partitions = 0;
                for (int request = 0; request < batch_size; ++request)
                    partitions += (num_blocks_shared[request] + tiles - 1) / tiles;
                if (partitions > num_sm_parts) continue;
                const int64_t ctas = int64_t(partitions) * params.s_q *
                    params.model1_scheduler_head_tiles;
                const int64_t slots = 2 * int64_t(params.model1_scheduler_cus);
                const int64_t tail = ctas % slots;
                const int64_t eighths = ctas / slots * 8 +
                    (tail == 0 ? 0 : tail <= params.model1_scheduler_cus ? 6 : 8);
                const int64_t cost = eighths * (tiles + 2);
                if (cost < best_cost || (cost == best_cost && tiles > best_tiles)) {
                    best_cost = cost;
                    best_tiles = tiles;
                }
            }
            for (int offset = 32; offset >= 1; offset /= 2) {
                const int64_t other_cost = __shfl_xor(best_cost, offset);
                const int other_tiles = __shfl_xor(best_tiles, offset);
                if (other_cost < best_cost ||
                    (other_cost == best_cost && other_tiles > best_tiles)) {
                    best_cost = other_cost;
                    best_tiles = other_tiles;
                }
            }
            for (int request = threadIdx.x; request < batch_size; request += 64)
                num_splits_shared[request + 1] =
                    (num_blocks_shared[request] + best_tiles - 1) / best_tiles;
            __syncthreads();
            if (threadIdx.x == 0) {
                num_splits_shared[0] = 0;
                for (int request = 1; request <= batch_size; ++request)
                    num_splits_shared[request] += num_splits_shared[request - 1];
            }
            __syncthreads();
            for (int part = threadIdx.x; part < num_sm_parts; part += 64) {
                DecodingSchedMeta meta{};
                meta.begin_req_idx = batch_size;
                meta.end_req_idx = batch_size - 1;
                if (part < num_splits_shared[batch_size]) {
                    int begin = 0, end = batch_size;
                    while (begin + 1 < end) {
                        const int middle = (begin + end) / 2;
                        if (num_splits_shared[middle] <= part) begin = middle;
                        else end = middle;
                    }
                    meta.begin_req_idx = meta.end_req_idx = begin;
                    meta.begin_split_idx = part - num_splits_shared[begin];
                    meta.begin_block_idx = meta.begin_split_idx * best_tiles;
                    meta.end_block_idx = min(num_blocks_shared[begin],
                                            meta.begin_block_idx + best_tiles);
                    meta.is_first_req_splitted = meta.is_last_req_splitted =
                        num_splits_shared[begin + 1] - num_splits_shared[begin] > 1;
                }
                tile_scheduler_metadata_ptr[part] = meta;
            }
            for (int request = threadIdx.x; request <= batch_size; request += 64)
                num_splits_ptr[request] = num_splits_shared[request];
            return;
        }
    }
    if (threadIdx.x == 0) {
        int payload = hytlass::ceil_div(total_num_blocks, num_sm_parts) + fixed_overhead_num_blocks;

        int now_req_idx = 0, now_block = 0, now_n_split_idx = 0, cum_num_splits = 0;
        num_splits_shared[0] = 0;
        for (int i = 0; i < num_sm_parts; ++i) {
            DecodingSchedMeta cur_meta;
            cur_meta.begin_req_idx = now_req_idx;
            cur_meta.begin_block_idx = now_block + first_block_idx_shared[now_req_idx];
            cur_meta.begin_split_idx = now_n_split_idx;
            cur_meta.is_first_req_splitted = (now_block != 0);
            int remain_payload = payload;
            while (now_req_idx < batch_size) {
                int num_blocks = num_blocks_shared[now_req_idx];
                int now_remain_blocks = num_blocks - now_block;
                if (remain_payload >= now_remain_blocks + fixed_overhead_num_blocks) {
                    cum_num_splits += now_n_split_idx + 1;
                    num_splits_shared[now_req_idx + 1] = cum_num_splits;
                    remain_payload -= now_remain_blocks + fixed_overhead_num_blocks;
                    ++now_req_idx;
                    now_block = 0;
                    now_n_split_idx = 0;
                } else {
                    if (remain_payload - fixed_overhead_num_blocks > 0) {
                        now_block += remain_payload - fixed_overhead_num_blocks;
                        ++now_n_split_idx;
                        remain_payload = 0;
                    }
                    break;
                }
            }
            cur_meta.end_req_idx = now_block > 0 ? now_req_idx : now_req_idx - 1;
            cur_meta.end_block_idx = now_block > 0 ? now_block + first_block_idx_shared[now_req_idx] : (seqlens_k_shared[now_req_idx-1] == 0 ? 0 : last_block_idx_shared[now_req_idx-1] + 1);
            cur_meta.is_last_req_splitted = cur_meta.end_block_idx != last_block_idx_shared[cur_meta.end_req_idx] + 1 && seqlens_k_shared[cur_meta.end_req_idx] != 0;
            if (cur_meta.begin_req_idx == cur_meta.end_req_idx) {
                cur_meta.is_first_req_splitted = cur_meta.is_last_req_splitted = cur_meta.is_first_req_splitted || cur_meta.is_last_req_splitted;
            }
            tile_scheduler_metadata_ptr[i] = cur_meta;
        }
        // FLASH_DEVICE_ASSERT(now_req_idx == batch_size && now_block == 0 && now_n_split_idx == 0);
    }
    __syncthreads();

    for (int i = threadIdx.x; i <= batch_size; i += 32) {
        num_splits_ptr[i] = num_splits_shared[i];
    }
}

__global__ void __launch_bounds__(256, 1)
get_mla_metadata_no_split_kernel(const GetDecodeSchedMetaParams params) {
    DecodingSchedMeta *tile_scheduler_metadata_ptr = params.tile_scheduler_metadata_ptr;
    int *num_splits_ptr = params.num_splits_ptr;
    int batch_size = params.b;
    int block_size_n = params.block_size_n;
    int num_sm_parts = params.num_sm_parts;

    for (int part_idx = blockIdx.x * blockDim.x + threadIdx.x;
         part_idx < num_sm_parts;
         part_idx += blockDim.x * gridDim.x) {
        int begin_req_idx = (static_cast<int64_t>(part_idx) * batch_size) / num_sm_parts;
        int end_req_idx_exclusive = (static_cast<int64_t>(part_idx + 1) * batch_size) / num_sm_parts;

        DecodingSchedMeta cur_meta;
        cur_meta.begin_req_idx = begin_req_idx;
        cur_meta.end_req_idx = end_req_idx_exclusive - 1;
        cur_meta.begin_block_idx = 0;
        cur_meta.begin_split_idx = 0;
        cur_meta.is_first_req_splitted = 0;
        cur_meta.is_last_req_splitted = 0;
        cur_meta._pad[0] = 0;

        int cur_s_k = 0;
        if (begin_req_idx < end_req_idx_exclusive) {
            if (params.topk == -1) {
                cur_s_k = __ldg(params.seqlens_k_ptr + cur_meta.end_req_idx);
            } else {
                cur_s_k = params.topk_length ? __ldg(params.topk_length + cur_meta.end_req_idx) : params.topk;
                if (cur_s_k == 0) cur_s_k = 1;
                if (params.extra_topk) {
                    cur_s_k = ku::ceil(cur_s_k, block_size_n);
                    cur_s_k += params.extra_topk_length ? __ldg(params.extra_topk_length + cur_meta.end_req_idx) : params.extra_topk;
                }
            }
        }
        cur_meta.end_block_idx = hytlass::ceil_div(cur_s_k, block_size_n);
        tile_scheduler_metadata_ptr[part_idx] = cur_meta;
    }

    for (int i = blockIdx.x * blockDim.x + threadIdx.x;
         i <= batch_size;
         i += blockDim.x * gridDim.x) {
        num_splits_ptr[i] = i;
    }
}

void run_get_decoding_sched_meta_kernel(GetDecodeSchedMetaParams &params) {
    int smem_size = sizeof(int) * (static_cast<int64_t>(params.b) * 5 + 1);
    if (params.model1_scheduler_cus > 0) {
        get_mla_metadata_kernel<true><<<1, 64, smem_size, params.stream>>>(params);
    } else {
        get_mla_metadata_kernel<false><<<1, 64, smem_size, params.stream>>>(params);
    }
    CHECK_CUDA_KERNEL_LAUNCH();
}

void run_get_decoding_sched_meta_no_split_kernel(GetDecodeSchedMetaParams &params) {
    int grid = hytlass::ceil_div(std::max(params.num_sm_parts, params.b + 1), 256);
    grid = std::min(grid, 1024);
    get_mla_metadata_no_split_kernel<<<grid, 256, 0, params.stream>>>(params);
    CHECK_CUDA_KERNEL_LAUNCH();
}

}
