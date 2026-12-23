#include "fwd.h"
#include "params_adapter.h"
#include "resident512.h"
#include "legacy/include/kernel_traits.h"
#include "legacy/include/intrinsic_mls_ds.h"
#include "mls_resident512_split_kernel.h"
#include "mls_resident512_long_merge.h"

namespace gfx93::fwd::dsa_mls {

// One split is the resident kernel; higher counts partition KV inside MLS.
static int resident512_split_count(int64_t rows, int topk, int num_sm) {
    const bool tuned_cu_count = num_sm == 64 || num_sm == 72;
    if (rows <= 0 || rows > 96 || topk < 256) return 1;
    if (topk < 1024) {
        if (!tuned_cu_count || rows > 16) return 1;
        if (topk < 512) {
            if (rows > 8) return 1;
            return rows <= 4 ? 8 : 4;
        }
        if (rows <= 2) return 16;
        return rows <= 8 ? 8 : 4;
    }
    if (rows > 64) {
        // Share the same split policy on 64-CU and 72-CU gfx938 devices.
        if (!tuned_cu_count) return 1;
        return (rows <= 72 && topk >= 2048) || topk >= 4096 ? 2 : 1;
    }
    if (rows <= 4) {
        if (tuned_cu_count && rows == 1 && topk >= 65536) return 128;
        if (rows <= 2 && topk >= 16384) return 64;
        if ((rows <= 2 && topk >= 4096) || topk >= 8192) return 32;
        return 16;
    }
    if (rows <= 8) return topk >= 8192 ? 16 : 8;
    if (rows <= 16) return topk >= 2048 ? 8 : 4;
    if (rows <= 32 && topk >= 1024) return 4;
    if (rows <= 48 && topk >= 2048) return 4;
    return topk >= 2048 ? 2 : 1;
}

int resident512_prefill_splits(const SparseAttnFwdParams& params) {
    if (!detail::can_run_resident512_prefill(params)) return 0;
    return resident512_split_count(params.s_q, params.topk, params.num_sm);
}

int resident512_decode_splits(const Flash_fwd_mla_params_dsa& params) {
    if ((params.cu_count != 64 && params.cu_count != 72) || params.page_block_size <= 0 ||
        params.b <= 0 || params.b > 65535 ||
        !can_run_resident512(params, true)) return 0;
    const int64_t topk = int64_t(params.topk) + params.extra_topk;
    if (topk > std::numeric_limits<int>::max() - 32) return 0;
    const int64_t rows = int64_t(params.b) * params.max_seqlen;
    return resident512_split_count(rows, static_cast<int>(topk), params.cu_count);
}

namespace {

template<int Splits, bool BufferQ, bool Interleaved = false>
void launch_small512(const Flash_fwd_mla_params_dsa& params,
                     float* workspace, hipStream_t stream) {
    const int64_t rows = params.seqlen_q / 64;
    auto partial_params = params;
    partial_params.o_ptr = workspace;
    float* states = workspace + Splits * rows * 64 * 512;
    flash::mls512_detail::MlsPageDivisors page_divisors{};
    flash::mls512_detail::mls_resident512_split_kernel<Splits, BufferQ, Interleaved>
        <<<dim3(rows, Splits), 256, kResident512SmemBytes, stream>>>(
            partial_params, page_divisors, states);
    if constexpr (Interleaved) {
        flash::mls512_detail::mls512_long_merge<Splits>
            <<<dim3(rows, 64), 256, 0, stream>>>(params, workspace, states);
    } else {
        flash::mls512_detail::mls512_split_merge<Splits>
            <<<dim3(rows, 32), 256, 0, stream>>>(params, workspace, states);
    }
}

template<int Splits, bool BufferQ>
void dispatch_layout512(const Flash_fwd_mla_params_dsa& params,
                        float* workspace, hipStream_t stream, bool interleaved64) {
    if constexpr (Splits == 128) {
        launch_small512<Splits, BufferQ, true>(params, workspace, stream);
    } else if constexpr (Splits == 64) {
        if (interleaved64) launch_small512<Splits, BufferQ, true>(params, workspace, stream);
        else launch_small512<Splits, BufferQ>(params, workspace, stream);
    } else {
        launch_small512<Splits, BufferQ>(params, workspace, stream);
    }
}

template<int Splits>
void dispatch_small512(const Flash_fwd_mla_params_dsa& params,
                       float* workspace, hipStream_t stream, bool interleaved64 = false) {
    if (params.q_head_stride < 8192) {
        dispatch_layout512<Splits, true>(params, workspace, stream, interleaved64);
    } else {
        dispatch_layout512<Splits, false>(params, workspace, stream, interleaved64);
    }
}

}  // namespace

namespace {

template<int Splits, bool BufferQ, bool HasExtra, bool LinearKV>
void launch_decode512(const Flash_fwd_mla_params_dsa& params,
                      float* workspace, hipStream_t stream) {
    const int64_t rows = int64_t(params.b) * params.max_seqlen;
    auto partial_params = params;
    partial_params.o_ptr = workspace;
    float* states = workspace + Splits * rows * 64 * 512;
    flash::mls512_detail::MlsPageDivisors divisors{};
    if constexpr (!LinearKV) {
        divisors.main = hytlass::FastDivmod(params.page_block_size);
        divisors.main_rows = params.k_batch_stride / params.k_row_stride;
        if constexpr (HasExtra) {
            divisors.extra = hytlass::FastDivmod(params.extra_page_block_size);
            divisors.extra_rows = params.extra_k_batch_stride / params.extra_k_row_stride;
        }
    }
    constexpr bool Interleaved = Splits >= 64;
    flash::mls512_detail::mls_resident512_split_kernel<Splits, BufferQ, Interleaved, HasExtra, LinearKV>
        <<<dim3(params.max_seqlen, Splits, params.b), 256, kResident512SmemBytes, stream>>>(
            partial_params, divisors, states);
    if constexpr (Splits >= 64) {
        flash::mls512_detail::mls512_long_merge<Splits>
            <<<dim3(params.max_seqlen, 64, params.b), 256, 0, stream>>>(params, workspace, states);
    } else {
        flash::mls512_detail::mls512_split_merge<Splits>
            <<<dim3(params.max_seqlen, 32, params.b), 256, 0, stream>>>(params, workspace, states);
    }
}

template<int Splits, bool BufferQ>
void dispatch_decode512(const Flash_fwd_mla_params_dsa& params,
                        float* workspace, hipStream_t stream) {
    const bool linear_main = params.k_batch_stride == int64_t(params.page_block_size) * params.k_row_stride;
    const bool linear_extra = params.extra_topk == 0 ||
        params.extra_k_batch_stride == int64_t(params.extra_page_block_size) * params.extra_k_row_stride;
    if (params.extra_topk > 0) {
        if (linear_main && linear_extra) launch_decode512<Splits, BufferQ, true, true>(params, workspace, stream);
        else launch_decode512<Splits, BufferQ, true, false>(params, workspace, stream);
    } else {
        if (linear_main) launch_decode512<Splits, BufferQ, false, true>(params, workspace, stream);
        else launch_decode512<Splits, BufferQ, false, false>(params, workspace, stream);
    }
}

template<bool BufferQ>
void dispatch_decode_splits512(const Flash_fwd_mla_params_dsa& params,
                               float* workspace, int splits, hipStream_t stream) {
    if (splits == 128) dispatch_decode512<128, BufferQ>(params, workspace, stream);
    else if (splits == 64) dispatch_decode512<64, BufferQ>(params, workspace, stream);
    else if (splits == 32) dispatch_decode512<32, BufferQ>(params, workspace, stream);
    else if (splits == 16) dispatch_decode512<16, BufferQ>(params, workspace, stream);
    else if (splits == 8) dispatch_decode512<8, BufferQ>(params, workspace, stream);
    else if (splits == 4) dispatch_decode512<4, BufferQ>(params, workspace, stream);
    else if (splits == 2) dispatch_decode512<2, BufferQ>(params, workspace, stream);
    else throw std::runtime_error("Unsupported D512 decode split count");
}

}  // namespace

void run_resident512_decode(const Flash_fwd_mla_params_dsa& params,
                                  float* workspace, int splits, hipStream_t stream) {
    if (splits != resident512_decode_splits(params) || splits == 0) {
        throw std::runtime_error("Invalid D512 decode split count");
    }
    if (splits == 1) {
        auto one_split = params;
        one_split.num_splits = 1;
        run_resident512(one_split, stream);
        return;
    }
    if (workspace == nullptr) throw std::runtime_error("Missing D512 decode workspace");
    if (params.q_head_stride < 8192) dispatch_decode_splits512<true>(params, workspace, splits, stream);
    else dispatch_decode_splits512<false>(params, workspace, splits, stream);
}

void run_resident512_prefill(const SparseAttnFwdParams& params,
                                  float* workspace, int splits) {
    if (splits == 0 || splits != resident512_prefill_splits(params)) {
        throw std::runtime_error("Invalid split count for D512 prefill");
    }
    const auto kernel_params = detail::make_kernel_params(params);
    const auto stream = reinterpret_cast<hipStream_t>(params.stream);
    if (splits == 1) {
        run_resident512(kernel_params, stream);
        return;
    }
    if (workspace == nullptr) throw std::runtime_error("Missing D512 prefill workspace");
    if (splits == 128) dispatch_small512<128>(kernel_params, workspace, stream);
    else if (splits == 64) dispatch_small512<64>(kernel_params, workspace, stream,
        (params.num_sm == 64 || params.num_sm == 72) && params.s_q == 1);
    else if (splits == 32) dispatch_small512<32>(kernel_params, workspace, stream);
    else if (splits == 16) dispatch_small512<16>(kernel_params, workspace, stream);
    else if (splits == 8) dispatch_small512<8>(kernel_params, workspace, stream);
    else if (splits == 4) dispatch_small512<4>(kernel_params, workspace, stream);
    else if (splits == 2) dispatch_small512<2>(kernel_params, workspace, stream);
    else throw std::runtime_error("Unsupported split count for small D512 prefill");
}

}  // namespace gfx93::fwd::dsa_mls
