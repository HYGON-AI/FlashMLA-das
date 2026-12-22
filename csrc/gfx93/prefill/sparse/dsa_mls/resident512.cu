#include "resident512.h"
#include "legacy/include/kernel_traits.h"
#include "legacy/include/intrinsic_mls_ds.h"
#include "mls_resident512_kernel.h"

namespace gfx93::fwd::dsa_mls {

namespace {

template<bool BufferQ>
void launch_resident512(const Flash_fwd_mla_params_dsa& params, hipStream_t stream) {
    const dim3 grid(params.seqlen_q / 64, 1, params.b);
    // Paged caches with no gaps have the same physical and logical row index.
    const bool linear_main = params.page_block_size <= 0
        || (params.k_batch_stride == int64_t(params.page_block_size) * params.k_row_stride
            && params.seqlen_k % params.page_block_size == 0);
    const bool linear_extra = params.extra_page_block_size <= 0
        || (params.extra_k_batch_stride == int64_t(params.extra_page_block_size) * params.extra_k_row_stride
            && params.extra_seqlen_k % params.extra_page_block_size == 0);
    const bool power2_main = linear_main || (params.page_block_size > 0
        && (params.page_block_size & (params.page_block_size - 1)) == 0);
    const bool power2_extra = linear_extra || (params.extra_page_block_size > 0
        && (params.extra_page_block_size & (params.extra_page_block_size - 1)) == 0);
    flash::mls512_detail::MlsPageDivisors page_divisors{};
    const bool has_extra = params.extra_topk > 0;
    const bool linear = linear_main && (!has_extra || linear_extra);
    const bool power2 = power2_main && (!has_extra || power2_extra);
    if (!linear && !power2) {
        page_divisors.main = hytlass::FastDivmod(params.page_block_size > 0
            ? params.page_block_size : 1);
        page_divisors.extra = hytlass::FastDivmod(params.extra_page_block_size > 0
            ? params.extra_page_block_size : 1);
    }
    if (!linear) {
        page_divisors.main_rows = params.page_block_size > 0
            ? params.k_batch_stride / params.k_row_stride : 0;
        page_divisors.extra_rows = has_extra && params.extra_page_block_size > 0
            ? params.extra_k_batch_stride / params.extra_k_row_stride : 0;
    }
    if (params.extra_topk > 0) {
        if (linear_main && linear_extra) {
            flash::mls512_detail::mls_resident512_kernel<true, true, BufferQ>
                <<<grid, 256, (has_extra && !linear && power2 ? 20736 : kResident512SmemBytes), stream>>>(params, page_divisors);
        } else if (power2_main && power2_extra) {
            flash::mls512_detail::mls_resident512_kernel<true, false, BufferQ, true>
                <<<grid, 256, (has_extra && !linear && power2 ? 20736 : kResident512SmemBytes), stream>>>(params, page_divisors);
        } else {
            flash::mls512_detail::mls_resident512_kernel<true, false, BufferQ>
                <<<grid, 256, (has_extra && !linear && power2 ? 20736 : kResident512SmemBytes), stream>>>(params, page_divisors);
        }
    } else {
        if (linear_main) {
            flash::mls512_detail::mls_resident512_kernel<false, true, BufferQ>
                <<<grid, 256, (has_extra && !linear && power2 ? 20736 : kResident512SmemBytes), stream>>>(params, page_divisors);
        } else if (power2_main) {
            flash::mls512_detail::mls_resident512_kernel<false, false, BufferQ, true>
                <<<grid, 256, (has_extra && !linear && power2 ? 20736 : kResident512SmemBytes), stream>>>(params, page_divisors);
        } else {
            flash::mls512_detail::mls_resident512_kernel<false, false, BufferQ>
                <<<grid, 256, (has_extra && !linear && power2 ? 20736 : kResident512SmemBytes), stream>>>(params, page_divisors);
        }
    }
}

}  // namespace

void run_resident512(const Flash_fwd_mla_params_dsa& params, hipStream_t stream) {
    // The buffer resource has a 14-bit byte stride; larger strides keep global loads.
    if (params.q_head_stride < 8192) {
        launch_resident512<true>(params, stream);
    } else {
        launch_resident512<false>(params, stream);
    }
}

}  // namespace gfx93::fwd::dsa_mls
