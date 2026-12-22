/*
MIT License

Copyright (c) 2025 DeepSeek

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
*/

#include "phase1_gfx936_reusewide.h"
#include "phase1_gfx936_reusewide.cuh"

namespace gfx93::fwd {

static __global__ __launch_bounds__(256,1) void gfx936_reusewide_prefill_kernel(
    SparseAttnFwdParams params) {
#if defined(__gfx936__)
    __shared__ int low_reuse[64] __attribute__((aligned(256)));
    if (threadIdx.x < 64) {
        const bool selected = reusewide936::r5_low_reuse(params);
        if (threadIdx.x == 0) low_reuse[0] = selected;
    }
    __syncthreads();
    if (low_reuse[0]) {
        reusewide936::r5_resident16_headpv_devfunc<512,true,false,true,true>(params);
        return;
    }
    KernelTemplate_B_H_64<512,true,false,true,true,false,false>::template devfunc<true,false,true>(params);
#endif
}

void run_fwd_phase1_reusewide_kernel(const SparseAttnFwdParams& params) {
    gfx936_reusewide_prefill_kernel<<<dim3(1, params.s_q), 256, 20480, params.stream>>>(params);
    KU_CHECK_KERNEL_LAUNCH();
}

}  // namespace gfx93::fwd
