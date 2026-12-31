#include "fwd.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string>

#include <hip/hip_runtime.h>

#include "dsa_mls/fwd.h"
#include "phase1.h"

namespace gfx93 {

namespace {

bool is_current_device_gfx938() {
    int device = 0;
    hipDeviceProp_t prop{};
    if (hipGetDevice(&device) != hipSuccess || hipGetDeviceProperties(&prop, device) != hipSuccess) {
        return false;
    }
    const std::string arch_name = prop.gcnArchName;
    return arch_name.substr(0, arch_name.find(':')) == "gfx938";
}

// QK-FP8 的 per-tensor 量化（amax → scale → e4m3）----
__device__ __forceinline__ float qk8_bf16_bits_to_float(uint16_t u) {
    return __uint_as_float(static_cast<uint32_t>(u) << 16);
}

// 行 r（0..rows-1）的元素 c 的地址偏移（元素为单位）：q 按 (s_q,h_q) 拆行，kv 的 h_kv=1
struct Qk8Src {
    const uint16_t* base;
    int rows, d;
    int rows_per_group;      // q: h_q；kv: rows（只有一组）
    long long group_stride;  // q: stride_q_s_q；kv: stride_kv_s_kv
    long long row_stride;    // q: stride_q_h_q；kv: 0（group 即行）
    __device__ __forceinline__ const uint16_t* row_ptr(int r) const {
        const int g = r / rows_per_group, h = r - g * rows_per_group;
        return base + g * group_stride + h * row_stride;
    }
};

__global__ void qk8_amax_kernel(Qk8Src src, unsigned int* amax_bits) {
    const long long n4 = static_cast<long long>(src.rows) * (src.d / 4);
    float m = 0.f;
    for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x; i < n4; i += (long long)gridDim.x * blockDim.x) {
        const int r = static_cast<int>(i / (src.d / 4));
        const int c = static_cast<int>(i - (long long)r * (src.d / 4)) * 4;
        const uint16_t* p = src.row_ptr(r) + c;
        m = fmaxf(m, fabsf(qk8_bf16_bits_to_float(p[0])));
        m = fmaxf(m, fabsf(qk8_bf16_bits_to_float(p[1])));
        m = fmaxf(m, fabsf(qk8_bf16_bits_to_float(p[2])));
        m = fmaxf(m, fabsf(qk8_bf16_bits_to_float(p[3])));
    }
    for (int off = 32; off > 0; off >>= 1) m = fmaxf(m, __shfl_xor(m, off));
    if ((threadIdx.x & 63) == 0) atomicMax(amax_bits, __float_as_uint(m));   // m >= 0，按位序等价于数值序
}

// slot 里原为 amax 的 float 位，就地改写为 scale = bf16 取整(amax/224)
__global__ void qk8_make_scale_kernel(float* slot) {
    float s = *slot / 224.0f;
    s = fmaxf(s, 1e-30f);
    uint32_t b = __float_as_uint(s);
    b = (b + 0x7FFFu + ((b >> 16) & 1u)) & 0xFFFF0000u;
    *slot = __uint_as_float(b);
}

__global__ void qk8_quant_kernel(Qk8Src src, uint8_t* dst, const float* scale_ptr) {
#if defined(__gfx938__)
    const float inv = 1.0f / *scale_ptr;
    const long long n4 = static_cast<long long>(src.rows) * (src.d / 4);
    for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x; i < n4; i += (long long)gridDim.x * blockDim.x) {
        const int r = static_cast<int>(i / (src.d / 4));
        const int c = static_cast<int>(i - (long long)r * (src.d / 4)) * 4;
        const uint16_t* p = src.row_ptr(r) + c;
        const float a0 = qk8_bf16_bits_to_float(p[0]) * inv, a1 = qk8_bf16_bits_to_float(p[1]) * inv;
        const float a2 = qk8_bf16_bits_to_float(p[2]) * inv, a3 = qk8_bf16_bits_to_float(p[3]) * inv;
        int32_t packed = 0;
        packed = __builtin_hcu_cvt_pk_fp8_f32(a0, a1, packed, false);   // 字节 0..1
        packed = __builtin_hcu_cvt_pk_fp8_f32(a2, a3, packed, true);    // 字节 2..3
        *reinterpret_cast<int32_t*>(dst + static_cast<long long>(r) * src.d + c) = packed;
    }
#endif
}

}  // namespace

namespace fwd {

void launch_qk_fp8_quant(const SparseAttnFwdParams& params) {
    hipStream_t stream = reinterpret_cast<hipStream_t>(params.stream);
    Qk8Src qs{reinterpret_cast<const uint16_t*>(params.q), params.s_q * params.h_q, params.d_qk,
              params.h_q, params.stride_q_s_q, params.stride_q_h_q};
    Qk8Src ks{reinterpret_cast<const uint16_t*>(params.kv), params.s_kv, params.d_qk,
              1, params.stride_kv_s_kv, 0};    // kv: 每行一组（h_kv=1）
    auto grid_for = [](const Qk8Src& s) {
        const long long n4 = static_cast<long long>(s.rows) * (s.d / 4);
        return dim3(static_cast<unsigned>(std::min<long long>((n4 + 255) / 256, 16384)));
    };
    const dim3 grid_q = grid_for(qs);
    const dim3 grid_k = grid_for(ks);
    const dim3 block(256);
    unsigned int* q_amax = reinterpret_cast<unsigned int*>(params.q_scale);
    unsigned int* k_amax = reinterpret_cast<unsigned int*>(params.k_scale);
    (void)hipMemsetAsync(params.q_scale, 0, sizeof(float), stream);
    (void)hipMemsetAsync(params.k_scale, 0, sizeof(float), stream);
    qk8_amax_kernel<<<grid_q, block, 0, stream>>>(qs, q_amax);
    qk8_amax_kernel<<<grid_k, block, 0, stream>>>(ks, k_amax);
    qk8_make_scale_kernel<<<1, 1, 0, stream>>>(params.q_scale);
    qk8_make_scale_kernel<<<1, 1, 0, stream>>>(params.k_scale);
    qk8_quant_kernel<<<grid_q, block, 0, stream>>>(qs, params.q8, params.q_scale);
    qk8_quant_kernel<<<grid_k, block, 0, stream>>>(ks, params.k8, params.k_scale);
}

}  // namespace fwd

void run_fwd_kernel(const SparseAttnFwdParams& params) {
    const bool disable_dsa_mls_prefill = std::getenv("FLASH_MLA_DISABLE_DSA_MLS_PREFILL") != nullptr;
    const bool enable_dsa_mls_prefill = is_current_device_gfx938();
    if (enable_dsa_mls_prefill && !disable_dsa_mls_prefill && gfx93::fwd::dsa_mls::should_run(params)) {
        gfx93::fwd::dsa_mls::run(params);
        return;
    }

    const bool have_topk_length = params.topk_length != nullptr;

    // Dispatch based on d_qk dimension and presence of topk_length
    if (params.d_qk == 512) {
        if (have_topk_length) {
            gfx93::fwd::run_fwd_phase1_kernel<512, true>(params);
        } else {
            gfx93::fwd::run_fwd_phase1_kernel<512, false>(params);
        }
    } else if (params.d_qk == 576) {
        if (have_topk_length) {
            gfx93::fwd::run_fwd_phase1_kernel<576, true>(params);
        } else {
            gfx93::fwd::run_fwd_phase1_kernel<576, false>(params);
        }
    } else {
        throw std::runtime_error("Unsupported d_qk value in sparse attention fwd kernel");
    }
}

}  // namespace gfx93
