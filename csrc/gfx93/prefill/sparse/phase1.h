#pragma once

#include "../../../params.h"

namespace gfx93::fwd {

void run_fwd_phase1_small_d512_kernel(const SparseAttnFwdParams& params, float* partial_maximum);

template<int D_QK, bool HAVE_TOPK_LENGTH>
void run_fwd_phase1_kernel(const SparseAttnFwdParams& params);

template<int D_QK, bool HAVE_TOPK_LENGTH>
void run_fwd_phase1_c_load_kernel(const SparseAttnFwdParams& params);

template<int D_QK, bool HAVE_TOPK_LENGTH>
void run_fwd_phase1_splitkv_kernel(const SparseAttnFwdParams& params);

// 把 params.q / params.kv 量化为 e4m3 连续副本。调用方需先分配 params.q8([s_q*h_q,d_qk] uint8)、params.k8([s_kv,d_qk] uint8) 与 q/k scale。
void launch_qk_fp8_quant(const SparseAttnFwdParams& params);

}
