// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

#include "flash_fwd_mla_kernel_fp8.h"

template void run_mha_fwd_splitkv_mla_fp8<hytlass::float_e4m3_t,hytlass::bfloat16_t,576>(Flash_fwd_mla_params &params, cudaStream_t stream, bool is_with_cat);
// GLM-5.3 flash：d_qk == d_v == 512（无 rope 尾）。
// 原实现只实例化 576（DeepSeek DSA / V4.1），而 API 层已允许 512。
template void run_mha_fwd_splitkv_mla_fp8<hytlass::float_e4m3_t,hytlass::bfloat16_t,512>(Flash_fwd_mla_params &params, cudaStream_t stream, bool is_with_cat);
