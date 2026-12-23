// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

#pragma once

#include "../../../../params.h"

namespace gfx93::fwd::dsa_mls {

bool can_run(const SparseAttnFwdParams& params);
bool should_run(const SparseAttnFwdParams& params);
bool can_run_qk_fp8(const SparseAttnFwdParams& params);
void run(const SparseAttnFwdParams& params);
int resident512_prefill_splits(const SparseAttnFwdParams& params);
void run_resident512_prefill(const SparseAttnFwdParams& params,
                                  float* workspace, int splits);

}  // namespace gfx93::fwd::dsa_mls
