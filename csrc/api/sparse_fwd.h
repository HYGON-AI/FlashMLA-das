#pragma once

#include <cmath>
#include <cstdlib>

#include "common.h"

#include "params.h"

#include "gfx9/decode/combine/combine_bf16_dsa.h"
#include "gfx93/prefill/sparse/dsa_mls/fwd.h"
#include "msa128.h"
#include "gfx93/prefill/sparse/phase1.h"
#include "gfx93/prefill/sparse/phase1_gfx936_reusewide.h"


enum class FwdFeatures : int {
    HEAD_16,
    HEAD_32,
    HEAD_64,
    HEAD_128,

    HEAD_DIM_576,
    HEAD_DIM_512,

    ATTN_SINK,
    SINK_LSE,
    TOPK_LENGTH
};

class FwdImplBase : public ImplBase<
    SparseAttnFwdParams,
    FwdFeatures
> {};

class Fwd_Sm90_Impl : public FwdImplBase {
public:
    explicit Fwd_Sm90_Impl(bool enable_dsa_mls_prefill)
        : enable_dsa_mls_prefill_(enable_dsa_mls_prefill) {}

    DECLARE_SUPPORTED_FEATURES(
        FwdFeatures::HEAD_16,
        FwdFeatures::HEAD_32,
        FwdFeatures::HEAD_64,
        FwdFeatures::HEAD_128,
        FwdFeatures::HEAD_DIM_512,
        FwdFeatures::HEAD_DIM_576,
        FwdFeatures::ATTN_SINK,
        FwdFeatures::SINK_LSE,
        FwdFeatures::TOPK_LENGTH
    )

protected:
    void run_(const SparseAttnFwdParams &params, const std::vector<FeatureT> &required_features) override {
        const bool disable_dsa_mls_prefill = std::getenv("FLASH_MLA_DISABLE_DSA_MLS_PREFILL") != nullptr;
        if (enable_dsa_mls_prefill_ &&
            !disable_dsa_mls_prefill &&
            ((std::getenv("FLASH_MLA_FORCE_DSA_MLS_PREFILL") != nullptr && gfx93::fwd::dsa_mls::can_run(params)) ||
             gfx93::fwd::dsa_mls::should_run(params))) {
            gfx93::fwd::dsa_mls::run(params);
            return;
        }

        DISPATCH_HEAD_DIM(params.d_qk, HEAD_DIM_QK, [&]() {
            DISPATCH_BOOLEAN_FLAG(params.topk_length != nullptr, HAVE_TOPK_LENGTH, [&]() {
                gfx93::fwd::run_fwd_phase1_kernel<HEAD_DIM_QK, HAVE_TOPK_LENGTH>(params);
            });
        });
    }

private:
    bool enable_dsa_mls_prefill_;
};

static std::vector<at::Tensor> sparse_attn_prefill_interface(
    const at::Tensor &q,
    const at::Tensor &kv,
    const at::Tensor &indices,
    float sm_scale,
    int d_v,
    const std::optional<at::Tensor> &attn_sink,
    const std::optional<at::Tensor> &topk_length,
    const std::optional<at::Tensor> &v = std::nullopt,
    const std::optional<at::Tensor> &q_scale = std::nullopt,
    const std::optional<at::Tensor> &k_scale = std::nullopt,
    const std::optional<at::Tensor> &v_scale = std::nullopt,
    const std::optional<at::Tensor> &p_scale = std::nullopt
) {
    using bf16 = hytlass::bfloat16_t;
    
    Arch arch = Arch();
    if (!(arch.is_gfx93x() || arch.is_gfx92x())) {
        TORCH_CHECK(false, "Sparse prefill MLA is only supported on gfx928, gfx92a, gfx936 or gfx938 architecture");
    }
    KU_CHECK_NDIM(q, 3);
    KU_CHECK_NDIM(kv, 3);
    KU_CHECK_NDIM(indices, 3);
    KU_CHECK_NDIM(attn_sink, 1);
    KU_CHECK_NDIM(topk_length, 1);

    int s_q = q.size(0);
    int s_kv = kv.size(0);
    int h_q = q.size(1);
    int h_kv = kv.size(1);
    int d_qk = q.size(2);
    int topk = indices.size(2);
    bool have_topk_length = topk_length.has_value();

    // MSA 128 / 128 is the only shape admitted on top of the DSA sizes.
    const bool is_msa128 = d_qk == 128 && d_v == 128;
    TORCH_CHECK(d_qk == 576 || d_qk == 512 || is_msa128, "Invalid d_qk: ", d_qk);
    TORCH_CHECK(d_v == 512 || is_msa128, "Invalid d_v", d_v);
    TORCH_CHECK(is_msa128 == (d_qk == 128), "d_qk=128 must pair with d_v=128");
    
    KU_CHECK_DEVICE(q);
    KU_CHECK_DEVICE(kv);
    KU_CHECK_DEVICE(indices);
    KU_CHECK_DEVICE(attn_sink);
    KU_CHECK_DEVICE(topk_length);
    
    const at::Tensor& v_tensor = v.has_value() ? *v : kv;
    const bool is_fp8 = q.scalar_type() == at::kFloat8_e4m3fn;
    if (is_fp8) {
        TORCH_CHECK(is_msa128, "fp8 sparse prefill is only supported for MSA 128/128");
        TORCH_CHECK(kv.scalar_type() == at::kFloat8_e4m3fn && v_tensor.scalar_type() == at::kFloat8_e4m3fn,
                    "fp8 sparse prefill requires kv and v float8_e4m3fn");
        TORCH_CHECK(q_scale.has_value() && k_scale.has_value() && v_scale.has_value(),
                    "fp8 sparse prefill requires q_scale, k_scale, v_scale");
    } else {
        KU_CHECK_DTYPE(q, torch::kBFloat16);
        KU_CHECK_DTYPE(kv, torch::kBFloat16);
        KU_CHECK_DTYPE(v, torch::kBFloat16);
    }
    KU_CHECK_DTYPE(indices, torch::kInt32);
    KU_CHECK_DTYPE(attn_sink, torch::kFloat32);
    KU_CHECK_DTYPE(topk_length, torch::kInt32);
    
    KU_CHECK_SHAPE(q, s_q, h_q, d_qk);
    KU_CHECK_SHAPE(kv, s_kv, h_kv, d_qk);
    KU_CHECK_SHAPE(indices, s_q, h_kv, topk);
    KU_CHECK_SHAPE(attn_sink, h_q);
    KU_CHECK_SHAPE(topk_length, s_q);
    
    KU_CHECK_LAST_DIM_CONTIGUOUS(q);
    KU_CHECK_LAST_DIM_CONTIGUOUS(kv);
    KU_CHECK_LAST_DIM_CONTIGUOUS(indices);
    KU_CHECK_LAST_DIM_CONTIGUOUS(attn_sink);
    KU_CHECK_LAST_DIM_CONTIGUOUS(topk_length);
    
    // Allocate results and buffers
    at::cuda::CUDAGuard device_guard{(char)q.get_device()};
    auto opts = q.options();
    // MSA fp8 accumulates in fp32 and writes bf16 O / fp32 lse. Sizing the
    // buffers from q's fp8 dtype would halve them and the kernel writes past
    // the end. DSA / dense keep q's dtype.
    if (is_fp8) {
        opts = opts.dtype(torch::kBFloat16);
    }

    at::Tensor out = torch::empty({s_q, h_q, d_v}, opts);
    at::Tensor lse = torch::empty({s_q, h_q}, opts.dtype(torch::kFloat));
    at::Tensor max_logits = torch::empty({s_q, h_q}, opts.dtype(torch::kFloat));
    KU_CHECK_CONTIGUOUS(out);
    KU_CHECK_CONTIGUOUS(lse);
    KU_CHECK_CONTIGUOUS(max_logits);
    if (s_q == 0) {
        return {out, max_logits, lse};
    }
    bool print_param = false;
    if (const char* val = std::getenv("FLASH_MLA_PRINT_PARAM")) {
        print_param = (std::string(val) == "1");
    }
    if (print_param) {
        fprintf(stderr, "[FlashMLA] [sparse_attn_prefill_interface] [%s] "
            "s_q = %d s_kv = %d h_q = %d h_kv = %d d_qk = %d "
            "topk = %d have_topk_length = %d \n",
            arch.archName.c_str(), 
            s_q, s_kv, h_q, h_kv, d_qk,
            topk, have_topk_length
        );
    }
    // MSA Stage3: self-contained entry, returns false for non-MSA shapes so the
    // DSA routing below is reached unchanged.
    if (is_msa128) {
        msa128::stage3::PrefillArgs msa_args{
            q, kv, v_tensor, indices, sm_scale, d_v, attn_sink, topk_length,
            q_scale, k_scale, v_scale, p_scale, out, max_logits, lse};
        if (msa128::stage3::prefill(msa_args)) {
            return {out, max_logits, lse};
        }
    }

    SparseAttnFwdParams params = {
        s_q, s_kv, h_q, h_kv, d_qk, d_v, topk,
        sm_scale, sm_scale * LOG_2_E,

        (bf16*)q.data_ptr(),
        (bf16*)kv.data_ptr(),
        (int*)indices.data_ptr(),
        ku::get_optional_tensor_ptr<float>(attn_sink),
        ku::get_optional_tensor_ptr<int>(topk_length),

        int64_stride_to_int(q.stride(0)), int64_stride_to_int(q.stride(1)),
        int64_stride_to_int(kv.stride(0)), int64_stride_to_int(kv.stride(1)),
        int64_stride_to_int(indices.stride(0)), int64_stride_to_int(indices.stride(1)),

        (bf16*)out.data_ptr(),
        (float*)max_logits.data_ptr(),
        (float*)lse.data_ptr(),

        arch.num_sms,
        at::cuda::getCurrentCUDAStream().stream(),

        0, 0, 0, 0, 0,
        nullptr,
        nullptr,
        0, 0,
        0, 0, 0,
        false
    };

    const int resident512_splits = arch.is_gfx938() &&
        std::getenv("FLASH_MLA_DISABLE_DSA_MLS_PREFILL") == nullptr
        ? gfx93::fwd::dsa_mls::resident512_prefill_splits(params) : 0;
    if (resident512_splits != 0) {
        at::Tensor workspace;
        float* workspace_ptr = nullptr;
        if (resident512_splits > 1) {
            workspace = torch::empty(
                {int64_t(resident512_splits) * s_q * (64 * 512 + 64 * 2)},
                opts.dtype(torch::kFloat));
            workspace_ptr = workspace.data_ptr<float>();
        }
        gfx93::fwd::dsa_mls::run_resident512_prefill(
            params, workspace_ptr, resident512_splits);
        return {out, max_logits, lse};
    }

    const bool disable_small_d576_splitkv = std::getenv("FLASH_MLA_DISABLE_PREFILL_SPLITKV_SMALL") != nullptr;
    const bool use_small_d512_splitkv = (
        !disable_small_d576_splitkv && arch.is_gfx936() &&
        s_q > 0 && s_q <= 32 && h_q == 64 && h_kv == 1 &&
        d_qk == 512 && d_v == 512 && topk == 640 &&
        sm_scale > 0.0f && std::isfinite(sm_scale) &&
        attn_sink.has_value() && topk_length.has_value() &&
        params.stride_q_h_q > 0 && params.stride_q_h_q < 8192 &&
        params.stride_kv_s_kv > 0 && params.stride_kv_s_kv < 8192
    );
    if (use_small_d512_splitkv) {
        const int partition = s_q <= 4 ? 64 : (s_q <= 16 ? 128 : 320);
        const int splits = (topk + partition - 1) / partition;
        at::Tensor lse_accum = torch::empty({splits, s_q, h_q}, opts.dtype(torch::kFloat));
        at::Tensor max_accum = torch::empty_like(lse_accum);
        at::Tensor out_accum = torch::empty({splits, s_q, h_q, d_v}, opts.dtype(torch::kFloat));
        params.split_b = 1;
        params.split_num_splits = splits;
        params.split_partition_size = partition;
        params.split_lse_accum = lse_accum.data_ptr<float>();
        params.split_o_accum = out_accum.data_ptr<float>();
        params.split_stride_lse_accum_split = int64_stride_to_int(lse_accum.stride(0));
        params.split_stride_lse_accum_s_q = int64_stride_to_int(lse_accum.stride(1));
        params.split_stride_o_accum_split = int64_stride_to_int(out_accum.stride(0));
        params.split_stride_o_accum_s_q = int64_stride_to_int(out_accum.stride(1));
        params.split_stride_o_accum_h_q = int64_stride_to_int(out_accum.stride(2));
        gfx93::fwd::run_fwd_phase1_small_d512_kernel(params, max_accum.data_ptr<float>());
        return {out, max_logits, lse};
    }
    const bool use_small_d576_splitkv = (
        !disable_small_d576_splitkv &&
        arch.is_gfx936() &&
        s_q <= 48 &&
        h_kv == 1 &&
        (h_q == 64 || h_q == 128) &&
        d_qk == 576 &&
        d_v == 512 &&
        topk == 2048 &&
        !attn_sink.has_value() &&
        !topk_length.has_value()
    );
    if (use_small_d576_splitkv) {
        constexpr int requested_num_splits = 2;
        int split_partition_size = (topk + requested_num_splits - 1) / requested_num_splits;
        split_partition_size = std::max(64, split_partition_size);
        split_partition_size = ((split_partition_size + 63) / 64) * 64;

        at::Tensor lse_accum = torch::empty({requested_num_splits, s_q, h_q}, opts.dtype(torch::kFloat));
        at::Tensor out_accum = torch::empty({requested_num_splits, s_q, h_q, d_v}, opts.dtype(torch::kFloat));
        params.split_b = 1;
        params.split_num_splits = requested_num_splits;
        params.split_partition_size = split_partition_size;
        params.split_stride_q_b = 0;
        params.split_stride_indices_b = 0;
        params.split_lse_accum = lse_accum.data_ptr<float>();
        params.split_o_accum = out_accum.data_ptr<float>();
        params.split_stride_lse_accum_split = int64_stride_to_int(lse_accum.stride(0));
        params.split_stride_lse_accum_s_q = int64_stride_to_int(lse_accum.stride(1));
        params.split_stride_o_accum_split = int64_stride_to_int(out_accum.stride(0));
        params.split_stride_o_accum_s_q = int64_stride_to_int(out_accum.stride(1));
        params.split_stride_o_accum_h_q = int64_stride_to_int(out_accum.stride(2));
        params.split_decode_c_load = false;

        gfx93::fwd::run_fwd_phase1_splitkv_kernel<576, false>(params);

        CombineParams combine_params = {
            1, s_q, h_q, d_v,

            (float*)lse.data_ptr(),
            out.data_ptr(),
            s_q * h_q, int64_stride_to_int(lse.stride(0)),
            s_q * h_q * d_v, int64_stride_to_int(out.stride(0)), int64_stride_to_int(out.stride(1)),

            lse_accum.data_ptr<float>(),
            out_accum.data_ptr<float>(),
            int64_stride_to_int(lse_accum.stride(0)), int64_stride_to_int(lse_accum.stride(1)),
            int64_stride_to_int(out_accum.stride(0)), int64_stride_to_int(out_accum.stride(1)), int64_stride_to_int(out_accum.stride(2)),

            nullptr,
            nullptr,
            requested_num_splits,

            nullptr,
            at::cuda::getCurrentCUDAStream().stream(),

            true,
            requested_num_splits,
            nullptr,
            0
        };
        gfx9::decode::bf16_dsa::run_flash_mla_combine_kernel<hytlass::bfloat16_t>(combine_params);
        return {out, max_logits, lse};
    }

    // dsa_mls + QK-FP8（运行期开关 FLASH_MLA_DSA_FP8_QK=1，默认关）。
    at::Tensor q8_buf, k8_buf, fp8_scales;
    {
        const char* fp8_env = std::getenv("FLASH_MLA_DSA_FP8_QK");
        const bool want_fp8 = fp8_env != nullptr && std::string(fp8_env) == "1";
        const bool debug_fp8 = std::getenv("FLASH_MLA_DSA_FP8_DEBUG") != nullptr;
        const bool qk_shape_ok = (want_fp8 || debug_fp8) && gfx93::fwd::dsa_mls::can_run_qk_fp8(params);
        if (debug_fp8) {
            fprintf(stderr, "[FP8_DEBUG] want=%d arch=%s gfx938=%d disable_dsa=%d d_qk=%d topk=%d s_kv=%d sink=%d tl=%d qk_shape_ok=%d\n",
                (int)want_fp8, arch.archName.c_str(), (int)arch.is_gfx938(),
                (int)(std::getenv("FLASH_MLA_DISABLE_DSA_MLS_PREFILL") != nullptr),
                d_qk, topk, s_kv, (int)attn_sink.has_value(), (int)topk_length.has_value(),
                (int)qk_shape_ok);
        }
        if (want_fp8 && arch.is_gfx938() &&
            std::getenv("FLASH_MLA_DISABLE_DSA_MLS_PREFILL") == nullptr &&
            d_qk == 576 && topk == 2048 && s_kv >= topk &&
            !topk_length.has_value() &&
            qk_shape_ok) {
            q8_buf = torch::empty({(int64_t)s_q * h_q, d_qk}, opts.dtype(torch::kUInt8));
            k8_buf = torch::empty({s_kv, d_qk}, opts.dtype(torch::kUInt8));
            fp8_scales = torch::zeros({2}, opts.dtype(torch::kFloat));
            params.q8 = q8_buf.data_ptr<uint8_t>();
            params.k8 = k8_buf.data_ptr<uint8_t>();
            params.q_scale = fp8_scales.data_ptr<float>();
            params.k_scale = fp8_scales.data_ptr<float>() + 1;
            gfx93::fwd::launch_qk_fp8_quant(params);
        }
    }

    const bool use_gfx936_reusewide = (
        std::getenv("FLASH_MLA_DISABLE_PREFILL_REUSEWIDE") == nullptr &&
        arch.is_gfx936() && params.s_q >= 512 &&
        params.h_q == 64 && params.h_kv == 1 &&
        params.d_qk == 512 && params.d_v == 512 && params.topk == 640 &&
        params.attn_sink != nullptr && params.topk_length != nullptr &&
        params.split_b == 0 && !params.split_decode_c_load &&
        gfx93::fwd::reusewide936::positive_finite_scale(params.sm_scale) &&
        gfx93::fwd::reusewide936::positive_finite_scale(params.sm_scale_div_log2) &&
        params.stride_q_h_q > 0 && params.stride_q_h_q < 8192 &&
        params.stride_kv_s_kv > 0 && params.stride_kv_s_kv < 8192
    );
    if (use_gfx936_reusewide) {
        gfx93::fwd::run_fwd_phase1_reusewide_kernel(params);
        return {out, max_logits, lse};
    }

    std::vector<FwdFeatures> required_features;
    if (h_q <= 16) {
        required_features.push_back(FwdFeatures::HEAD_16);
    } else if (h_q == 32) {
        required_features.push_back(FwdFeatures::HEAD_32);
    } else if (h_q == 64) {
        required_features.push_back(FwdFeatures::HEAD_64);
    } else if (h_q == 128) {
        required_features.push_back(FwdFeatures::HEAD_128);
    } else {
        TORCH_CHECK(false, "Unsupported h_q: ", h_q);
    }
    if (d_qk == 576) {
        required_features.push_back(FwdFeatures::HEAD_DIM_576);
    } else if (d_qk == 512) {
        required_features.push_back(FwdFeatures::HEAD_DIM_512);
    } else {
        TORCH_CHECK(false, "Unsupported d_qk: ", d_qk);
    }
    if (attn_sink.has_value()) {
        required_features.push_back(FwdFeatures::ATTN_SINK);
    }
    if (have_topk_length) {
        required_features.push_back(FwdFeatures::TOPK_LENGTH);
    }

    if (arch.is_gfx93x() || arch.is_gfx92x()) {
        Fwd_Sm90_Impl fwd_impl(arch.is_gfx938());
        fwd_impl.run(params, required_features);
    } else {
        TORCH_CHECK(false, "Unsupported architecture");
    }

    return {out, max_logits, lse};
}
