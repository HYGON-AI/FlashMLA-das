#pragma once

#include "hytlass_ext.h"

#include <hytlass/numeric_types.h>
#include <hytlass/arch/barrier.h>
#include <hute/tensor.hpp>
#include <kerutils/kerutils.cuh>
#include <tuple>

#include "defines.h"
#include "params.h"
#include "kv_format_rope_fp8.h"

using namespace hute;

namespace gfx93::decode::sparse_fp8 {

template<ModelType MODEL_TYPE, int NUM_HEADS, bool HAVE_TOPK_LENGTH>
class KernelTemplate {
public:

    static_assert(NUM_HEADS == 64 || NUM_HEADS == 128 || NUM_HEADS == 32 || NUM_HEADS == 16);
    // todo only support tp8
    static constexpr int BLOCK_M = 16;
    static constexpr int NUM_M_BLOCKS = NUM_HEADS / BLOCK_M;
    static constexpr bool Is_causal = false;

    // Format classes. V32 family: 576 dims (512 NoPE + 64 RoPE).
    static constexpr bool IS_V32_LIKE = MODEL_TYPE == ModelType::V32
        || MODEL_TYPE == ModelType::V32_ROPE_FP8;
    static constexpr bool IS_ROPE_FP8 = MODEL_TYPE == ModelType::V32_ROPE_FP8;

    // MODEL1 family: 512 dims (448 NoPE + 64 RoPE); two variants also quantize RoPE.
    static constexpr bool IS_MODEL1_ROPE_FP8 = MODEL_TYPE == ModelType::MODEL1_ROPE_FP8;
    static constexpr bool IS_M1_E8M0 = MODEL_TYPE == ModelType::MODEL1_ROPE_E8M0;
    static constexpr bool IS_M1_ROPE_QUANT = IS_MODEL1_ROPE_FP8 || IS_M1_E8M0;
    static constexpr bool IS_MODEL1 = MODEL_TYPE == ModelType::MODEL1
        || IS_MODEL1_ROPE_FP8 || IS_M1_E8M0;

    static constexpr int HEAD_DIM_K = IS_V32_LIKE ? 576 : 512;
    static constexpr int HEAD_DIM_V = 512;
    static constexpr int HEAD_DIM_ROPE = 64;
    static constexpr int HEAD_DIM_NOPE = HEAD_DIM_K - HEAD_DIM_ROPE;
    static_assert(!IS_ROPE_FP8 || rope_fp8::kNoPeBytes == HEAD_DIM_NOPE);
    static_assert(!IS_M1_ROPE_QUANT || model1_rope_fp8::kNoPeBytes == HEAD_DIM_NOPE);

    // V32: 4. V32_ROPE_FP8: 5 (4 NoPE + 1 RoPE). MODEL1 family: 8 (7 e8m0 NoPE + 1 RoPE slot).
    static constexpr int NUM_SCALES = MODEL_TYPE == ModelType::V32 ? 4
        : (IS_ROPE_FP8 ? rope_fp8::kLaneScales : 8);
    static_assert(!IS_ROPE_FP8 || NUM_SCALES == rope_fp8::kLaneScales);

    // Slot 7 is padding in MODEL1 and holds the RoPE scale in both quantized variants.
    static constexpr int ROPE_SCALE_SLOT_M1 = model1_rope_fp8::kNoPeScales;
    static_assert(!IS_M1_ROPE_QUANT || ROPE_SCALE_SLOT_M1 == model1_rope_e8m0::kRopeScaleOff);

    static constexpr int M1_ROPE_OFF = IS_M1_E8M0 ? model1_rope_e8m0::kRopeOff
                                                  : model1_rope_fp8::kRopeOff;
    static_assert(!IS_M1_ROPE_QUANT || M1_ROPE_OFF == 448);

    // Per-token strides. Pure format constants: is_extra only swaps the base pointer and
    // the block stride, the in-page layout is the same for the main and the extra cache.
    static constexpr int M1_DATA_STRIDE = IS_M1_ROPE_QUANT
        ? model1_rope_fp8::kDataBytes
        : (HEAD_DIM_NOPE + HEAD_DIM_ROPE * 2);
    static constexpr int M1_SCALE_STRIDE = IS_M1_E8M0
        ? model1_rope_e8m0::kScaleRowBytes
        : (IS_MODEL1_ROPE_FP8 ? model1_rope_fp8::kScaleRowBytes : NUM_SCALES);
    static_assert(!IS_M1_ROPE_QUANT || M1_DATA_STRIDE == 512);
    static_assert(!IS_M1_ROPE_QUANT || NUM_SCALES == 8);
    static_assert(!IS_MODEL1_ROPE_FP8 || M1_SCALE_STRIDE == 16);
    static_assert(!IS_M1_E8M0 || M1_SCALE_STRIDE == 8);

    static constexpr int NUM_THREADS = 256;
    static constexpr int TOPK_BLOCK_SIZE = 64;

    typedef unsigned int __hip_fp8x4_storage_t;
    typedef unsigned short int __hip_fp8x2_storage_t;
    typedef unsigned char __hip_fp8_storage_t;
    typedef __fp16 __fp16x8_t __attribute__((ext_vector_type(8)));
    typedef __fp16 __fp16x4_t __attribute__((ext_vector_type(4)));

    union Fp8_storage {
        __fp16x8_t data_128;
        // V32_ROPE_FP8 / MODEL1_ROPE_FP8 / MODEL1_ROPE_E8M0：RoPE 的 16 个 e4m3（16 B，16-B 对齐）
        // 按 16 B 向量装载后，再按 fp8 别名交给 dequant_fp8_to_bf16；与 data_128 同宽，
        // 不改变 union/PfKV 的大小。
        uint32x4_t data_128_raw;
        __hip_fp8x4_storage_t fp8_array[4];
    };
    static_assert(sizeof(Fp8_storage) == sizeof(__fp16x8_t), "Fp8_storage must keep the 16 B vector width");

    union bf16_storage {
        uint32x4_t data_128;
        uint16_t data_array[8];
    };

    // 一个 topk block 的 K/V 载荷（寄存器）。
    // rope1 只在 bf16 RoPE 的格式（V32 / MODEL1）使用；三种 RoPE 量化格式
    //（V32_ROPE_FP8 / MODEL1_ROPE_FP8 / MODEL1_ROPE_E8M0）都走 rope0 的 16 B fp8 别名
    //（不新增成员，V32/MODEL1 实例的 PfKV 布局与大小不变）。
    struct PfKV {
        Fp8_storage kA[4];      // k_idx 4..7 (dims 256..511)
        Fp8_storage kB[4];      // k_idx 0..3 (dims 0..255)
        bf16_storage rope0, rope1;
        float scales[NUM_SCALES];
    };

    // 本次请求的调度信息
    struct MainloopArgs {
        int start_block_idx, end_block_idx;
        bool is_no_split;

        // The following fields are only valid for the MODEL1 family
        // (MODEL1 / MODEL1_ROPE_FP8 / MODEL1_ROPE_E8M0)
        int topk_length, extra_topk_length, num_orig_kv_blocks;
    };

    using elem_type = hytlass::bfloat16_t;
    using MMA_Atom_Arch = std::conditional_t<
        std::is_same_v<elem_type, hytlass::half_t>,
        MMA_Atom<flash_mla::hytlass_ext::GFX928_16x16x64_F32F16F16F32_NT>,
        MMA_Atom<flash_mla::hytlass_ext::GFX928_16x16x64_F32BF16BF16F32_NT>
    >;
    static constexpr int kNWarps = 4;
    using ValLayoutMNK = Layout<Shape<_1, _1, _1>>;
    using TiledMma = TiledMMA<
        MMA_Atom_Arch,
        Layout<Shape<_1, Int<kNWarps>, _1>>>;

    using MMA_Atom_Arch_16_16_32 = std::conditional_t<
        std::is_same_v<elem_type, hytlass::half_t>,
        MMA_Atom<flash_mla::hytlass_ext::GFX928_16x16x32_F32F16F16F32_NN>,
        MMA_Atom<flash_mla::hytlass_ext::GFX928_16x16x32_F32BF16BF16F32_NN>
    >;
    using TiledMma_16_16_32 = TiledMMA<
        MMA_Atom_Arch_16_16_32,
        Layout<Shape<_1, Int<kNWarps>, _1>>>;

    using MMA_Atom_Arch_16x32_NT = std::conditional_t<
        std::is_same_v<elem_type, hytlass::half_t>,
        MMA_Atom<flash_mla::hytlass_ext::GFX928_16x32x16_F32F16F16F32_NT>,
        MMA_Atom<flash_mla::hytlass_ext::GFX928_16x32x16_F32BF16BF16F32_NT>
    >;
    using TiledMma_O = TiledMMA<
        MMA_Atom_Arch_16x32_NT,
        Layout<Shape<_1, Int<kNWarps>, _1>>>;

    using SmemLayoutAtomK = decltype(composition(
        Swizzle<3, 3, 3>{},
        Layout<Shape<Int<8>, Int<32>>, Stride<Int<32>, _1>>{}));
    using SmemLayoutK = decltype(tile_to_shape(
        SmemLayoutAtomK{},
        Shape<Int<TOPK_BLOCK_SIZE>, Int<8 * 32>>{}));

    using SmemLayoutAtomV = SmemLayoutAtomK;   
    using SmemLayoutV = decltype(tile_to_shape(
        SmemLayoutAtomV{},
        Shape<Int<TOPK_BLOCK_SIZE>, Int<512>>{}));

    using SmemLayoutVtransposed = decltype(
        composition(SmemLayoutV{}, make_layout(Shape<Int<512>, Int<TOPK_BLOCK_SIZE>>{}, GenRowMajor{})));

    using SmemLayoutAtomP = Layout<Shape<Int<4*16*16>>, Stride<Int<1>>>;
    using SmemLayoutP = decltype(tile_to_shape(
        SmemLayoutAtomP{},
        Shape<Int<4*16*16>>{}));
    using SmemLayoutRow = Layout<Shape<_128>, Stride<_1>>; 

    using Element = hytlass::bfloat16_t;
    using ElementAccum = float;
    struct SharedMemoryPlan {
        union {
            struct {
                hute::array_aligned<Element, hute::cosize_v<SmemLayoutV>> smem_v;
            };
            struct {
                // cute::array_aligned<typename Kernel_traits::Element, cute::cosize_v<typename Kernel_traits::SmemLayoutV_tmp>> smem_v_tmp;  // Double buffer
                hute::array_aligned<Element, hute::cosize_v<SmemLayoutP>> smem_p;
                hute::array_aligned<ElementAccum, hute::cosize_v<SmemLayoutRow>> smem_row_sum;
                hute::array_aligned<ElementAccum, hute::cosize_v<SmemLayoutRow>> smem_row_max;

            };
        };
    };

    static __device__ __forceinline__ std::tuple<Element, Element, Element, Element>
    dequant_fp8_to_bf16(const Fp8_storage& data0, float kv_scale, int idx);

    static __device__ __forceinline__ PfKV
    issue_kv_loads(const SparseAttnDecodeParams& params, int token_index, int col_idx, bool is_extra);

    static __device__ __forceinline__ void
    lds_direct_copy_q(const Element* q_ptr, const SparseAttnDecodeParams& params, Element* s_q,
                    int head_block_idx, int lane_idx, int warp_idx, int k_idx, int offset_k);

    static __device__ __forceinline__ MainloopArgs
    get_cur_req_info(const SparseAttnDecodeParams& params, const DecodingSchedMeta& sched_meta, int batch_idx);

    static __device__ __forceinline__ uint16_t
    float2bf16(float s);

    static __device__ __forceinline__ void
    compute_attn_1rowblock_splitkv_sparse_mla_fp8(const SparseAttnDecodeParams &params, const DecodingSchedMeta& sched_meta, int batch_idx);

    static __device__ __forceinline__ void
    devfunc(const SparseAttnDecodeParams &params);

    static __device__ __forceinline__ void
    devfunc_fixed_split(const SparseAttnDecodeParams &params);

    static void run(const SparseAttnDecodeParams &params);

    static void run_fixed_split(const SparseAttnDecodeParams &params);

};

}  // namespace gfx93::decode::sparse_fp8
