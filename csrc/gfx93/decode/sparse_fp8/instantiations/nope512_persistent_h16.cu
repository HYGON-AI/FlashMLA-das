// GLM-5.3-Flash 生产路径：TP8 下每卡 8 个真实 q 头，pad 到 16。
// BLOCK_M=16 → NUM_M_BLOCKS=1，KV 每 token 只读一遍（528 B），是这条路的性能关键。
#include "../splitkv_mla.cuh"

namespace gfx93::decode::sparse_fp8 {

template void run_flash_splitkv_mla_fp8_sparse_kernel<ModelType::NOPE512, 16>(const SparseAttnDecodeParams &params);
template void run_flash_fixed_splitkv_mla_fp8_sparse_kernel<ModelType::NOPE512, 16>(const SparseAttnDecodeParams &params);

}
