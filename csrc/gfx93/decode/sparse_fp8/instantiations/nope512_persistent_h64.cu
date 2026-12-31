// GLM-5.3-Flash: 512 维 latent、无 rope 段的 fp8 sparse decode（KV 行宽 528 B）
// 复用 V32 的 kernel 路径，rope 相关的 load/score 在 KernelTemplate 里按 IS_NOPE512 编译期剔除。
#include "../splitkv_mla.cuh"

namespace gfx93::decode::sparse_fp8 {

template void run_flash_splitkv_mla_fp8_sparse_kernel<ModelType::NOPE512, 64>(const SparseAttnDecodeParams &params);
template void run_flash_fixed_splitkv_mla_fp8_sparse_kernel<ModelType::NOPE512, 64>(const SparseAttnDecodeParams &params);

}
