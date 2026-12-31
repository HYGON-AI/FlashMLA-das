#include "../splitkv_mla.cuh"

namespace gfx93::decode::sparse_fp8 {

template void run_flash_splitkv_mla_fp8_sparse_kernel<ModelType::MODEL1_ROPE_E8M0, 128>(const SparseAttnDecodeParams &params);
template void run_flash_fixed_splitkv_mla_fp8_sparse_kernel<ModelType::MODEL1_ROPE_E8M0, 128>(const SparseAttnDecodeParams &params);

}
