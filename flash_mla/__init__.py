__version__ = "1.2.0"

from flash_mla.flash_mla_interface import (
    get_mla_metadata,
    flash_mla_with_kvcache,
    flash_mla_sparse_fwd,
    get_mla_decoding_metadata_dense_fp8,
    flash_mla_with_kvcache_quantization,
    flash_mla_with_kvcache_q_nope_pe,
    flash_mla_with_kvcache_quantization_q_nope_pe,
    flash_mla_with_kvcache_fp8,
    flash_mla_with_kvcache_fp8_with_cat
)

# MSA 128 pass. Kept as a separate import block so the pass can be removed in
# one edit without touching the DSA / dense exports above.
from flash_mla.msa_interface import (
    expand_kv_block_indexes_to_token_indices,
    msa128_stage1_page_max,
    msa128_stage2_topk_select,
    msa128_expand_block_indexes,
    msa128_kv_to_kernel_layout,
    prepare_msa128_sparse_token_indices,
    apply_msa_sparse_token_masks,
    remap_logical_tokens_through_page_table,
    packed_q_batch_ids_and_pos,
    build_msa128_page_table_from_kv_indices,
)

__all__ = [
    "get_mla_metadata",
    "flash_mla_with_kvcache",
    "flash_mla_sparse_fwd",
    "get_mla_decoding_metadata_dense_fp8",
    "flash_mla_with_kvcache_quantization",
    "flash_mla_with_kvcache_q_nope_pe",
    "flash_mla_with_kvcache_quantization_q_nope_pe",
    "flash_mla_with_kvcache_fp8",
    "flash_mla_with_kvcache_fp8_with_cat",
    # MSA 128
    "expand_kv_block_indexes_to_token_indices",
    "msa128_stage1_page_max",
    "msa128_stage2_topk_select",
    "msa128_expand_block_indexes",
    "msa128_kv_to_kernel_layout",
    "prepare_msa128_sparse_token_indices",
    "apply_msa_sparse_token_masks",
    "remap_logical_tokens_through_page_table",
    "packed_q_batch_ids_and_pos",
    "build_msa128_page_table_from_kv_indices",
]

import os
FLASH_MLA_ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
# print(FLUX_ROOT_DIR)
os.environ["FLASH_MLA_ROOT_DIR"] = FLASH_MLA_ROOT_DIR + "/asm/"
