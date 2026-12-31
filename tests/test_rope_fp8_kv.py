"""
RoPE-FP8 KV cache: the single test entry point for the three layouts
(608 B V32_ROPE_FP8, 528 B MODEL1_ROPE_FP8, 520 B MODEL1_ROPE_E8M0).

The 23 `test_*` cases below are plain CPU pytest cases (only torch + tests/quant.py, no
GPU, no flash_mla import) and pin the byte-layout contract duplicated on purpose, so a
drift of either side (kernel constants vs. Python constants) fails. The GPU-side checks
are subcommands of this same file so every log comes from one script:

    python -m pytest tests/test_rope_fp8_kv.py -v          # CPU layout / quantize cases
    python tests/test_rope_fp8_kv.py --ab                  # CPU error stats + GPU A/B
    python tests/test_rope_fp8_kv.py --determinism         # GPU run-to-run determinism
    python tests/test_rope_fp8_kv.py --compare             # GPU failure attribution
    python tests/test_rope_fp8_kv.py --bench               # GPU latency ratio
    python tests/test_rope_fp8_kv.py --help                # common options

A GPU subcommand prints SKIP and exits 0 on a machine without a gfx93x device. Running
the file with no argument only prints a hint (it does not touch the GPU).
"""

import argparse
import contextlib
import hashlib
import json
import os
import sys
import time
import traceback

import torch

import pytest

import quant
from quant import FP8KVCacheLayout


LAYOUT = FP8KVCacheLayout.V32_ROPE_FP8
M1_LAYOUT = FP8KVCacheLayout.MODEL1_ROPE_FP8
M1E8_LAYOUT = FP8KVCacheLayout.MODEL1_ROPE_E8M0
DEVICE = torch.device(os.environ.get("ROPE_FP8_TEST_DEVICE", "cpu"))

# --- 576-dim format (V32_ROPE_FP8), token-interleaved 608 B rows -------------------
# Byte layout contract (duplicated on purpose: tests/quant.py + kv_format_rope_fp8.h).
D = 576
D_NOPE = 512
D_ROPE = 64
TOKEN_BYTES = 608
NOPE_SCALE_OFF = 512
NOPE_SCALES = 4
NOPE_TILE = 128
ROPE_OFF = 528
ROPE_SCALE_OFF = 592
ROPE_SCALES = 1
ROPE_SCALE_BYTES = 4
USED_BYTES = 596
PADDING_BYTES = 12
PADDING_OFF = USED_BYTES

# --- 512-dim format (MODEL1_ROPE_FP8), block-major 528 B/token ---------------------
M1_D = 512
M1_D_NOPE = 448
M1_D_ROPE = 64
M1_NOPE_BYTES = 448
M1_NO_PE_SCALES = 7
M1_NO_PE_SCALE_TILE = 64
M1_DATA_BYTES = 512           # per-token data stride: 448 NoPE + 64 RoPE
M1_ROPE_OFF = 448             # within the token's data bytes
M1_SCALE_ROW_BYTES = 16       # per-token scale row
M1_ROPE_SCALE_OFF = 8         # within the scale row (bytes [8, 12) = fp32)
M1_ROPE_SCALE_BYTES = 4
M1_TOKEN_BYTES = 528          # 512 data + 16 scale row
M1_SCALE_REGION_OFF = M1_DATA_BYTES   # scale region starts after the whole data page

# --- 512-dim e8m0 variant (MODEL1_ROPE_E8M0), block-major 520 B/token --------------
M1E8_D = 512
M1E8_D_NOPE = 448
M1E8_D_ROPE = 64
M1E8_NOPE_BYTES = 448
M1E8_NO_PE_SCALES = 7
M1E8_NO_PE_SCALE_TILE = 64
M1E8_DATA_BYTES = 512         # per-token data stride: 448 NoPE + 64 RoPE (same as 528)
M1E8_ROPE_OFF = 448           # within the token's data bytes
M1E8_SCALE_ROW_BYTES = 8      # per-token scale row: 7 e8m0 NoPE + 1 e8m0 RoPE, no padding
M1E8_ROPE_SCALE_OFF = 7       # the last byte of the 8 B scale row
M1E8_ROPE_SCALE_BYTES = 1     # e8m0
M1E8_TOKEN_BYTES = 520        # 512 data + 8 scale row
M1E8_SCALE_REGION_OFF = M1E8_DATA_BYTES

# e4m3 has a 3-bit mantissa: round-to-nearest is within half an ulp = 2 ** -4 (relative)
# for normal values, and within half of the smallest subnormal step 2 ** -9 (absolute,
# in units of the block scale) for subnormal values.
E4M3_REL_BOUND = 2.0 ** -4
E4M3_SUBNORMAL_ABS_BOUND = 2.0 ** -10
# The kernel's dequant multiplies in fp32 and then converts with
# hytlass::NumericConverter<Element, float, round_toward_zero>, i.e. it truncates toward zero
# (one-sided, up to one full bf16 ulp = 2 ** -7), while a plain `.to(torch.bfloat16)` would
# round to nearest (2 ** -8). quant.py now emulates the truncation, so the bound uses the
# full ulp.
BF16_REL_BOUND = 2.0 ** -7
# Acceptance bound for the RoPE round-trip relative error: one e4m3 half-ulp plus one bf16
# truncation, both relative to the value (6.25% + 0.78% ~= 7.0%).
MAX_ROPE_REL_ERROR = E4M3_REL_BOUND + BF16_REL_BOUND


def _rand_kv(num_blocks=3, block_size=4, seed=0, scale=1.0, d=D):
    """(num_blocks, block_size, 1, d) bf16 tensor on DEVICE, filled like a real K cache."""
    generator = torch.Generator(device="cpu").manual_seed(seed)
    values = torch.randn(
        (num_blocks, block_size, 1, d), generator=generator, dtype=torch.float32, device="cpu")
    return (values * scale).to(torch.bfloat16).to(DEVICE)


def _quantize(kv, layout=LAYOUT):
    return quant.quantize_k_cache(kv, layout)


def _dequantize(quant_kv, layout=LAYOUT):
    return quant.dequantize_k_cache(quant_kv, layout)


def _raw_bytes(quant_kv):
    """(num_blocks, block_size, 1, row_bytes) fp8 tensor -> (num_tokens, row_bytes) uint8."""
    return quant_kv.reshape(-1, quant_kv.shape[-1]).view(torch.uint8)


def _flat_rope(x):
    """(num_blocks, block_size, 1, D) -> (num_tokens, D_ROPE) in fp32."""
    return x.reshape(-1, x.shape[-1])[:, D_NOPE:].float()


def _flat_nope(x):
    """(num_blocks, block_size, 1, D) -> (num_tokens, D_NOPE) in fp32."""
    return x.reshape(-1, x.shape[-1])[:, :D_NOPE].float()


def _expected_rope_scale(kv):
    """
    The scale the quantizer must use: amax over the whole 64-dim RoPE segment / 448,
    computed independently from the values written into the cache (bf16 -> fp32, exact).
    """
    return torch.abs(kv.reshape(-1, D)[:, D_NOPE:]).max(dim=-1).values.float() / 448.0


def _rope_scale_from_bytes(raw):
    """
    Decode the single fp32 RoPE scale at [592, 596) explicitly as little-endian:
    bytes b0..b3 -> int32 bits = b0 | b1<<8 | b2<<16 | b3<<24 -> float32.

    This is the bit-order contract with the kernel: the kernel loads the 4 bytes as a
    native fp32 (gK_base + kRopeScaleOff), so on the little-endian host the byte order
    must be exactly this. Scales are non-negative (amax/448), so the sign bit is clear
    and the int32 reinterpretation never wraps for valid values.
    """
    b = raw[:, ROPE_SCALE_OFF:ROPE_SCALE_OFF + ROPE_SCALE_BYTES].to(torch.int64)
    bits = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16) | (b[:, 3] << 24)
    return bits.to(torch.int32).view(torch.float32)


def _rep_rope_scale(scales):
    """(num_tokens, 1) -> (num_tokens, D_ROPE): the same scale covers all 64 dims."""
    return scales.reshape(-1, 1).expand(-1, D_ROPE)


# ---------------------------------------------------------------------------
# 512-dim / MODEL1_ROPE_FP8 helpers (block-major pages)
# ---------------------------------------------------------------------------

def _model1_rope_fp8_available() -> bool:
    """The 512-dim format keeps MODEL1's e8m0 NoPE scales, so CPU e8m0 casts are needed."""
    try:
        torch.zeros(1, dtype=torch.float8_e8m0fnu).to(torch.bfloat16)
        return True
    except Exception as exc:  # pragma: no cover - depends on the torch build
        print(f"[skip] this torch build lacks CPU float8_e8m0fnu casts: {exc!r}")
        return False


def _m1_flat_bytes(quant_kv):
    """
    (num_blocks, block_size, 1, 528) -> (num_blocks, block_size*528) uint8.

    Block-major within a page block: [block_size x 512 data][block_size x 16 scale].
    The outer row stride may be padded (size_per_block_padded); only indices inside a
    block are used.
    """
    flat = quant_kv.view(quant_kv.shape[0], -1)   # fp8; stride(0) = padded block size
    return flat.view(torch.uint8)


def _m1_regions(quant_kv):
    """Return (data_bytes, scale_rows): data (n, b*512) uint8, scale rows (n, b, 16) uint8."""
    num_blocks, block_size = quant_kv.shape[0], quant_kv.shape[1]
    raw = _m1_flat_bytes(quant_kv)
    data = raw[:, :block_size*M1_DATA_BYTES]
    scale_rows = raw[:, block_size*M1_DATA_BYTES:].reshape(
        num_blocks, block_size, M1_SCALE_ROW_BYTES)
    return data, scale_rows


def _m1_expected_rope_scale(kv):
    """amax over the 64 RoPE dims of each token / 448, computed independently."""
    return torch.abs(kv.reshape(-1, M1_D)[:, M1_D_NOPE:]).max(dim=-1).values.float() / 448.0


def _m1_rope_scale_from_scale_rows(scale_rows):
    """
    Decode the fp32 RoPE scale at scale-row [8, 12) explicitly as little-endian:
    bytes b0..b3 -> int32 bits = b0 | b1<<8 | b2<<16 | b3<<24 -> float32.
    """
    b = scale_rows[..., M1_ROPE_SCALE_OFF:M1_ROPE_SCALE_OFF + M1_ROPE_SCALE_BYTES].to(torch.int64)
    bits = b[..., 0] | (b[..., 1] << 8) | (b[..., 2] << 16) | (b[..., 3] << 24)
    flat = bits.reshape(-1).to(torch.int32).view(torch.float32)
    return flat.reshape(scale_rows.shape[0], scale_rows.shape[1])


def _m1e8_flat_bytes(quant_kv):
    """(num_blocks, block_size, 1, 520) -> (num_blocks, block_size*520) uint8 (block-major)."""
    flat = quant_kv.view(quant_kv.shape[0], -1)   # fp8; stride(0) = padded block size
    return flat.view(torch.uint8)


def _m1e8_regions(quant_kv):
    """Return (data_bytes, scale_rows): data (n, b*512) uint8, scale rows (n, b, 8) uint8."""
    num_blocks, block_size = quant_kv.shape[0], quant_kv.shape[1]
    raw = _m1e8_flat_bytes(quant_kv)
    data = raw[:, :block_size*M1E8_DATA_BYTES]
    scale_rows = raw[:, block_size*M1E8_DATA_BYTES:].reshape(
        num_blocks, block_size, M1E8_SCALE_ROW_BYTES)
    return data, scale_rows


def _m1e8_expected_rope_scale(kv):
    """The e8m0 RoPE scale the quantizer must use: _cast_scale_inv_to_ue8m0(amax/448)."""
    amax = torch.abs(kv.reshape(-1, M1E8_D)[:, M1E8_D_NOPE:]).max(dim=-1).values.float()
    return torch.pow(2, torch.clamp_min(amax / 448.0, 1e-4).log2().ceil())


def _m1e8_rope_scale_from_scale_rows(scale_rows):
    """Decode the e8m0 RoPE byte at scale-row [7]: scale = 2 ** (byte - 127), bits = byte << 23."""
    byte = scale_rows[..., M1E8_ROPE_SCALE_OFF].to(torch.int32)
    flat = (byte << 23).reshape(-1).view(torch.float32)
    return flat.reshape(scale_rows.shape[0], scale_rows.shape[1])


def test_layout_constants_match_kernel_contract():
    # tests/quant.py constants must mirror kv_format_rope_fp8.h's rope_fp8 namespace.
    assert quant.ROPE_FP8_BYTES_PER_TOKEN == TOKEN_BYTES == 608
    assert quant.ROPE_FP8_NOPE_BYTES == D_NOPE == 512
    assert quant.ROPE_FP8_NOPE_SCALE_OFF == NOPE_SCALE_OFF == 512
    assert quant.ROPE_FP8_NOPE_SCALES == NOPE_SCALES == 4
    assert quant.ROPE_FP8_NOPE_SCALE_TILE == NOPE_TILE == 128
    assert quant.ROPE_FP8_ROPE_DIM == D_ROPE == 64
    assert quant.ROPE_FP8_ROPE_BYTES == D_ROPE == 64
    assert quant.ROPE_FP8_ROPE_OFF == ROPE_OFF == 528
    assert quant.ROPE_FP8_ROPE_SCALE_OFF == ROPE_SCALE_OFF == 592
    assert quant.ROPE_FP8_ROPE_SCALES == ROPE_SCALES == 1
    assert quant.ROPE_FP8_ROPE_SCALE_BYTES == ROPE_SCALE_BYTES == 4
    assert quant.ROPE_FP8_USED_BYTES == USED_BYTES == 596
    assert quant.ROPE_FP8_PADDING_BYTES == PADDING_BYTES == 12

    # Kernel requirements (the static_asserts in kv_format_rope_fp8.h).
    assert ROPE_OFF % 16 == 0                       # 16 B vector loads of the RoPE data
    assert ROPE_SCALE_OFF == ROPE_OFF + D_ROPE      # scale follows the data
    assert ROPE_SCALE_OFF % 4 == 0                  # fp32 load
    assert ROPE_SCALE_OFF + ROPE_SCALES * ROPE_SCALE_BYTES == USED_BYTES
    assert USED_BYTES + PADDING_BYTES == TOKEN_BYTES
    assert TOKEN_BYTES % 16 == 0                    # 16 B aligned row
    # This 576-dim format uses 596 B. The 528 B lower bound only holds for a
    # hypothetical d_qk=512 layout (512 e4m3 + 4 x fp32 scale, no RoPE); this repo
    # always carries the extra 64 RoPE dims, so 596 -> 608 is the real minimum row.
    assert USED_BYTES == 596 and TOKEN_BYTES == 608

    # Enum metadata used by quantize/dequantize_k_cache.
    assert LAYOUT.get_meta() == (D, D_NOPE, D_ROPE, NOPE_TILE, NOPE_SCALES)
    assert LAYOUT.get_bytes_per_token() == TOKEN_BYTES
    assert LAYOUT.rope_quantized
    # Existing layouts must keep their contract (V32: 656 B, MODEL1: 584 B).
    assert FP8KVCacheLayout.V32_FP8Sparse.get_meta() == (576, 512, 64, 128, 4)
    assert FP8KVCacheLayout.V32_FP8Sparse.get_bytes_per_token() == 656
    assert not FP8KVCacheLayout.V32_FP8Sparse.rope_quantized
    assert FP8KVCacheLayout.MODEL1_FP8Sparse.get_meta() == (512, 448, 64, 64, 7)
    assert FP8KVCacheLayout.MODEL1_FP8Sparse.get_bytes_per_token() == 584
    assert not FP8KVCacheLayout.MODEL1_FP8Sparse.rope_quantized


def test_quantize_emits_608b_rows_with_zero_padding():
    kv = _rand_kv(seed=1)
    quant_kv = _quantize(kv)
    assert quant_kv.dtype == torch.float8_e4m3fn
    assert tuple(quant_kv.shape) == (kv.shape[0], kv.shape[1], 1, TOKEN_BYTES)
    # csrc/api/sparse_decode.h detects the format from the last dim (608) and checks
    # kv.stride(1) == bytes_per_token; both must match the contract.
    assert quant_kv.stride(1) == TOKEN_BYTES

    raw = _raw_bytes(quant_kv)
    assert raw.shape == (kv.shape[0] * kv.shape[1], TOKEN_BYTES)
    assert raw.dtype == torch.uint8
    # [596, 608) is padding and must be written as zero.
    assert bool(torch.all(raw[:, PADDING_OFF:] == 0))
    # The single fp32 RoPE scale must be finite and positive for finite input.
    scale = _rope_scale_from_bytes(raw)
    assert bool(torch.isfinite(scale).all())
    assert bool(torch.all(scale > 0))


def test_rope_scale_is_single_fp32_for_all_64_dims():
    kv = _rand_kv(seed=2)
    quant_kv = _quantize(kv)
    raw = _raw_bytes(quant_kv)
    scale = _rope_scale_from_bytes(raw)
    expected = _expected_rope_scale(kv)

    # One scale per token, covering the whole 64-dim RoPE segment.
    assert tuple(scale.shape) == (kv.shape[0] * kv.shape[1],)
    assert torch.equal(scale, expected)

    # It is an arbitrary fp32 scale, NOT rounded to a power of two / e8m0: at least one
    # token must have a non-zero mantissa.
    mantissa = scale.view(torch.int32) & 0x007FFFFF
    assert bool(torch.any(mantissa != 0)), "expected non-power-of-two fp32 scales"

    # The dequantized RoPE equals quantized_fp8 * scale, rounded the way the kernel rounds
    # (toward zero to bf16 -- see quant._dequant_product_to_bf16).
    quant_rows = quant_kv.reshape(-1, TOKEN_BYTES)
    rope_q = quant_rows[:, ROPE_OFF:ROPE_OFF + D_ROPE].to(torch.float32)
    dequant_rope = _dequantize(quant_kv).reshape(-1, D)[:, D_NOPE:].float()
    assert torch.equal(dequant_rope,
                       quant._dequant_product_to_bf16(rope_q, scale.unsqueeze(-1)).float())


def test_rope_scale_bit_order_is_little_endian_fp32():
    # Guard against a host/kernel byte-order mismatch: the kernel loads the scale with
    # `*((const float*)(gK_base + kRopeScaleOff))` on a little-endian device, so the four
    # bytes must decode as little-endian fp32 to exactly the scale the quantizer used.
    kv = _rand_kv(seed=3)
    raw = _raw_bytes(_quantize(kv))
    expected = _expected_rope_scale(kv)
    decoded_le = _rope_scale_from_bytes(raw)
    assert torch.equal(decoded_le, expected)

    # Cross-check against the native reinterpretation used by the reference dequantizer.
    native = raw[:, ROPE_SCALE_OFF:ROPE_SCALE_OFF + ROPE_SCALE_BYTES].contiguous().view(torch.float32)[:, 0]
    assert torch.equal(native, decoded_le)

    # Explicit byte-level spot check for the first token: compose the 4 bytes by hand
    # and compare the resulting Python float with the expected scale.
    bytes0 = raw[0, ROPE_SCALE_OFF:ROPE_SCALE_OFF + ROPE_SCALE_BYTES].to("cpu").tolist()
    bits = torch.tensor(
        [bytes0[0] | (bytes0[1] << 8) | (bytes0[2] << 16) | (bytes0[3] << 24)],
        dtype=torch.int32,
    )
    got = bits.view(torch.float32).item()
    assert got == float(expected[0].to("cpu").item())


def test_nope_part_is_byte_identical_to_v32():
    kv = _rand_kv(seed=4)
    quant_v32 = _quantize(kv, FP8KVCacheLayout.V32_FP8Sparse)
    quant_rfp8 = _quantize(kv, LAYOUT)
    raw_v32 = _raw_bytes(quant_v32)
    raw_rfp8 = _raw_bytes(quant_rfp8)
    assert raw_v32.shape == (kv.shape[0] * kv.shape[1], 656)
    assert raw_rfp8.shape == (kv.shape[0] * kv.shape[1], TOKEN_BYTES)

    # [0, 528) = 512 e4m3 NoPE values + 4 fp32 per-128 scales: unchanged from V32.
    nope_and_scale_bytes = NOPE_SCALE_OFF + NOPE_SCALES * 4
    assert nope_and_scale_bytes == ROPE_OFF
    assert torch.equal(raw_v32[:, :nope_and_scale_bytes], raw_rfp8[:, :nope_and_scale_bytes])

    dequant_v32 = _dequantize(quant_v32, FP8KVCacheLayout.V32_FP8Sparse)
    dequant_rfp8 = _dequantize(quant_rfp8, LAYOUT)
    assert torch.equal(dequant_v32[..., :D_NOPE], dequant_rfp8[..., :D_NOPE])
    # V32 copies the bf16 RoPE verbatim, RoPE-FP8 quantizes it.
    assert torch.equal(dequant_v32[..., D_NOPE:], kv[..., D_NOPE:])
    assert not torch.equal(dequant_rfp8[..., D_NOPE:], kv[..., D_NOPE:])


def test_rope_roundtrip_error_bound():
    # 128 tokens * 64 RoPE dims = 8192 samples, enough for a stable max/mean.
    kv = _rand_kv(num_blocks=8, block_size=16, seed=5)
    quant_kv = _quantize(kv)
    dequant_kv = _dequantize(quant_kv)
    assert dequant_kv.dtype == torch.bfloat16
    assert tuple(dequant_kv.shape) == tuple(kv.shape)

    # NoPE: same bytes as V32 (test_nope_part_is_byte_identical_to_v32), reported for context.
    x_nope = _flat_nope(kv)
    y_nope = _flat_nope(dequant_kv)
    nope_abs_err = (y_nope - x_nope).abs()
    print(f"NoPE (per-128 fp32 scale, same as V32) abs error: "
          f"max={float(nope_abs_err.max()):.3e} mean={float(nope_abs_err.mean()):.3e}")

    x = _flat_rope(kv)
    y = _flat_rope(dequant_kv)
    scales = _rep_rope_scale(_rope_scale_from_bytes(_raw_bytes(quant_kv)))
    abs_err = (y - x).abs()

    # e4m3 normal range starts at 2 ** -6 (in units of the per-token scale).
    min_normal = (2.0 ** -6) * scales
    normal_mask = x.abs() >= min_normal
    assert bool(torch.any(normal_mask))
    rel_all = abs_err / x.abs().clamp_min(1e-30)
    rel_err = rel_all[normal_mask]
    max_rel = float(rel_err.max())
    mean_rel = float(rel_err.mean())
    print(f"RoPE (one fp32 scale for 64 dims) relative error: max={max_rel:.4%} "
          f"mean={mean_rel:.4%} (bound {MAX_ROPE_REL_ERROR:.1%})")
    assert max_rel < MAX_ROPE_REL_ERROR

    # Every element must satisfy the e4m3 round-to-nearest bound, plus one bf16 rounding
    # of the stored value q * scale (q has 4 significant bits, scale is arbitrary fp32).
    quant_bound = torch.where(
        normal_mask,
        E4M3_REL_BOUND * x.abs(),
        E4M3_SUBNORMAL_ABS_BOUND * scales,
    )
    total_bound = quant_bound + BF16_REL_BOUND * (x.abs() + quant_bound)
    assert bool(torch.all(abs_err <= total_bound * (1.0 + 1e-3) + 1e-12))


def test_dequantize_matches_manual_byte_decode():
    kv = _rand_kv(seed=6)
    quant_kv = _quantize(kv)
    dequant_kv = _dequantize(quant_kv).reshape(-1, D)
    raw = _raw_bytes(quant_kv)
    quant_rows = quant_kv.reshape(-1, TOKEN_BYTES)

    manual = torch.empty((raw.shape[0], D), dtype=torch.float32, device=DEVICE)

    nope_scale = raw[:, NOPE_SCALE_OFF:NOPE_SCALE_OFF + NOPE_SCALES * 4].view(torch.float32)
    nope_data = quant_rows[:, :D_NOPE].to(torch.float32)
    for tile_idx in range(NOPE_SCALES):
        cols = slice(tile_idx * NOPE_TILE, (tile_idx + 1) * NOPE_TILE)
        manual[:, cols] = nope_data[:, cols] * nope_scale[:, tile_idx].unsqueeze(-1)

    # All 64 RoPE dims share the single fp32 scale at [592, 596), rounded toward zero to
    # match the kernel's dequant_fp8_to_bf16.
    rope_scale = _rope_scale_from_bytes(raw)
    rope_data = quant_rows[:, ROPE_OFF:ROPE_OFF + D_ROPE].to(torch.float32)
    manual[:, D_NOPE:] = quant._dequant_product_to_bf16(
        rope_data, rope_scale.unsqueeze(-1)).float()

    # The reference dequantizer must match this bit-for-bit (the NoPE part is a plain fp32
    # product rounded once to bf16).
    assert torch.equal(dequant_kv, manual.to(torch.bfloat16))


def test_dequant_rounds_toward_zero_like_kernel():
    """
    The decode kernel dequantizes with hytlass::NumericConverter<..., round_toward_zero>, so
    the reference must truncate toward zero instead of rounding to nearest. This test pins the
    helper that implements it; the difference is at most one bf16 ulp per element, but it was
    enough to break the `lse` tolerance in docs/rope_fp8/02-verify.md 9.4.
    """
    # Values whose fp32 product lands between two bf16 numbers.
    values = torch.tensor([1.0, -1.0, 3.7, -3.7, 448.0, 0.0, 1e-30], dtype=torch.float32,
                          device=DEVICE)
    scale = torch.tensor(1.0 + 2.0 ** -9, dtype=torch.float32, device=DEVICE)
    prod = values * scale

    got = quant._dequant_product_to_bf16(values, scale).float()
    nearest = prod.to(torch.bfloat16).float()

    assert torch.equal(got, got.to(torch.bfloat16).float())          # already bf16-exact
    assert bool((got.abs() <= prod.abs() * (1 + 1e-6)).all())        # never overshoots
    assert bool((got.abs() <= nearest.abs() * (1 + 1e-6)).all())     # never above RN
    assert bool((got.abs() >= (nearest.abs() - torch.abs(prod) * 2.0 ** -7)).all())  # within 1 ulp

    # Already-representable values must pass through untouched.
    exact = torch.tensor([1.0, -2.0, 0.5, 0.0], dtype=torch.float32, device=DEVICE)
    assert torch.equal(quant._dequant_product_to_bf16(exact, torch.tensor(1.0, device=DEVICE)),
                       exact.to(torch.bfloat16))

    # Special values keep their exponent/sign bits: NaN stays NaN, infinities keep their sign.
    special = torch.tensor([float("nan"), float("inf"), float("-inf")], device=DEVICE)
    out = quant._dequant_product_to_bf16(special, torch.tensor(1.0, device=DEVICE))
    assert bool(torch.isnan(out[0]))
    assert bool(torch.isinf(out[1])) and float(out[1]) > 0
    assert bool(torch.isinf(out[2])) and float(out[2]) < 0


def test_zero_input_roundtrips_to_zero():
    kv = torch.zeros((2, 2, 1, D), dtype=torch.bfloat16, device=DEVICE)
    quant_kv = _quantize(kv)
    raw = _raw_bytes(quant_kv)
    # All-zero RoPE -> amax = 0 -> scale = 0 and quantized bytes = 0; the kernel then
    # computes 0 * 0 = 0 (no NaN, so no special-case is needed in the kernel).
    assert bool(torch.all(raw[:, ROPE_SCALE_OFF:ROPE_SCALE_OFF + ROPE_SCALE_BYTES] == 0))
    assert bool(torch.all(raw[:, ROPE_OFF:ROPE_OFF + D_ROPE] == 0))
    assert bool(torch.all(raw[:, PADDING_OFF:] == 0))
    assert torch.equal(_dequantize(quant_kv), kv)


def test_tiny_amax_uses_real_fp32_scale():
    kv = _rand_kv(seed=7, scale=1e-20)
    quant_kv = _quantize(kv)
    raw = _raw_bytes(quant_kv)
    scale = _rope_scale_from_bytes(raw)
    expected = _expected_rope_scale(kv)
    # No e8m0 rounding / 1e-4 floor: the scale is exactly amax / 448 and therefore far
    # below the old 2 ** -13 ue8m0 floor.
    assert torch.equal(scale, expected)
    assert bool(torch.all(scale > 0))
    assert bool(torch.all(scale < 2.0 ** -13))

    x = _flat_rope(kv)
    y = _flat_rope(_dequantize(quant_kv))
    per_dim_scale = _rep_rope_scale(scale)
    normal_mask = x.abs() >= (2.0 ** -6) * per_dim_scale
    rel_err = ((y - x).abs() / x.abs().clamp_min(1e-30))[normal_mask]
    print(f"tiny-amax RoPE relative error: max={float(rel_err.max()):.4%} "
          f"(scale max {float(scale.max()):.3e})")
    assert bool(torch.isfinite(y).all())
    assert float(rel_err.max()) < MAX_ROPE_REL_ERROR


def test_non_finite_rope_input_poisons_the_whole_64d_segment():
    kv = _rand_kv(num_blocks=2, block_size=2, seed=8)
    flat = kv.reshape(-1, D)
    flat[0, D_NOPE + 3] = float("inf")    # token 0: inf inside the 64-dim RoPE segment
    flat[1, D_NOPE + 40] = float("nan")   # token 1: NaN inside the 64-dim RoPE segment

    quant_kv = _quantize(kv)  # must not raise
    raw = _raw_bytes(quant_kv)
    scale = _rope_scale_from_bytes(raw)
    # amax = inf/nan -> the single per-token scale becomes inf/nan.
    assert bool(torch.isinf(scale[0]))
    assert bool(torch.isnan(scale[1]))

    dequant_kv = _dequantize(quant_kv).reshape(-1, D)
    # One scale covers all 64 dims, so the whole RoPE segment is poisoned.
    assert bool(torch.isnan(dequant_kv[0, D_NOPE:]).all())
    assert bool(torch.isnan(dequant_kv[1, D_NOPE:]).all())
    # NoPE segments are untouched and stay finite.
    assert bool(torch.isfinite(dequant_kv[0, :D_NOPE]).all())
    assert bool(torch.isfinite(dequant_kv[1, :D_NOPE]).all())
    # Unaffected tokens keep finite RoPE.
    assert bool(torch.isfinite(dequant_kv[2:, D_NOPE:]).all())


# ---------------------------------------------------------------------------
# 512-dim MODEL1 family: ModelType::MODEL1_ROPE_FP8 (528 B/token, block-major)
# ---------------------------------------------------------------------------

def test_model1_rope_fp8_layout_constants_match_kernel_contract():
    # tests/quant.py constants must mirror kv_format_rope_fp8.h's model1_rope_fp8 namespace.
    assert quant.MODEL1_ROPE_FP8_NOPE_BYTES == M1_NOPE_BYTES == 448
    assert quant.MODEL1_ROPE_FP8_NO_PE_SCALES == M1_NO_PE_SCALES == 7
    assert quant.MODEL1_ROPE_FP8_NO_PE_SCALE_TILE == M1_NO_PE_SCALE_TILE == 64
    assert quant.MODEL1_ROPE_FP8_ROPE_DIM == M1_D_ROPE == 64
    assert quant.MODEL1_ROPE_FP8_ROPE_OFF == M1_ROPE_OFF == 448
    assert quant.MODEL1_ROPE_FP8_DATA_BYTES == M1_DATA_BYTES == 512
    assert quant.MODEL1_ROPE_FP8_SCALE_ROW_BYTES == M1_SCALE_ROW_BYTES == 16
    assert quant.MODEL1_ROPE_FP8_ROPE_SCALE_OFF == M1_ROPE_SCALE_OFF == 8
    assert quant.MODEL1_ROPE_FP8_ROPE_SCALE_BYTES == M1_ROPE_SCALE_BYTES == 4
    assert quant.MODEL1_ROPE_FP8_BYTES_PER_TOKEN == M1_TOKEN_BYTES == 528

    # Kernel static_asserts: alignment, scale row capacity, e8m0/fp32 disjoint slots.
    assert M1_ROPE_OFF % 16 == 0
    assert M1_DATA_BYTES == M1_NOPE_BYTES + M1_D_ROPE
    assert M1_ROPE_SCALE_OFF % 4 == 0
    assert M1_ROPE_SCALE_OFF + M1_ROPE_SCALE_BYTES <= M1_SCALE_ROW_BYTES
    assert M1_NO_PE_SCALES <= M1_ROPE_SCALE_OFF   # e8m0 NoPE scales do not overlap fp32
    assert M1_TOKEN_BYTES == M1_DATA_BYTES + M1_SCALE_ROW_BYTES
    assert M1_TOKEN_BYTES % 16 == 0

    # 528 must be unique among the four row widths (size is the format identifier).
    assert len({M1_TOKEN_BYTES, TOKEN_BYTES, 656, 584}) == 4

    # Block-major regions: the scale region starts only after the WHOLE data page, so
    # data bytes and scale bytes can never overlap (no token-interleaving like 576).
    for block_size in (1, 2, 4, 61, 64):
        data_end = block_size * M1_DATA_BYTES
        scale_end = block_size * M1_TOKEN_BYTES
        assert data_end == block_size * M1_SCALE_REGION_OFF
        assert data_end < scale_end
        assert scale_end - data_end == block_size * M1_SCALE_ROW_BYTES
        assert data_end + (scale_end - data_end) == scale_end
        data_mask = torch.zeros(block_size * M1_TOKEN_BYTES, dtype=torch.bool)
        data_mask[:block_size * M1_DATA_BYTES] = True
        scale_mask = torch.zeros_like(data_mask)
        scale_mask[block_size * M1_SCALE_REGION_OFF:] = True
        assert int((data_mask & scale_mask).sum()) == 0   # regions are disjoint
        assert bool(torch.all(data_mask | scale_mask))    # and together fill the page

    assert M1_LAYOUT.get_meta() == (M1_D, M1_D_NOPE, M1_D_ROPE,
                                    M1_NO_PE_SCALE_TILE, M1_NO_PE_SCALES)
    assert M1_LAYOUT.get_bytes_per_token() == M1_TOKEN_BYTES
    assert M1_LAYOUT.rope_quantized and LAYOUT.rope_quantized
    # Existing MODEL1 stays at 584 B.
    assert FP8KVCacheLayout.MODEL1_FP8Sparse.get_bytes_per_token() == 584
    assert not FP8KVCacheLayout.MODEL1_FP8Sparse.rope_quantized


def test_model1_rope_fp8_quantize_block_major_layout():
    if not _model1_rope_fp8_available():
        return
    num_blocks, block_size = 2, 4
    kv = _rand_kv(num_blocks=num_blocks, block_size=block_size, seed=21, d=M1_D)
    quant_kv = _quantize(kv, M1_LAYOUT)
    assert quant_kv.dtype == torch.float8_e4m3fn
    assert tuple(quant_kv.shape) == (num_blocks, block_size, 1, M1_TOKEN_BYTES)
    # csrc/api/sparse_decode.h checks kv.stride(1) == bytes_per_token (528 here).
    assert quant_kv.stride(1) == M1_TOKEN_BYTES

    data, scale_rows = _m1_regions(quant_kv)
    assert data.shape == (num_blocks, block_size * M1_DATA_BYTES)
    assert scale_rows.shape == (num_blocks, block_size, M1_SCALE_ROW_BYTES)

    # Scale-row padding is written as zero: byte 7 and bytes [12, 16).
    assert bool(torch.all(scale_rows[:, :, M1_NO_PE_SCALES] == 0))
    assert bool(torch.all(scale_rows[:, :, M1_ROPE_SCALE_OFF + M1_ROPE_SCALE_BYTES:] == 0))
    # The single fp32 RoPE scale must be finite and positive for finite input.
    rope_scale = _m1_rope_scale_from_scale_rows(scale_rows)
    assert bool(torch.isfinite(rope_scale).all())
    assert bool(torch.all(rope_scale > 0))

    # Within a block, token t's data is contiguous at [t*512, (t+1)*512) and its scale
    # row at [b*512 + t*16, +16): the two ranges are disjoint for every token.
    for t in range(block_size):
        data_start = t * M1_DATA_BYTES
        data_stop = data_start + M1_DATA_BYTES
        scale_start = block_size * M1_SCALE_REGION_OFF + t * M1_SCALE_ROW_BYTES
        scale_stop = scale_start + M1_SCALE_ROW_BYTES
        assert data_start < data_stop <= scale_start < scale_stop
        assert data_stop <= block_size * M1_SCALE_REGION_OFF


def test_model1_rope_fp8_nope_matches_existing_model1():
    if not _model1_rope_fp8_available():
        return
    num_blocks, block_size = 2, 4
    kv = _rand_kv(num_blocks=num_blocks, block_size=block_size, seed=22, d=M1_D)
    quant_new = _quantize(kv, M1_LAYOUT)
    quant_old = _quantize(kv, FP8KVCacheLayout.MODEL1_FP8Sparse)
    data, scale_rows = _m1_regions(quant_new)
    assert tuple(quant_old.shape) == (num_blocks, block_size, 1, 584)
    old_flat = quant_old.view(num_blocks, -1).view(torch.uint8)

    old_data_stride = M1_D_NOPE + 2 * M1_D_ROPE   # 576 = 448 NoPE + 128 bf16 RoPE
    old_scale_stride = 8
    for t in range(block_size):
        # NoPE e4m3 data bytes: unchanged from MODEL1.
        new_data = data[:, t*M1_DATA_BYTES:t*M1_DATA_BYTES + M1_NOPE_BYTES]
        old_data = old_flat[:, t*old_data_stride:t*old_data_stride + M1_NOPE_BYTES]
        assert torch.equal(new_data, old_data)
        # The 7 e8m0 NoPE scales: unchanged from MODEL1, just moved to the 16 B row.
        old_scale_off = block_size * old_data_stride + t * old_scale_stride
        assert torch.equal(
            scale_rows[:, t, :M1_NO_PE_SCALES],
            old_flat[:, old_scale_off:old_scale_off + M1_NO_PE_SCALES])


def test_model1_rope_fp8_rope_roundtrip_and_bit_order():
    if not _model1_rope_fp8_available():
        return
    num_blocks, block_size = 4, 8
    kv = _rand_kv(num_blocks=num_blocks, block_size=block_size, seed=23, d=M1_D)
    quant_kv = _quantize(kv, M1_LAYOUT)
    data, scale_rows = _m1_regions(quant_kv)
    rope_scale = _m1_rope_scale_from_scale_rows(scale_rows)   # (num_blocks, block_size)
    expected = _m1_expected_rope_scale(kv).reshape(num_blocks, block_size)

    # Little-endian fp32 bit order: the 4 bytes at scale-row [8, 12) decode to exactly
    # the scale the quantizer used (amax(64)/448).
    assert torch.equal(rope_scale, expected)
    # It is an arbitrary fp32, not a power of two / e8m0.
    bits = rope_scale.reshape(-1).view(torch.int32)
    assert bool(torch.any((bits & 0x007FFFFF) != 0))

    # Addressing + reference dequant: token t's RoPE bytes live at data[t*512 + 448,
    # +64) and every one of the 64 dims is multiplied by the same per-token scale.
    q_rope_bytes = torch.stack([
        data[:, t*M1_DATA_BYTES + M1_ROPE_OFF:t*M1_DATA_BYTES + M1_DATA_BYTES]
        for t in range(block_size)
    ], dim=1)                                                  # (num_blocks, block_size, 64) uint8
    q_rope = q_rope_bytes.contiguous().view(torch.float8_e4m3fn).to(torch.float32)
    manual = quant._dequant_product_to_bf16(q_rope, rope_scale.unsqueeze(-1))
    dequant_kv = _dequantize(quant_kv, M1_LAYOUT).view(num_blocks, block_size, M1_D)
    assert torch.equal(dequant_kv[:, :, M1_D_NOPE:], manual)

    x = kv.view(num_blocks, block_size, M1_D)[:, :, M1_D_NOPE:].float()
    y = dequant_kv[:, :, M1_D_NOPE:].float()
    scale_per_dim = rope_scale.unsqueeze(-1).expand(-1, -1, M1_D_ROPE)
    abs_err = (y - x).abs()
    normal_mask = x.abs() >= (2.0 ** -6) * scale_per_dim
    assert bool(torch.any(normal_mask))
    rel_err = (abs_err / x.abs().clamp_min(1e-30))[normal_mask]
    print(f"[MODEL1_ROPE_FP8] RoPE (one fp32 scale / 64 dims) relative error: "
          f"max={float(rel_err.max()):.4%} mean={float(rel_err.mean()):.4%} "
          f"(bound {MAX_ROPE_REL_ERROR:.1%})")
    assert float(rel_err.max()) < MAX_ROPE_REL_ERROR

    quant_bound = torch.where(normal_mask, E4M3_REL_BOUND * x.abs(),
                              E4M3_SUBNORMAL_ABS_BOUND * scale_per_dim)
    total_bound = quant_bound + BF16_REL_BOUND * (x.abs() + quant_bound)
    assert bool(torch.all(abs_err <= total_bound * (1.0 + 1e-3) + 1e-12))


def test_model1_rope_fp8_zero_tiny_and_non_finite():
    if not _model1_rope_fp8_available():
        return
    num_blocks, block_size = 2, 2
    # All-zero token: scale = 0, RoPE bytes = 0, dequant 0 * 0 = 0 (no NaN).
    kv = torch.zeros((num_blocks, block_size, 1, M1_D), dtype=torch.bfloat16, device=DEVICE)
    quant_kv = _quantize(kv, M1_LAYOUT)
    data, scale_rows = _m1_regions(quant_kv)
    assert bool(torch.all(_m1_rope_scale_from_scale_rows(scale_rows) == 0))
    for t in range(block_size):
        assert bool(torch.all(
            data[:, t*M1_DATA_BYTES + M1_ROPE_OFF:t*M1_DATA_BYTES + M1_DATA_BYTES] == 0))
    assert torch.equal(_dequantize(quant_kv, M1_LAYOUT), kv)

    # Tiny amax: scale is exactly amax/448 (no 2^-13 floor, no power-of-two rounding).
    tiny = _rand_kv(num_blocks=num_blocks, block_size=block_size, seed=25,
                    scale=1e-20, d=M1_D)
    quant_tiny = _quantize(tiny, M1_LAYOUT)
    _, tiny_scale_rows = _m1_regions(quant_tiny)
    tiny_scale = _m1_rope_scale_from_scale_rows(tiny_scale_rows)
    assert torch.equal(tiny_scale, _m1_expected_rope_scale(tiny).reshape(num_blocks, block_size))
    assert bool(torch.all(tiny_scale > 0))
    assert bool(torch.all(tiny_scale < 2.0 ** -13))
    tiny_dequant = _dequantize(quant_tiny, M1_LAYOUT).view(num_blocks, block_size, M1_D)
    assert bool(torch.isfinite(tiny_dequant).all())
    print(f"[MODEL1_ROPE_FP8] tiny-amax scale max {float(tiny_scale.max()):.3e}")

    # inf/nan inside the 64-dim RoPE segment: the single scale becomes inf/nan and the
    # whole segment is poisoned; NoPE stays finite.
    kv2 = _rand_kv(num_blocks=num_blocks, block_size=block_size, seed=26, d=M1_D)
    flat = kv2.view(-1, M1_D)
    flat[0, M1_D_NOPE + 3] = float("inf")
    flat[1, M1_D_NOPE + 40] = float("nan")
    quant_kv2 = _quantize(kv2, M1_LAYOUT)  # must not raise
    _, scale_rows2 = _m1_regions(quant_kv2)
    scale2 = _m1_rope_scale_from_scale_rows(scale_rows2).reshape(-1)
    assert bool(torch.isinf(scale2[0]))
    assert bool(torch.isnan(scale2[1]))
    dequant2 = _dequantize(quant_kv2, M1_LAYOUT).view(-1, M1_D)
    assert bool(torch.isnan(dequant2[0, M1_D_NOPE:]).all())
    assert bool(torch.isnan(dequant2[1, M1_D_NOPE:]).all())
    assert bool(torch.isfinite(dequant2[0, :M1_D_NOPE]).all())
    assert bool(torch.isfinite(dequant2[2:, M1_D_NOPE:]).all())


def test_model1_rope_fp8_extra_kv_scope_page_sizes():
    """
    The extra (secondary) KV cache is an independent page table quantized by the same layout,
    so its rows must be 528 B and block-major exactly like the main cache. The production
    MODEL1 configs use non-power-of-two page sizes (extra_block_size 61 / 69), which is what
    the big sparse-decoding suite exercises.
    """
    if not _model1_rope_fp8_available():
        return
    num_blocks = 3
    for page in (61, 69, 64):
        kv = _rand_kv(num_blocks=num_blocks, block_size=page, seed=page, d=M1_D)
        quant_kv = _quantize(kv, M1_LAYOUT)

        # Row width and block stride: the kernel takes the block stride from the tensor, so a
        # per-block padding (the quantizer pads to 576 B) is allowed, but never smaller.
        assert tuple(quant_kv.shape) == (num_blocks, page, 1, M1_TOKEN_BYTES)
        assert quant_kv.stride(1) == M1_TOKEN_BYTES
        assert quant_kv.stride(0) >= page * M1_TOKEN_BYTES

        data, scale_rows = _m1_regions(quant_kv)
        assert data.shape == (num_blocks, page * M1_DATA_BYTES)
        assert scale_rows.shape == (num_blocks, page, M1_SCALE_ROW_BYTES)

        # The scale row is [0,7) e8m0 NoPE | [7] pad | [8,12) fp32 RoPE | [12,16) pad.
        assert int(scale_rows[..., 7].abs().sum()) == 0
        assert int(scale_rows[..., 12:16].abs().sum()) == 0
        assert torch.equal(
            _m1_rope_scale_from_scale_rows(scale_rows).reshape(-1),
            _m1_expected_rope_scale(kv),
        )

        # Round-trip: assert the *rigorous* e4m3 bound rather than a max relative error.
        # With ~10^4 rope elements the max relative error is unbounded as a reference value
        # approaches zero, so a plain `max rel < 6.5%` assertion is fragile:
        #     |x - q*s| <= 2^-4 * |x|      (normal values, half an e4m3 ulp)
        #               or 2^-10 * s       (subnormal values)
        # plus the kernel's bf16 conversion, which truncates toward zero: 2^-7 * |x|.
        dequant = _dequantize(quant_kv, M1_LAYOUT)
        rope_ref = kv.float()[..., M1_D_NOPE:]
        rope_ans = dequant.float()[..., M1_D_NOPE:]
        abs_err = (rope_ans - rope_ref).abs()
        # (num_blocks, page, 1, 1) so it broadcasts against the (num_blocks, page, 1, 64) error.
        tile_scale = _m1_expected_rope_scale(kv).reshape(num_blocks, page, 1, 1)
        bound = ((E4M3_REL_BOUND + BF16_REL_BOUND) * rope_ref.abs()
                 + 2.0 * E4M3_SUBNORMAL_ABS_BOUND * tile_scale)
        violations = int((abs_err > bound * 1.01).sum())
        assert violations == 0, f"page {page}: {violations} rope elements exceed the e4m3 bound"

        # Informational: relative error over elements that are not far below the tile scale.
        mask = rope_ref.abs() > 1e-3 * tile_scale
        rel = abs_err[mask] / rope_ref.abs()[mask]
        print(f"[MODEL1_ROPE_FP8] extra-scope page {page}: rows 528 B, rope rel(err) "
              f"max {float(rel.max()):.2%} mean {float(rel.mean()):.2%} "
              f"(e4m3-bound violations: 0/{int(abs_err.numel())})")


# ---------------------------------------------------------------------------
# 512-dim e8m0 variant: ModelType::MODEL1_ROPE_E8M0 (520 B/token, V4.1 route)
# ---------------------------------------------------------------------------

def test_model1_rope_e8m0_layout_constants_match_kernel_contract():
    # tests/quant.py constants must mirror kv_format_rope_fp8.h's model1_rope_e8m0 namespace.
    assert quant.MODEL1_ROPE_E8M0_NOPE_BYTES == M1E8_NOPE_BYTES == 448
    assert quant.MODEL1_ROPE_E8M0_NO_PE_SCALES == M1E8_NO_PE_SCALES == 7
    assert quant.MODEL1_ROPE_E8M0_NO_PE_SCALE_TILE == M1E8_NO_PE_SCALE_TILE == 64
    assert quant.MODEL1_ROPE_E8M0_ROPE_DIM == M1E8_D_ROPE == 64
    assert quant.MODEL1_ROPE_E8M0_ROPE_OFF == M1E8_ROPE_OFF == 448
    assert quant.MODEL1_ROPE_E8M0_DATA_BYTES == M1E8_DATA_BYTES == 512
    assert quant.MODEL1_ROPE_E8M0_SCALE_ROW_BYTES == M1E8_SCALE_ROW_BYTES == 8
    assert quant.MODEL1_ROPE_E8M0_ROPE_SCALE_OFF == M1E8_ROPE_SCALE_OFF == 7
    assert quant.MODEL1_ROPE_E8M0_ROPE_SCALE_BYTES == M1E8_ROPE_SCALE_BYTES == 1
    assert quant.MODEL1_ROPE_E8M0_BYTES_PER_TOKEN == M1E8_TOKEN_BYTES == 520

    # Kernel static_asserts: data region / row math, e8m0 RoPE byte = last scale byte,
    # no padding byte in the 8 B scale row (unlike the 528 B fp32 variant).
    assert M1E8_ROPE_OFF % 16 == 0
    assert M1E8_DATA_BYTES == M1E8_NOPE_BYTES + M1E8_D_ROPE
    assert M1E8_ROPE_SCALE_OFF == M1E8_NO_PE_SCALES
    assert M1E8_ROPE_SCALE_OFF + M1E8_ROPE_SCALE_BYTES == M1E8_SCALE_ROW_BYTES
    assert M1E8_TOKEN_BYTES == M1E8_DATA_BYTES + M1E8_SCALE_ROW_BYTES
    assert M1E8_TOKEN_BYTES % 8 == 0

    # 520 and 528 differ only in the scale-row length / RoPE scale encoding.
    assert M1E8_DATA_BYTES == M1_DATA_BYTES
    assert M1E8_TOKEN_BYTES + 8 == M1_TOKEN_BYTES

    # All five row widths must stay distinct (size is the format identifier).
    assert len({M1E8_TOKEN_BYTES, M1_TOKEN_BYTES, TOKEN_BYTES, 656, 584}) == 5

    # Block-major regions: data page [0, b*512) then scale page [b*512, b*520), disjoint.
    for block_size in (1, 2, 4, 61, 64, 69):
        data_end = block_size * M1E8_DATA_BYTES
        scale_end = block_size * M1E8_TOKEN_BYTES
        assert data_end == block_size * M1E8_SCALE_REGION_OFF
        assert data_end < scale_end
        assert scale_end - data_end == block_size * M1E8_SCALE_ROW_BYTES
        data_mask = torch.zeros(block_size * M1E8_TOKEN_BYTES, dtype=torch.bool)
        data_mask[:block_size * M1E8_DATA_BYTES] = True
        scale_mask = torch.zeros_like(data_mask)
        scale_mask[block_size * M1E8_SCALE_REGION_OFF:] = True
        assert int((data_mask & scale_mask).sum()) == 0
        assert bool(torch.all(data_mask | scale_mask))
        for t in (0, block_size // 2, block_size - 1):
            assert (t + 1) * M1E8_DATA_BYTES <= block_size * M1E8_SCALE_REGION_OFF
            scale_row_start = block_size * M1E8_SCALE_REGION_OFF + t * M1E8_SCALE_ROW_BYTES
            assert scale_row_start + M1E8_SCALE_ROW_BYTES <= scale_end

    assert M1E8_LAYOUT.get_meta() == (512, 448, 64, 64, 7)
    assert M1E8_LAYOUT.get_bytes_per_token() == M1E8_TOKEN_BYTES
    assert M1E8_LAYOUT.rope_quantized and M1_LAYOUT.rope_quantized


def test_model1_rope_e8m0_nope_matches_fp32_variant():
    if not _model1_rope_fp8_available():
        return
    num_blocks, block_size = 2, 4
    kv = _rand_kv(num_blocks=num_blocks, block_size=block_size, seed=31, d=M1E8_D)
    quant_520 = _quantize(kv, M1E8_LAYOUT)
    quant_528 = _quantize(kv, M1_LAYOUT)
    assert tuple(quant_520.shape) == (num_blocks, block_size, 1, M1E8_TOKEN_BYTES)
    assert tuple(quant_528.shape) == (num_blocks, block_size, 1, M1_TOKEN_BYTES)
    assert quant_520.stride(1) == M1E8_TOKEN_BYTES
    data_520, scale_520 = _m1e8_regions(quant_520)
    data_528, scale_528 = _m1_regions(quant_528)
    assert data_520.shape == data_528.shape   # both data pages are b*512 bytes

    for t in range(block_size):
        # NoPE e4m3 data bytes are identical to the 528 B fp32 variant (MODEL1 scheme).
        assert torch.equal(
            data_520[:, t*M1E8_DATA_BYTES:t*M1E8_DATA_BYTES + M1E8_NOPE_BYTES],
            data_528[:, t*M1_DATA_BYTES:t*M1_DATA_BYTES + M1_NOPE_BYTES])
        # The 7 e8m0 NoPE scale bytes are identical; 520 has no fp32 slot / padding.
        assert torch.equal(
            scale_520[:, t, :M1E8_NO_PE_SCALES],
            scale_528[:, t, :M1_NO_PE_SCALES])
    # Both variants address the RoPE data at data offset 448.
    assert M1E8_ROPE_OFF == M1_ROPE_OFF == 448


def test_model1_rope_e8m0_rope_scale_and_roundtrip():
    if not _model1_rope_fp8_available():
        return
    num_blocks, block_size = 4, 8
    kv = _rand_kv(num_blocks=num_blocks, block_size=block_size, seed=32, d=M1E8_D)
    quant_520 = _quantize(kv, M1E8_LAYOUT)
    data, scale_rows = _m1e8_regions(quant_520)
    scale = _m1e8_rope_scale_from_scale_rows(scale_rows)
    expected = _m1e8_expected_rope_scale(kv).reshape(num_blocks, block_size)

    # The RoPE scale is an e8m0 byte -- 2 ** (byte - 127), always a power of two --
    # unlike the 528 B variant's arbitrary fp32 scale. Compare against the independently
    # computed `_cast_scale_inv_to_ue8m0(amax/448)` with a tiny rtol: the scale is a power
    # of two either way (the e8m0 byte decoding is exact), so any difference can only come
    # from the fp32 pow/log2 formula itself.
    assert torch.allclose(scale, expected, rtol=1e-6, atol=0.0)
    assert bool(torch.all(scale >= expected * (1.0 - 1e-6)))
    assert bool(torch.all(scale < expected * (1.0 + 1e-6) * 2.0))
    assert torch.equal(scale.view(torch.int32) & 0x007FFFFF,
                       torch.zeros_like(scale.view(torch.int32)))
    byte = scale_rows[..., M1E8_ROPE_SCALE_OFF].to(torch.int32)
    assert torch.equal(byte << 23, scale.view(torch.int32))

    # Addressing + reference dequant: token t's RoPE bytes at data[t*512 + 448, +64),
    # all multiplied by the same per-token e8m0 scale.
    q_rope_bytes = torch.stack([
        data[:, t*M1E8_DATA_BYTES + M1E8_ROPE_OFF:t*M1E8_DATA_BYTES + M1E8_DATA_BYTES]
        for t in range(block_size)
    ], dim=1)                                                 # (num_blocks, block_size, 64) uint8
    q_rope = q_rope_bytes.contiguous().view(torch.float8_e4m3fn).to(torch.float32)
    dequant_kv = _dequantize(quant_520, M1E8_LAYOUT).view(num_blocks, block_size, M1E8_D)
    assert torch.equal(dequant_kv[:, :, M1E8_D_NOPE:],
                       quant._dequant_product_to_bf16(q_rope, scale.unsqueeze(-1)))

    x = kv.view(num_blocks, block_size, M1E8_D)[:, :, M1E8_D_NOPE:].float()
    y = dequant_kv[:, :, M1E8_D_NOPE:].float()
    scale_per_dim = scale.unsqueeze(-1).expand(-1, -1, M1E8_D_ROPE)
    abs_err = (y - x).abs()
    normal_mask = x.abs() >= (2.0 ** -6) * scale_per_dim
    rel_err = (abs_err / x.abs().clamp_min(1e-30))[normal_mask]
    print(f"[MODEL1_ROPE_E8M0] RoPE (1 e8m0 scale / 64 dims) relative error: "
          f"max={float(rel_err.max()):.4%} mean={float(rel_err.mean()):.4%} "
          f"(bound {MAX_ROPE_REL_ERROR:.1%})")
    assert float(rel_err.max()) < MAX_ROPE_REL_ERROR

    # A power-of-two scale makes q * scale exact in bf16 (q has 4 significant bits),
    # so the strict e4m3 round-to-nearest bound holds without a bf16 rounding term.
    quant_bound = torch.where(normal_mask, E4M3_REL_BOUND * x.abs(),
                              E4M3_SUBNORMAL_ABS_BOUND * scale_per_dim)
    assert bool(torch.all(abs_err <= quant_bound * (1.0 + 1e-3) + 1e-12))

    # Compare against the 528 B fp32 variant (purely informational).
    dequant_528 = _dequantize(_quantize(kv, M1_LAYOUT), M1_LAYOUT).view(
        num_blocks, block_size, M1_D).float()
    rel_528 = ((dequant_528[:, :, M1_D_NOPE:] - x).abs()
               / x.abs().clamp_min(1e-30))[normal_mask]
    print(f"[MODEL1_ROPE_E8M0] vs fp32-528: e8m0 max={float(rel_err.max()):.4%} "
          f"mean={float(rel_err.mean()):.4%} | fp32 max={float(rel_528.max()):.4%} "
          f"mean={float(rel_528.mean()):.4%}")
    assert float(rel_528.max()) < MAX_ROPE_REL_ERROR


def test_model1_rope_e8m0_zero_tiny_and_non_finite():
    if not _model1_rope_fp8_available():
        return
    num_blocks, block_size = 2, 2
    # All-zero token: e8m0 floor scale 2 ** -13 (byte 114), RoPE bytes 0, dequant 0.
    kv = torch.zeros((num_blocks, block_size, 1, M1E8_D), dtype=torch.bfloat16, device=DEVICE)
    quant_kv = _quantize(kv, M1E8_LAYOUT)
    data, scale_rows = _m1e8_regions(quant_kv)
    assert bool(torch.all(scale_rows[..., M1E8_ROPE_SCALE_OFF] == 114))  # 2 ** (114-127)
    assert bool(torch.all(_m1e8_rope_scale_from_scale_rows(scale_rows) == 2.0 ** -13))
    for t in range(block_size):
        assert bool(torch.all(
            data[:, t*M1E8_DATA_BYTES + M1E8_ROPE_OFF:
                 t*M1E8_DATA_BYTES + M1E8_DATA_BYTES] == 0))
    assert torch.equal(_dequantize(quant_kv, M1E8_LAYOUT), kv)

    # Tiny amax: unlike the 528 B fp32 variant (which keeps the real tiny scale), the e8m0
    # variant hits its 1e-4 floor -> scale 2 ** -13 and all RoPE values underflow to 0.
    tiny = _rand_kv(num_blocks=num_blocks, block_size=block_size, seed=33,
                    scale=1e-20, d=M1E8_D)
    quant_tiny = _quantize(tiny, M1E8_LAYOUT)
    _, tiny_scale_rows = _m1e8_regions(quant_tiny)
    tiny_scale = _m1e8_rope_scale_from_scale_rows(tiny_scale_rows)
    assert bool(torch.all(tiny_scale == 2.0 ** -13))
    tiny_dequant = _dequantize(quant_tiny, M1E8_LAYOUT).view(num_blocks, block_size, M1E8_D)
    tiny_err = (tiny_dequant[:, :, M1E8_D_NOPE:].float()
                - tiny.view(num_blocks, block_size, M1E8_D)[:, :, M1E8_D_NOPE:].float()).abs()
    assert float(tiny_err.max()) <= E4M3_SUBNORMAL_ABS_BOUND * (2.0 ** -13)
    print(f"[MODEL1_ROPE_E8M0] tiny-amax uses e8m0 floor 2**-13; max abs err "
          f"{float(tiny_err.max()):.3e}")

    # inf/nan inside the RoPE segment: the e8m0 byte becomes NaN (0xFF) or saturates to
    # the max finite byte. Decoding 0xFF gives +inf (0 * inf = NaN) and a saturated huge
    # scale still turns the quantized 0/NaN bytes into 0/NaN -- never finite garbage.
    kv2 = _rand_kv(num_blocks=num_blocks, block_size=block_size, seed=34, d=M1E8_D)
    flat = kv2.view(-1, M1E8_D)
    flat[0, M1E8_D_NOPE + 3] = float("inf")
    flat[1, M1E8_D_NOPE + 40] = float("nan")
    quant_kv2 = _quantize(kv2, M1E8_LAYOUT)  # must not raise
    _, scale_rows2 = _m1e8_regions(quant_kv2)
    byte2 = scale_rows2[..., M1E8_ROPE_SCALE_OFF].reshape(-1).to(torch.int32)
    scale2 = _m1e8_rope_scale_from_scale_rows(scale_rows2).reshape(-1)
    dequant2 = _dequantize(quant_kv2, M1E8_LAYOUT).view(-1, M1E8_D)
    rope0 = dequant2[0, M1E8_D_NOPE:]
    rope1 = dequant2[1, M1E8_D_NOPE:]
    if bool(torch.isfinite(scale2[0])):
        # Saturated to the max finite e8m0 value: q in {0, NaN}, so the segment is 0/NaN.
        assert bool(torch.all(torch.isnan(rope0) | (rope0 == 0)))
        assert bool(torch.isnan(rope0).any())
    else:
        assert bool(torch.isnan(rope0).all())
    # NaN -> e8m0 NaN byte -> +inf on decode (or saturate); either way the segment is NaN.
    assert int(byte2[1]) >= 254
    assert bool(torch.isnan(rope1).all())
    # NoPE stays finite and unaffected tokens keep finite RoPE.
    assert bool(torch.isfinite(dequant2[0, :M1E8_D_NOPE]).all())
    assert bool(torch.isfinite(dequant2[1, :M1E8_D_NOPE]).all())
    assert bool(torch.isfinite(dequant2[2:, M1E8_D_NOPE:]).all())


def test_existing_v32_layout_still_keeps_bf16_rope():
    kv = _rand_kv(seed=9)
    quant_v32 = _quantize(kv, FP8KVCacheLayout.V32_FP8Sparse)
    assert tuple(quant_v32.shape) == (kv.shape[0], kv.shape[1], 1, 656)
    assert quant_v32.stride(1) == 656
    dequant_v32 = _dequantize(quant_v32, FP8KVCacheLayout.V32_FP8Sparse)
    assert torch.equal(dequant_v32[..., D_NOPE:], kv[..., D_NOPE:])


def test_existing_model1_layout_still_keeps_bf16_rope():
    # The MODEL1 branch is untouched (the quant.py diff is additive); its scale dtype
    # float8_e8m0fnu has narrower CPU operator support than e4m3, so probe it first.
    try:
        torch.zeros(1, dtype=torch.float8_e8m0fnu).to(torch.bfloat16)
    except Exception as exc:  # pragma: no cover - depends on the torch build
        print(f"[skip] this torch build lacks CPU float8_e8m0fnu casts: {exc!r}")
        return
    kv = _rand_kv(seed=10, d=512)  # MODEL1: d_qk = 448 NoPE + 64 bf16 RoPE
    quant_m1 = _quantize(kv, FP8KVCacheLayout.MODEL1_FP8Sparse)
    assert quant_m1.shape[-1] == 584
    dequant_m1 = _dequantize(quant_m1, FP8KVCacheLayout.MODEL1_FP8Sparse)
    assert tuple(dequant_m1.shape) == tuple(kv.shape)
    assert torch.equal(dequant_m1[..., 448:], kv[..., 448:])


# ---------------------------------------------------------------------------
# GPU subcommands: --ab / --determinism / --compare / --bench
#
# flash_mla / lib / ref / kernelkit are imported inside the functions below only, so
# pytest can collect the CPU cases on a machine where the CUDA extension is not built.
# ---------------------------------------------------------------------------

LAYOUT_ENVS = ("FLASH_MLA_ROPE_FP8_KV", "FLASH_MLA_MODEL1_ROPE_FP8_KV",
               "FLASH_MLA_MODEL1_ROPE_E8M0_KV")
DEFAULT_LAYOUT = "FLASH_MLA_MODEL1_ROPE_FP8_KV"


def _parse_layout(value):
    """--layout: comma separated layout env names; empty means the baseline layout."""
    names = tuple(name.strip() for name in value.split(",") if name.strip())
    unknown = [name for name in names if name not in LAYOUT_ENVS]
    if unknown:
        print("unknown layout env(s): " + ", ".join(unknown)
              + f" (choices: {', '.join(LAYOUT_ENVS)})")
        return None
    return names


@contextlib.contextmanager
def layout(names):
    """Set the layout env vars (empty/None = baseline) and restore the previous values.

    generate_testcase_for_decode quantizes the KV cache from the env, so the context has
    to wrap build() and not only the kernel call.
    """
    saved = {name: os.environ.pop(name, None) for name in LAYOUT_ENVS}
    try:
        for name in names:
            os.environ[name] = "1"
        yield
    finally:
        for name in LAYOUT_ENVS:
            os.environ.pop(name, None)
        for name, value in saved.items():
            if value is not None:
                os.environ[name] = value


def build(case, seed):
    """Build one decode testcase inside the current layout context; returns (p, t).

    The case table carries the case-specific fields; the flattened decode flags are fixed
    here (h_kv=1, varlen, no inner run loop) and a table's own "seed" is replaced by the
    caller's seed so the A/B, determinism and bench streams stay comparable.
    """
    import lib

    options = dict(case)
    for fixed in ("seed", "num_runs", "h_kv", "is_varlen"):
        options.pop(fixed, None)
    p = lib.RawTestParamForDecode(h_q=options.pop("h_q", 64), h_kv=1, is_varlen=True,
                                  num_runs=0, seed=seed, **options).to_test_param()
    t = lib.generate_testcase_for_decode(p)
    torch.cuda.synchronize()
    return p, t


def _decode(p, t):
    """Run the kernel once with a fresh metadata object; returns (out, lse)."""
    import flash_mla
    import lib

    meta, _ = flash_mla.get_mla_metadata()
    out, lse = lib.run_flash_mla_decode(p, t, meta, None)
    torch.cuda.synchronize()
    return out, lse


def evaluate(p, t):
    """Kernel against the torch reference: (allclose, max |out err|, max |lse err|)."""
    import kernelkit as kk
    import ref

    out, lse = _decode(p, t)
    ref_out, ref_lse = ref.ref_sparse_attn_decode(p, t)
    out_ok = kk.check_is_allclose("out", out, ref_out, abs_tol=1e-3,
                                  rel_tol=2.01 / 128, cos_diff_tol=2e-5, quiet=True)
    lse_ok = kk.check_is_allclose("lse", lse, ref_lse, abs_tol=1e-6,
                                  rel_tol=8.01 / 65536, quiet=True)
    out_err = float((out.float() - ref_out.float()).abs().max())
    lse_err = float((lse.float() - ref_lse.float()).abs().max())
    return out_ok and lse_ok, out_err, lse_err


def time_case(p, t, reps, warmup=3):
    """Per-call latency in microseconds (one metadata object, `warmup` calls discarded)."""
    import flash_mla
    import lib

    meta, _ = flash_mla.get_mla_metadata()
    for _ in range(warmup):
        lib.run_flash_mla_decode(p, t, meta, None)
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(reps):
        lib.run_flash_mla_decode(p, t, meta, None)
    torch.cuda.synchronize()
    return (time.perf_counter() - start) / reps * 1e6     # microseconds per call


def _gpu_arch():
    """gcnArchName of device 0 without the feature suffix; '' when CUDA is unusable."""
    if not torch.cuda.is_available():
        return ""
    try:
        return str(torch.cuda.get_device_properties(0).gcnArchName).split(":")[0]
    except Exception:  # pragma: no cover - depends on the torch build
        return ""


def _init_gpu(precision, num_threads=None):
    """Process-wide defaults every decode script applies before building tensors."""
    torch.cuda.set_device(0)
    torch.set_default_device("cuda:0")
    torch.set_default_dtype(torch.bfloat16)
    torch.set_float32_matmul_precision(precision)
    if num_threads:
        torch.set_num_threads(num_threads)


# --- --ab: element-level CPU error stats + end-to-end GPU A/B on the same case ---------

# (name, layout) in report order; the first one is the baseline.
AB_LAYOUTS = [
    ("584-model1", quant.FP8KVCacheLayout.MODEL1_FP8Sparse),
    ("528-fp32", quant.FP8KVCacheLayout.MODEL1_ROPE_FP8),
    ("520-e8m0", quant.FP8KVCacheLayout.MODEL1_ROPE_E8M0),
]
BASELINE_NAME = AB_LAYOUTS[0][0]

# Cases: plain 512 decode, and 512 + extra KV cache + dynamic topk_length (varlen).
AB_CASES = {
    "512": dict(
        b=2, h_q=64, s_q=3, h_kv=1, s_kv=1024, is_varlen=True, topk=576,
        block_size=64, d_qk=512, d_v=512,
        check_correctness=False, num_runs=0, seed=2026,
    ),
    "512-extra": dict(
        b=2, h_q=64, s_q=3, h_kv=1, s_kv=1024, is_varlen=True, topk=576,
        block_size=64, extra_s_k=512, extra_topk=64, extra_block_size=69,
        have_topk_length=True, have_extra_topk_length=True,
        enable_attn_sink=True, d_qk=512, d_v=512,
        check_correctness=False, num_runs=0, seed=2027,
    ),
}


def cpu_quant_stats(seed=2026, num_blocks=4, block_size=8):
    """Quantize the same 512-dim bf16 KV with each layout and report CPU element error."""
    print("=" * 100)
    print("[CPU] 512-dim KV cache quantization error per layout (same random bf16 input)")
    print("=" * 100)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    kv = (torch.randn((num_blocks, block_size, 1, 512), generator=generator,
                      dtype=torch.float32, device="cpu") / 10).to(torch.bfloat16)
    x = kv.reshape(-1, 512).float()
    d_nope = 448

    dequantized = {}
    ok = True
    for name, cache_layout in AB_LAYOUTS:
        try:
            q = quant.quantize_k_cache(kv, cache_layout)
            dq = quant.dequantize_k_cache(q, cache_layout).reshape(-1, 512).float()
        except Exception as exc:
            print(f"[CPU] {name:10s} SKIP (torch lacks the required float8 casts): {exc!r}")
            ok = False
            continue
        dequantized[name] = dq
        rope_err = (dq[:, d_nope:] - x[:, d_nope:]).abs()
        rope_rel = rope_err / x[:, d_nope:].abs().clamp_min(1e-30)
        nope_err = (dq[:, :d_nope] - x[:, :d_nope]).abs()
        nope_rel = nope_err / x[:, :d_nope].abs().clamp_min(1e-30)
        print(f"[CPU] {name:10s} row={cache_layout.get_bytes_per_token():3d} B  "
              f"rope rel err max={float(rope_rel.max()):7.4%} mean={float(rope_rel.mean()):7.4%}"
              f" | nope rel err max={float(nope_rel.max()):7.4%} "
              f"mean={float(nope_rel.mean()):7.4%}")

    if ok:
        # The NoPE part is quantized identically in all layouts -> exact same bytes.
        base = dequantized[BASELINE_NAME]
        for name, _ in AB_LAYOUTS[1:]:
            same_nope = torch.equal(base[:, :d_nope], dequantized[name][:, :d_nope])
            print(f"[CPU] {name:10s} NoPE dequant identical to {BASELINE_NAME}: {same_nope}")
            assert same_nope, f"{name} NoPE should be identical to {BASELINE_NAME}"
    print()
    return ok


def _rel_l2(a, b):
    """||a - b|| / ||b||, ignoring positions that are non-finite in either tensor."""
    a = a.double()
    b = b.double()
    mask = torch.isfinite(a) & torch.isfinite(b)
    if mask.sum() == 0:
        return float("nan")
    a = a[mask]
    b = b[mask]
    denom = b.norm()
    return float((a - b).norm() / denom) if denom > 0 else float("nan")


def _cos_diff(a, b):
    """1 - cos(a, b) over finite positions."""
    a = a.double().flatten()
    b = b.double().flatten()
    mask = torch.isfinite(a) & torch.isfinite(b)
    a = a[mask]
    b = b[mask]
    denom = (a.norm() * b.norm())
    return float(1.0 - (a @ b) / denom) if denom > 0 else float("nan")


def _fmt(value):
    return "n/a" if value != value else f"{value:.3e}"


def _print_row(label, ref_pair, cur_pair):
    out_rel = _rel_l2(cur_pair[0], ref_pair[0])
    out_cos = _cos_diff(cur_pair[0], ref_pair[0])
    lse_rel = _rel_l2(cur_pair[1], ref_pair[1])
    lse_cos = _cos_diff(cur_pair[1], ref_pair[1])
    print(f"[GPU] {label:24s} out rel_l2={_fmt(out_rel):>10s}  out cos_diff={_fmt(out_cos):>10s}"
          f"  lse rel_l2={_fmt(lse_rel):>10s}  lse cos_diff={_fmt(lse_cos):>10s}")


def _set_scopes_to_layout(t, cache_layout, originals):
    """Quantize the pristine bf16 KV (saved in `originals`) with `cache_layout` into each scope."""
    for scope, blocked_k_bf16 in originals:
        qcache = quant.quantize_k_cache(blocked_k_bf16, cache_layout)
        # `blocked_k` is what the reference / other consumers see; the kernel reads
        # `blocked_k_quantized`.
        scope.blocked_k_quantized = qcache
        scope.blocked_k = quant.dequantize_k_cache(qcache, cache_layout)
        scope.fp8_kvcache_layout = cache_layout


def gpu_ab(case_name):
    """End-to-end A/B on one case: all three layouts quantize the same pristine bf16 KV."""
    import flash_mla

    raw = AB_CASES[case_name]
    # Force the bf16 path while generating, otherwise the layout env var would already
    # quantize the cache and the three layouts would not see identical values.
    with layout(()):
        os.environ["FLASH_MLA_DECODE_BF16"] = "1"
        try:
            p, t = build(raw, raw["seed"])
        finally:
            os.environ.pop("FLASH_MLA_DECODE_BF16", None)

    # Pristine bf16 KV caches (the same tensors are reused for every layout).
    originals = [(t.kv_scope, t.kv_scope.blocked_k)]
    if t.extra_kv_scope is not None:
        originals.append((t.extra_kv_scope, t.extra_kv_scope.blocked_k))

    results = {}
    for name, cache_layout in AB_LAYOUTS:
        _set_scopes_to_layout(t, cache_layout, originals)
        out, lse = _decode(p, t)
        results[name] = (out.float().clone(), lse.float().clone())

    # Optional bf16 (no FP8 KV quantization) reference for the plain case. The bf16
    # sparse decode path does not support the extra KV cache, so only try it there.
    bf16_ref = None
    if t.extra_kv_scope is None:
        try:
            meta, _ = flash_mla.get_mla_metadata()
            original_kv = originals[0][1]
            out_bf16, lse_bf16 = flash_mla.flash_mla_with_kvcache(
                t.q, original_kv, None, None, p.d_v, meta, None,
                t.sm_scale, False, False,
                t.kv_scope.indices_in_kvcache, t.attn_sink, None, None,
                t.kv_scope.topk_length, None)
            torch.cuda.synchronize()
            bf16_ref = (out_bf16.float(), lse_bf16.float())
        except Exception as exc:  # pragma: no cover - depends on the kernel build
            print(f"[GPU] bf16 reference SKIP: {exc!r}")

    print("=" * 100)
    print(f"[GPU] case {case_name}: {dict(raw)}")
    print("=" * 100)
    baseline = results[BASELINE_NAME]
    print(f"[GPU] baseline = {BASELINE_NAME} "
          f"({AB_LAYOUTS[0][1].get_bytes_per_token()} B/token)")
    for name, cache_layout in AB_LAYOUTS[1:]:
        _print_row(f"{name}({cache_layout.get_bytes_per_token()}B) vs baseline",
                   baseline, results[name])
    _print_row("520-e8m0 vs 528-fp32", results["528-fp32"], results["520-e8m0"])

    if bf16_ref is not None:
        print("[GPU] vs bf16 KV cache (no FP8 quantization):")
        for name, cache_layout in AB_LAYOUTS:
            _print_row(f"{name}({cache_layout.get_bytes_per_token()}B) vs bf16",
                       bf16_ref, results[name])
    else:
        print("[GPU] bf16 reference not available for this case")
    print()


def run_ab(args):
    """--ab: CPU stats first, then the GPU A/B only when a gfx93x device is present."""
    case_names = list(AB_CASES) if args.case in (None, "all") else [args.case]
    unknown = [name for name in case_names if name not in AB_CASES]
    if unknown:
        print("unknown case(s): " + ", ".join(unknown)
              + f" (choices: {', '.join(AB_CASES)}, all)")
        return 2

    try:
        cpu_quant_stats(seed=args.seed)
    except Exception:
        traceback.print_exc()
        print("[CPU] quantization statistics failed")

    arch = _gpu_arch()
    if not arch:
        print("[GPU] skip: CUDA is not available; GPU A/B comparison skipped.")
        print("SKIP no CUDA device")
        return 0
    if not arch.startswith("gfx93"):
        print(f"[GPU] skip: arch {arch} is not gfx93x; GPU A/B comparison skipped.")
        print(f"SKIP unsupported arch {arch}")
        return 0
    print(f"[GPU] using arch {arch}")

    # Same global setup as the other decode test scripts.
    _init_gpu("high", num_threads=32)
    status = 0
    for case_name in case_names:
        try:
            gpu_ab(case_name)
        except Exception:
            traceback.print_exc()
            print(f"[GPU] case {case_name} FAILED")
            status = 1
    return status


# --- --determinism: same case N times, compare out/lse bitwise ------------------------

# Same shapes as tests/test_flash_mla_sparse_decoding_h32.py so a failure reproduces there.
# "512-extra" mirrors the production MODEL1 config with a non-power-of-two extra page (61).
DET_CASES = {
    "576": dict(d_qk=576, b=2, s_q=3, s_kv=1024, topk=576, block_size=69,
                enable_attn_sink=True, have_topk_length=True),
    "512": dict(d_qk=512, b=2, s_q=3, s_kv=1024, topk=576, block_size=64,
                enable_attn_sink=True, have_topk_length=True),
    "512-extra": dict(d_qk=512, b=4, s_q=3, s_kv=512, topk=576, block_size=64,
                      extra_s_k=1024, extra_topk=576, extra_block_size=61,
                      enable_attn_sink=True, have_topk_length=True,
                      have_extra_topk_length=True),
}


def _digest(tensor):
    """Short content hash so two process invocations can be compared by log diff."""
    raw = tensor.contiguous().view(torch.uint8).cpu().numpy().tobytes()
    return hashlib.sha256(raw).hexdigest()[:16]


def _det_skip(reason):
    print("DET_SKIP " + json.dumps(dict(reason=reason)))
    return 0


def det_run_case(name, runs):
    """Run one case `runs` times and compare out/lse bitwise.

    One metadata object is reused for all runs: the probe is after run-to-run variation of
    the kernel, not of the scheduler. The layout comes from the surrounding layout().
    """
    import flash_mla
    import lib

    options = dict(DET_CASES[name])
    p, t = build(options, 9000 + len(name))
    meta, _ = flash_mla.get_mla_metadata()

    outs, lses, hashes = [], [], []
    with torch.inference_mode():
        for _ in range(runs):
            out, lse = lib.run_flash_mla_decode(p, t, meta, None)
            torch.cuda.synchronize()
            outs.append(out.clone())
            lses.append(lse.clone())
            hashes.append(_digest(out) + ":" + _digest(lse))

    out_ok = all(torch.equal(outs[0], o) for o in outs[1:])
    lse_ok = all(torch.equal(lses[0], o) for o in lses[1:])
    diff = max((float((o.float() - outs[0].float()).abs().max()) for o in outs[1:]),
               default=0.0)
    return dict(case=name, runs=runs, out_deterministic=out_ok, lse_deterministic=lse_ok,
                max_out_abs_diff=diff, hash=hashes[0], hashes=hashes,
                extra_topk=options.get("extra_topk"))


def run_determinism(args):
    """--determinism: DET_RESULT per case, then the DET_ALL_DETERMINISTIC verdict."""
    if args.case is not None and args.case not in DET_CASES:
        print(f"unknown case {args.case!r} (choices: {', '.join(DET_CASES)})")
        return 2
    if args.runs < 1:
        print("--runs must be >= 1")
        return 2

    arch = _gpu_arch()
    if not arch:
        return _det_skip("no CUDA device")
    if not arch.startswith("gfx93"):
        return _det_skip(f"unsupported arch {arch} (need gfx93x)")
    import lib
    if lib.is_decode_bf16_kvcache():
        return _det_skip("FLASH_MLA_DECODE_BF16 is set; unset it to test the FP8 path")

    names = _parse_layout(args.layout)
    if names is None:
        return 2
    _init_gpu("highest")

    with layout(names):
        print(json.dumps(dict(arch=arch, runs=args.runs,
                              layouts=dict(d_qk_576=str(lib.get_fp8_kvcache_layout(576)),
                                           d_qk_512=str(lib.get_fp8_kvcache_layout(512))))),
              flush=True)
        results = []
        for name in ([args.case] if args.case else list(DET_CASES)):
            row = det_run_case(name, args.runs)
            results.append(row)
            print("DET_RESULT " + json.dumps(row), flush=True)
            torch.cuda.empty_cache()

    ok = all(row["out_deterministic"] and row["lse_deterministic"] for row in results)
    print("DET_ALL_DETERMINISTIC " + ("true" if ok else "false"), flush=True)
    if not ok:
        for row in results:
            if not (row["out_deterministic"] and row["lse_deterministic"]):
                print(f"  NON-DETERMINISTIC: {row['case']} "
                      f"(max |dOut| {row['max_out_abs_diff']:.3e})")
        return 1
    return 0


# --- --compare / --bench: reduced A/B suite (failure attribution + latency) -----------

def _case(**kw):
    """One benchmark-shaped decode case with the suite defaults filled in."""
    base = dict(d_qk=512, h_q=64, h_kv=1, b=4, s_q=1, s_kv=1024, topk=576, block_size=64,
                is_varlen=True, enable_attn_sink=True, have_topk_length=True)
    base.update(kw)
    return base


# Representative subset of the failing 512 space (h_q / topk / page size / b / sink) plus
# 576 controls. ~30 cases x 2 layouts: minutes instead of the full 9838-case suite.
CORRECTNESS_CASES = [
    _case(h_q=h_q, topk=topk, block_size=bs, b=b, s_q=s_q, s_kv=topk + 512,
          have_topk_length=have_len)
    for h_q in (16, 64, 128)
    for topk, bs in ((64, 2), (576, 61), (2048, 64))
    for b, s_q in ((4, 1), (74, 3))
    for have_len in (False, True)
] + [
    # The heavy case that failed the full suite (b=321) and one non-sink variant.
    _case(h_q=64, b=321, s_q=1, s_kv=512, topk=64, block_size=2, have_topk_length=False),
    _case(h_q=64, b=321, s_q=1, s_kv=2046, topk=2048, block_size=64, have_topk_length=False),
    _case(h_q=16, b=74, s_q=1, s_kv=512, topk=64, block_size=69, enable_attn_sink=False,
          have_topk_length=False),
    # Extra (secondary) KV cache variants.
    _case(h_q=64, b=4, s_q=3, s_kv=1024, topk=576, block_size=64,
          extra_s_k=1024, extra_topk=576, extra_block_size=61, have_extra_topk_length=True),
    _case(h_q=128, b=74, s_q=1, s_kv=1024, topk=576, block_size=69,
          extra_s_k=1024, extra_topk=576, extra_block_size=64,
          have_topk_length=False, have_extra_topk_length=True),
    # 576 controls: must be unaffected by any 512-dim layout switch.
    _case(d_qk=576, h_q=64, b=4, s_q=3, s_kv=1024, topk=576, block_size=69),
    _case(d_qk=576, h_q=128, b=74, s_q=1, s_kv=2048, topk=2048, block_size=64,
          have_topk_length=False),
]

BENCH_CASES = [
    _case(h_q=64, b=2, s_q=2, s_kv=16384, topk=128, block_size=256,
          extra_s_k=16384, extra_topk=512, extra_block_size=64,
          have_topk_length=False, have_extra_topk_length=True),
    _case(h_q=128, b=2, s_q=2, s_kv=32768, topk=2048, block_size=64,
          have_topk_length=False),
    _case(d_qk=576, h_q=64, b=2, s_q=2, s_kv=32768, topk=2048, block_size=64,
          have_topk_length=False),
]


def run_layout(names, cases, seed_base):
    """Evaluate every case under one layout; returns {case index: (ok, out_err, lse_err)}."""
    results = {}
    with layout(names):
        for idx, case in enumerate(cases):
            p, t = build(case, seed_base + idx)
            try:
                results[idx] = evaluate(p, t)
            except Exception as exc:  # report and keep going: one case must not hide the rest
                results[idx] = (False, float("nan"), float("nan"))
                print(f"  case {idx} raised {type(exc).__name__}: {exc}", flush=True)
            torch.cuda.empty_cache()
    return results


def phase_correctness(new_names, cases):
    """Diff the failure sets of baseline vs new layout; exit 1 only for new regressions."""
    print("=" * 100)
    print(f"[correctness] {len(cases)} cases x 2 layouts "
          f"(baseline vs {'+'.join(new_names) or 'baseline'})")
    print("=" * 100)
    base = run_layout((), cases, 7000)
    new = run_layout(new_names, cases, 7000)

    only_base, only_new, both_fail = [], [], []
    for idx in range(len(cases)):
        ok_b, ok_n = base[idx][0], new[idx][0]
        if ok_b and not ok_n:
            only_new.append(idx)
        elif not ok_b and ok_n:
            only_base.append(idx)
        elif not ok_b and not ok_n:
            both_fail.append(idx)

    for idx in only_new:
        print(f"[REGRESSION] case {idx}: {cases[idx]}")
        print(f"             base out/lse err {base[idx][1]:.3e}/{base[idx][2]:.3e} -> "
              f"new {new[idx][1]:.3e}/{new[idx][2]:.3e}")
    for idx in only_base:
        print(f"[EDGE] case {idx} fails only on baseline: {cases[idx]}")

    if only_new:
        verdict = "regression" if not only_base else "mixed"
    elif both_fail:
        verdict = "pre-existing"
    else:
        verdict = "identical"
    summary = dict(verdict=verdict, cases=len(cases),
                   base_fail=len(only_base) + len(both_fail),
                   new_fail=len(only_new) + len(both_fail),
                   failed_in_both=both_fail, failed_only_new=only_new,
                   failed_only_base=only_base)
    print("CMP_SUMMARY " + json.dumps(summary), flush=True)
    return 0 if verdict in ("identical", "pre-existing") else 1


def phase_bench(new_names, reps):
    """Latency of the new layout vs the baseline on a few benchmark-shaped cases."""
    print("=" * 100)
    print(f"[bench] {len(BENCH_CASES)} cases x 2 layouts, {reps} reps per case")
    print("=" * 100)
    rows = []
    for idx, case in enumerate(BENCH_CASES):
        with layout(()):
            p, t = build(case, 8000 + idx)
            base_us = time_case(p, t, reps)
        with layout(new_names):
            p, t = build(case, 8000 + idx)
            new_us = time_case(p, t, reps)
        row = dict(case=idx, d_qk=case["d_qk"], b=case["b"], h_q=case["h_q"],
                   topk=case["topk"], base_us=round(base_us, 1), new_us=round(new_us, 1),
                   ratio=round(new_us / base_us, 4))
        rows.append(row)
        print("PERF_RESULT " + json.dumps(row), flush=True)
        torch.cuda.empty_cache()
    print("PERF_SUMMARY " + json.dumps(rows), flush=True)
    return 0


def _gpu_or_skip():
    """Return the gfx93x arch, or None after printing the historical SKIP line."""
    arch = _gpu_arch()
    if not arch:
        print("SKIP no CUDA device")
        return None
    if not arch.startswith("gfx93"):
        print(f"SKIP unsupported arch {arch}")
        return None
    return arch


def run_compare(args):
    """--compare: are the d_qk=512 tolerance failures pre-existing or new regressions?"""
    names = _parse_layout(args.layout)
    if names is None:
        return 2
    arch = _gpu_or_skip()
    if arch is None:
        return 0
    _init_gpu("highest")
    cases = CORRECTNESS_CASES[:args.limit] if args.limit else CORRECTNESS_CASES
    print(json.dumps(dict(arch=arch, new_layout=names, correctness_cases=len(cases))),
          flush=True)
    return phase_correctness(names, cases)


def run_bench(args):
    """--bench: per-call latency of the new layout relative to the baseline layout."""
    names = _parse_layout(args.layout)
    if names is None:
        return 2
    if args.reps < 1:
        print("--reps must be >= 1")
        return 2
    arch = _gpu_or_skip()
    if arch is None:
        return 0
    _init_gpu("highest")
    print(json.dumps(dict(arch=arch, new_layout=names, bench_cases=len(BENCH_CASES))),
          flush=True)
    return phase_bench(names, args.reps)


def main(argv):
    """Parse the subcommand and dispatch; with none, print a hint and exit 0."""
    parser = argparse.ArgumentParser(
        prog="test_rope_fp8_kv.py",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--ab", action="store_true",
                        help="CPU quantization-error stats + GPU A/B of the 584/528/520 layouts")
    action.add_argument("--determinism", action="store_true",
                        help="rerun the same decode case N times and compare out/lse bitwise")
    action.add_argument("--compare", action="store_true",
                        help="attribute d_qk=512 tolerance failures: baseline vs --layout")
    action.add_argument("--bench", action="store_true",
                        help="per-call latency of --layout vs the baseline layout")
    parser.add_argument("--layout", default=DEFAULT_LAYOUT,
                        help="comma separated layout env names for the 'new' run "
                             f"(choices: {', '.join(LAYOUT_ENVS)}; default: {DEFAULT_LAYOUT}; "
                             "empty = baseline)")
    parser.add_argument("--runs", type=int, default=10, help="--determinism repetitions")
    parser.add_argument("--reps", type=int, default=20, help="--bench repetitions per case")
    parser.add_argument("--case", help="single case name for --ab/--determinism (see --list)")
    parser.add_argument("--limit", type=int, help="--compare: only the first N cases")
    parser.add_argument("--seed", type=int, default=2026, help="--ab CPU stats seed")
    parser.add_argument("--list", action="store_true", help="print the case tables and exit")
    args = parser.parse_args(argv)

    if args.list:
        print(json.dumps(dict(ab=AB_CASES, determinism=DET_CASES,
                              correctness=CORRECTNESS_CASES, bench=BENCH_CASES), indent=2))
        return 0
    if args.ab:
        return run_ab(args)
    if args.determinism:
        return run_determinism(args)
    if args.compare:
        return run_compare(args)
    if args.bench:
        return run_bench(args)

    print("hint: add --ab | --determinism | --compare | --bench "
          "(CPU cases: python -m pytest tests/test_rope_fp8_kv.py); see --help")
    return 0


# ---------------------------------------------------------------------------------------------
# 16 B alignment of the KV cache (host-side TORCH_CHECK)
#
# The decode kernels issue 16-byte vector loads, so both the base pointer and the page stride must
# be 16 B aligned. 656/608/528 rows are 16 B multiples, so they are fine for any page count;
# 584/520 are only 8 B aligned, so an odd page count needs page-tail padding from the producer.
# ---------------------------------------------------------------------------------------------

def _skip_unless_gfx93x():
    if not torch.cuda.is_available():
        pytest.skip("no CUDA device")
    arch = getattr(torch.cuda.get_device_properties(0), "gcnArchName", "")
    if not arch.startswith("gfx93"):
        pytest.skip("unsupported arch " + arch)


def _raw_cache(num_blocks, page_block_size, row, offset=0, page_pad=0):
    """uint8 pool viewed as [nb, pbs, 1, row]; offset/page_pad break 16 B alignment on purpose."""
    stride0 = page_block_size * row + page_pad
    buf = torch.zeros(offset + num_blocks * stride0, dtype=torch.uint8, device="cuda")
    view = buf.as_strided((num_blocks, page_block_size, 1, row),
                          (stride0, row, row, 1), offset)
    return view.view(torch.float8_e4m3fn)


def _decode_raw(kv):
    """One sparse decode against a raw cache; the cache is all zeros so the output stays finite."""
    import flash_mla

    d_qk = 576 if kv.size(-1) in (656, 608) else 512
    q = torch.randn(1, 1, 64, d_qk, dtype=torch.bfloat16, device="cuda")
    idx = torch.randint(0, kv.size(0) * kv.size(1), (1, 1, 64), dtype=torch.int32, device="cuda")
    meta, _ = flash_mla.get_mla_metadata()
    out, _ = flash_mla.flash_mla_with_kvcache(q, kv, None, None, 512, meta, None,
                                              d_qk ** -0.5, False, True, idx)
    torch.cuda.synchronize()
    return out


# (row, page_block_size, base offset, page padding, expected error substring or None)
ALIGN_CASES = [
    # aligned as-is
    (656, 61, 0, 0, None),
    (608, 61, 0, 0, None),
    (528, 61, 0, 0, None),
    (584, 64, 0, 0, None),        # even page count keeps the stride a multiple of 16
    (520, 64, 0, 0, None),
    # 8-byte-only row width + odd page count without page-tail padding
    (584, 61, 0, 0, "page stride"),
    (520, 61, 0, 0, "page stride"),
    # a 16-byte row width does not excuse a misaligned page stride
    (608, 61, 0, 8, "page stride"),
    (528, 61, 0, 8, "page stride"),
    # misaligned base pointer
    (608, 61, 8, 0, "base pointer"),
    (528, 64, 8, 0, "base pointer"),
]


@pytest.mark.parametrize(
    "row,pbs,offset,pad,err", ALIGN_CASES,
    ids=[f"row{r}-p{pbs}-off{o}-pad{pad}" for r, pbs, o, pad, _ in ALIGN_CASES])
def test_host_rejects_unaligned_kv(row, pbs, offset, pad, err, monkeypatch):
    """Base pointer and page stride must be 16 B aligned; aligned caches must still work."""
    _skip_unless_gfx93x()
    if row == 520:
        monkeypatch.setenv("FLASH_MLA_ENABLE_ROPE_E8M0", "1")
    kv = _raw_cache(4, pbs, row, offset, pad)
    if err is None:
        assert torch.isfinite(_decode_raw(kv)).all()
    else:
        with pytest.raises(RuntimeError, match=err):
            _decode_raw(kv)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
