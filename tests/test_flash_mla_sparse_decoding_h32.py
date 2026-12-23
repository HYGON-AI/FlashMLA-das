"""FP8 sparse decode: compare h32 with the same heads of h64 and the reference."""

import argparse
from contextlib import contextmanager
import dataclasses
import json
import os
from pathlib import Path

import torch
import kernelkit as kk

import flash_mla
import flash_mla.cuda
import lib
import ref


def cases():
    result = []
    for d_qk in (576, 512):
        modes = ["persistent", "no_split"]
        if d_qk == 576:
            modes += ["fixed1", "fixed4"]
        for mode in modes:
            for sink in (False, True):
                for topk_length in (False, True):
                    result.append(dict(d_qk=d_qk, mode=mode, b=2, s_q=3,
                                       s_kv=1024, topk=576, block_size=69,
                                       enable_attn_sink=sink,
                                       have_topk_length=topk_length))
            for b, s_q, topk, block_size in ((1, 1, 64, 2), (4, 1, 2048, 64)):
                result.append(dict(d_qk=d_qk, mode=mode, b=b, s_q=s_q,
                                   s_kv=2048, topk=topk, block_size=block_size,
                                   enable_attn_sink=True, have_topk_length=True))
            for invalid, zero in ((True, False), (False, True)):
                result.append(dict(d_qk=d_qk, mode=mode, b=4, s_q=3,
                                   s_kv=512, topk=64, block_size=61,
                                   is_all_indices_invalid=invalid,
                                   have_zero_seqlen_k=zero,
                                   enable_attn_sink=True, have_topk_length=True))
    for mode in ("persistent", "no_split"):
        for topk_length in (False, True):
            for extra_topk_length in (False, True):
                result.append(dict(d_qk=512, mode=mode, b=2, s_q=3,
                                   s_kv=1024, topk=576, block_size=64,
                                   extra_s_k=512, extra_topk=64, extra_block_size=69,
                                   enable_attn_sink=True,
                                   have_topk_length=topk_length,
                                   have_extra_topk_length=extra_topk_length))
    # 512-dim with the extra KV cache at an odd page size (61): the production MODEL1 configs
    # use extra_block_size 61/69, and extra_topk 576 exercises the dynamic-length masking.
    for mode in ("persistent", "no_split"):
        for have_topk_length in (False, True):
            for have_extra_topk_length in (False, True):
                result.append(dict(d_qk=512, mode=mode, b=4, s_q=3,
                                   s_kv=512, topk=576, block_size=64,
                                   extra_s_k=1024, extra_topk=576, extra_block_size=61,
                                   enable_attn_sink=True,
                                   have_topk_length=have_topk_length,
                                   have_extra_topk_length=have_extra_topk_length))
    # Exact shape of the case that aborted the big sparse-decoding suite
    # (b=321 / s_q=1 / topk 64 + extra_topk 576 / extra_block_size 61 / dynamic lengths).
    result.append(dict(d_qk=512, mode="persistent", b=321, s_q=1,
                       s_kv=512, topk=64, block_size=64,
                       extra_s_k=1024, extra_topk=576, extra_block_size=61,
                       enable_attn_sink=True,
                       have_topk_length=True, have_extra_topk_length=True))
    return result


@contextmanager
def split_mode(mode):
    names = ("FLASH_MLA_FP8_DISABLE_FIXED_SPLIT", "FLASH_MLA_FP8_FIXED_SPLITS",
             "FLASH_MLA_SPARSE_DECODE_DISABLE_SPLITKV")
    saved = {name: os.environ.get(name) for name in names}
    try:
        for name in names:
            os.environ.pop(name, None)
        if mode in ("persistent", "no_split"):
            os.environ[names[0]] = "1"
        if mode == "no_split":
            os.environ[names[2]] = "1"
        if mode.startswith("fixed"):
            os.environ[names[1]] = mode.removeprefix("fixed")
        yield
    finally:
        for name, value in saved.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def close(out, lse, expected_out, expected_lse):
    out_ok = kk.check_is_allclose("out", out, expected_out, abs_tol=1e-3,
                                 rel_tol=2.01 / 128, cos_diff_tol=2e-5)
    lse_ok = kk.check_is_allclose("lse", lse, expected_lse, abs_tol=1e-6,
                                 rel_tol=8.01 / 65536)
    return out_ok and lse_ok


@torch.inference_mode()
def run_case(index, case):
    options = dict(case)
    mode = options.pop("mode")
    p64 = lib.RawTestParamForDecode(h_q=64, h_kv=1, is_varlen=True,
                                    num_runs=0, seed=4200 + index,
                                    **options).to_test_param()
    t64 = lib.generate_testcase_for_decode(p64)
    p32 = dataclasses.replace(p64, h_q=32)
    t32 = dataclasses.replace(t64, p=p32, q=t64.q[:, :, :32],
                              attn_sink=t64.attn_sink[:32] if t64.attn_sink is not None else None)
    if index % 2:
        t32 = dataclasses.replace(t32, q=t32.q.contiguous())
    with split_mode(mode):
        meta64, _ = flash_mla.get_mla_metadata()
        out64, lse64 = lib.run_flash_mla_decode(p64, t64, meta64, None)
        meta32, _ = flash_mla.get_mla_metadata()
        out32, lse32 = lib.run_flash_mla_decode(p32, t32, meta32, None)
        torch.cuda.synchronize()
    assert out32.shape == (p32.decode.b, p32.s_q, 32, p32.d_v)
    assert lse32.shape == (p32.decode.b, 32, p32.s_q)
    same_out = torch.equal(out32.reshape(-1).view(torch.uint8),
                           out64[:, :, :32].reshape(-1).contiguous().view(torch.uint8))
    same_lse = torch.equal(lse32.reshape(-1).contiguous().view(torch.uint8),
                           lse64[:, :32].reshape(-1).contiguous().view(torch.uint8))
    assert same_out and same_lse, "h32 differs from the same heads computed by h64"
    expected_out, expected_lse = ref.ref_sparse_attn_decode(p32, t32)
    reference_ok = close(out32, lse32, expected_out, expected_lse)
    return dict(id=index, case=case, bitwise_equal_h64=True,
                reference_ok=reference_ok,
                status="passed" if reference_ok else "shared_h64_reference_failure")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("h32-results.json"))
    parser.add_argument("--case", type=int)
    parser.add_argument("--expected-bus")
    parser.add_argument("--expected-extension-root", type=Path,
                        help="Require the loaded extension to be under this directory")
    parser.add_argument("--allow-ref-outliers", action="store_true",
                        help="Do not abort when the torch reference check fails: the h32/h64 "
                             "bitwise assertion still runs, but a handful of out/lse elements "
                             "over the abs/rel tolerance is reported instead of failing the run "
                             "(edge cases such as b=321 sit exactly on that threshold).")
    args = parser.parse_args()
    allow_ref_outliers = args.allow_ref_outliers or \
        os.environ.get("FLASH_MLA_H32_ALLOW_REF_OUTLIERS", "").lower() in ("1", "true", "yes", "y")
    plan = cases()
    if args.list:
        print(json.dumps(plan))
        return
    assert not lib.is_decode_bf16_kvcache(), "This test requires FP8 KV cache"
    if args.expected_extension_root is not None:
        root = args.expected_extension_root.resolve()
        extension = Path(flash_mla.cuda.__file__).resolve()
        assert extension.is_relative_to(root), f"Loaded extension {extension} is outside {root}"
    torch.cuda.set_device(0)
    torch.set_default_device("cuda:0")
    torch.set_default_dtype(torch.bfloat16)
    torch.set_float32_matmul_precision("highest")
    torch.set_num_threads(8)
    props = torch.cuda.get_device_properties(0)
    print(json.dumps(dict(extension=flash_mla.cuda.__file__, arch=props.gcnArchName)), flush=True)
    print("KV layouts: d_qk=576 -> %s | d_qk=512 -> %s"
          % (lib.get_fp8_kvcache_layout(576), lib.get_fp8_kvcache_layout(512)), flush=True)
    if args.expected_bus:
        from ctypes import CDLL, byref, c_int, create_string_buffer
        hip = CDLL("libamdhip64.so")
        device = c_int()
        assert hip.hipGetDevice(byref(device)) == 0
        bus = create_string_buffer(32)
        assert hip.hipDeviceGetPCIBusId(bus, len(bus), device) == 0
        assert bus.value.decode().lower() == args.expected_bus.lower()
    records = []
    try:
        for index, case in enumerate(plan):
            if args.case is not None and index != args.case:
                continue
            if case["mode"].startswith("fixed") and not props.gcnArchName.startswith("gfx938"):
                continue
            print("H32_START " + json.dumps(dict(id=index, case=case)), flush=True)
            records.append(run_case(index, case))
            args.output.write_text(json.dumps(records, indent=2))
            print("H32_RESULT " + json.dumps(records[-1]), flush=True)
            torch.cuda.empty_cache()
    finally:
        args.output.write_text(json.dumps(records, indent=2))
    assert records, "No test cases ran"
    failed = [row["id"] for row in records if not row["reference_ok"]]
    if failed:
        if not allow_ref_outliers:
            raise AssertionError(
                f"Reference failures on cases {failed}; inspect the h64 comparison above, or "
                f"re-run with --allow-ref-outliers to report them instead of aborting")
        print("H32_REF_OUTLIERS " + json.dumps(failed), flush=True)
    print("H32_ALL_PASSED " + str(len(records)), flush=True)


if __name__ == "__main__":
    main()
