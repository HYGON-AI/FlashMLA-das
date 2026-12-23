import time
import dataclasses
from typing import Tuple, List, Dict, Optional
import copy

import rich.console
import rich.table

import os
from csv_generate import _reset_csv, _append_csv, dtype_to_name

import torch
import kernelkit as kk

import flash_mla

import lib
from lib import TestParam
from lib import RawTestParamForDecode as RawTestParam
import ref

"""
Generate testcase for unit test
"""

def is_topklength_supported(d_qk) -> bool:
    """"""
    if d_qk == 512:
        return True
    try:
        name = torch.cuda.get_device_properties(0).gcnArchName
        return "gfx936" in name or "gfx938" in name
    except Exception:
        return False

def gen_testcase() -> List[RawTestParam]:
    correctness_cases = []
    corner_cases = []
    num_heads = [16, 64, 128] if lib.is_decode_bf16_kvcache() else [16, 32, 64, 128]
    for d_qk in [576, 512]:
        for have_extra_k in ([False, True] if d_qk == 512 else [False]):
            for have_extra_topk_len in ([False, True] if have_extra_k else [False]):
                for have_topk_len in ([False, True] if is_topklength_supported(d_qk) else [False]):
                    for h_q in num_heads:
                        cur_correctness_cases = [
                            RawTestParam(b, h_q, s_q, 1, s_k, is_varlen, topk,
                                        have_topk_length=have_topk_len,
                                        enable_attn_sink=True,
                                        extra_s_k=extra_s_k,
                                        extra_topk=extra_topk,
                                        block_size=block_size,
                                        extra_block_size=extra_block_size,
                                        have_extra_topk_length=have_extra_topk_len,
                                        d_qk=d_qk,
                                        check_correctness=True,
                                        num_runs=0)
                            for (s_k, topk, block_size) in [
                                (512, 64, 2),
                                (512, 64, 64),
                                (512, 64, 69),
                                (1024, 576, 2),
                                (1024, 576, 61),
                                (2046, 2048, 2),
                                (2046, 2048, 64),
                                (2046, 2048, 576)
                            ]
                            for (extra_s_k, extra_topk, extra_block_size) in ([
                                (512, 64, 2),
                                (512, 64, 64),
                                (512, 64, 69),
                                (1024, 576, 2),
                                (1024, 576, 61),
                                (2046, 2048, 2),
                                (2046, 2048, 64),
                                (2046, 2048, 576)
                            ] if have_extra_k else [(None, None, None)])
                            for b in [4, 74, 321]
                            for s_q in [1, 3]
                            for is_varlen in ([True, False] if (b == 74 and not have_topk_len and not have_extra_topk_len) else [True])
                        ]
                        correctness_cases.extend(cur_correctness_cases)

                        cur_corner_cases = [
                            RawTestParam(b, h_q, s_q, 1, s_k, is_varlen, topk,
                                        is_all_indices_invalid=is_all_indices_invalid,
                                        have_zero_seqlen_k=have_zero_seqlen_k,
                                        have_topk_length=have_topk_len,
                                        enable_attn_sink=enable_attn_sink,
                                        extra_s_k=extra_s_k,
                                        extra_topk=extra_topk,
                                        block_size=block_size,
                                        extra_block_size=extra_block_size,
                                        have_extra_topk_length=have_extra_topk_len,
                                        d_qk=d_qk,
                                        check_correctness=True,
                                        num_runs=0,
                            )
                            for (s_k, topk, block_size) in [
                                (512, 64, 61),
                                (650, 576, 53),
                            ]
                            for (extra_s_k, extra_topk, extra_block_size) in ([
                                (512, 64, 61),
                                (650, 576, 53),
                            ] if have_extra_k else [(None, None, None)])
                            for b in [4, 74, 321]
                            for s_q in [3]
                            for is_varlen in ([True, False] if (b == 74 and not have_topk_len and not have_extra_topk_len) else [True])
                            for is_all_indices_invalid in [True, False]
                            for have_zero_seqlen_k in [True, False]
                            for enable_attn_sink in [True, False]
                            if (is_all_indices_invalid or have_zero_seqlen_k or enable_attn_sink)
                        ]
                        corner_cases.extend(cur_corner_cases)

    base_and_bszs = [
        # V3.2
        (RawTestParam(0, 128, 2, 1, 32768, True, topk=2048, d_qk=576), [2, 64, 74, 128]),
        (RawTestParam(0, 1, 4, 1, 43520, True, topk=2048, d_qk=576, block_size=64, have_topk_length=True), [2, 16]),
        # MODEL1 CONFIG1
        (RawTestParam(0, 64, 2, 1, 16384, True, topk=128, d_qk=512, extra_s_k=16384, extra_topk=512, block_size=256, extra_block_size=64), [2, 64, 74, 128, 74*2, 256]),
        # MODEL1 CONFIG2
        (RawTestParam(0, 128, 2, 1, 16384, True, topk=128, d_qk=512, extra_s_k=16384, extra_topk=1024, block_size=256, extra_block_size=64), [2, 64, 74, 128, 74*2, 256]),
        # MODEL1 CONFIG3
        (RawTestParam(0, 64, 2, 1, 16384, True, topk=128, d_qk=512, extra_s_k=16384, extra_topk=1024, block_size=256, extra_block_size=2, have_extra_topk_length=True), [2, 64, 74, 128, 74*2, 256]),
        # MODEL1 CONFIG4
        (RawTestParam(0, 128, 2, 1, 16384, True, topk=128, d_qk=512, extra_s_k=16384, extra_topk=1024, block_size=256, extra_block_size=2, have_extra_topk_length=True), [2, 64, 74, 128, 74*2, 256]),
        # DSA BF16 large topk / extra_topk coverage
        (RawTestParam(0, 64, 2, 1, 32768, True, topk=4096, d_qk=512, block_size=256, check_correctness=True, num_runs=0), [1, 2]),
        (RawTestParam(0, 128, 2, 1, 32768, True, topk=8192, d_qk=576, block_size=256, check_correctness=True, num_runs=0), [1, 2]),
        (RawTestParam(0, 64, 2, 1, 32768, True, topk=128, d_qk=512, extra_s_k=32768, extra_topk=4096, block_size=256, extra_block_size=256, check_correctness=True, num_runs=0), [1, 2]),
        (RawTestParam(0, 128, 2, 1, 32768, True, topk=128, d_qk=512, extra_s_k=32768, extra_topk=8192, block_size=256, extra_block_size=256, have_extra_topk_length=True, check_correctness=True, num_runs=0), [1, 2]),
    ]
    performance_cases = [
        # Production cases
        dataclasses.replace(base, b=b)
        for base, bszs in base_and_bszs
        for b in bszs
    ] + [
        # Peak perf cases
        RawTestParam(74*2, h_q, 2, 1, 32768, True, topk=16384, d_qk=d_qk)
        for h_q in num_heads
        for d_qk in [512, 576]
    ]

    testcases = correctness_cases + corner_cases + performance_cases
    # Seeds are assigned in execution order; keep the existing cases unchanged.
    legacy_cases = [case for case in testcases if case.h_q != 32]
    # Retain the H32 inputs used before moving these cases to the end.
    h32_cases = [
        dataclasses.replace(case, seed=index) if case.seed == -1 else case
        for index, case in enumerate(testcases) if case.h_q == 32
    ]
    cases = legacy_cases + h32_cases
    # MODEL1 main-only lengths, including the one-wave boundary on 72 CUs.
    if not lib.is_decode_bf16_kvcache():
        cases.extend(
            RawTestParam(b, 64, sq, 1, 128, False, topk=128, d_qk=512,
                         block_size=256, extra_block_size=64, extra_s_k=16384,
                         extra_topk=extra, have_topk_length=True,
                         have_extra_topk_length=False, enable_attn_sink=False,
                         check_correctness=True, num_runs=0)
            for b, sq in [(5, 1), (5, 6), (6, 6), (37, 1)]
            for extra in (512, 2048)
        )
    return cases


@dataclasses.dataclass
class Result:
    is_correct: bool
    compute_memory_ratio: float
    time_usage_per_us: float
    splitkv_time_usage_us: float
    combine_time_usage_us: float
    achieved_tflops: float
    achieved_gBps: float

_counter = kk.Counter()

@torch.inference_mode()
def test_flash_mla(p: TestParam) -> Result:
    if p.seed == -1:
        global _counter
        p.seed = _counter.next()
    assert p.decode

    print("================")
    print(f"Running on {p}")
    torch.cuda.empty_cache()

    t = lib.generate_testcase_for_decode(p)

    tile_scheduler_metadata, _ = flash_mla.get_mla_metadata()
    def run_decode():
        return lib.run_flash_mla_decode(p, t, tile_scheduler_metadata, None)
    
    # We first run the kernel once to generate output data for the correctness test
    # We must do this first, otherwise when allocating tensors for storing answers,
    # it may re-use memory that contains the correct answer, leading to false positives
    if p.check_correctness:
        torch.cuda.synchronize()
        out_ans, lse_ans = run_decode()
        torch.cuda.synchronize()
        # torch.set_printoptions(profile='full')
        # print(tile_scheduler_metadata.tile_scheduler_metadata[:, :7])
    
    # We run the performance test before generating the answer for the correctness test to avoid interference
    performance_result = Result(True, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    if p.num_runs == 0:
        performance_result = Result(True, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    else:
        result = kk.bench_kineto(run_decode, p.num_runs)
        kernel_names = result.get_kernel_names()

        if lib.is_decode_bf16_kvcache():
            if get_gcn_arch_name() in ("gfx936", "gfx92a", "gfx928"):
                main_kernel_names = [
                    "gfx93::fwd::sparse_attn_fwd_kernel<gfx93::fwd::KernelTemplate_B_H_64<",
                ]
                combine_kernel_name = "flash_fwd_mla_combine_kernel"
            else:
                main_kernel_names = [
                    "flash_mla_dsa_decode_h64_splitkv_direct_kernel",
                    "flash_mla_dsa_decode_h64_splitkv_kernel",
                    "flash_mla_dsa_decode_h64_kernel",
                ]
                combine_kernel_name = "flash_mla_splitkv_reduce_kernel"
        else:
            main_kernel_names = [
                "flash_fwd_splitkv_mla_fp8_sparse_kernel",
                "flash_fwd_fixed_splitkv_mla_fp8_sparse_kernel",
                "flash_fwd_headshare8_ropewait_mla_fp8_sparse_kernel",
                "flash_fwd_headshare8_nextraw_mla_fp8_sparse_kernel",
                "flash_fwd_gpf_mla_fp8_sparse_kernel",
            ]
            combine_kernel_name = "flash_fwd_mla_combine_kernel"
        
        # Get individual kernel time usages
        kernel_time_usages_us: Dict[str, Optional[float]] = {}
        def pick_kernel_time_usage(kernel_name: str):
            t = [kernel_name in s for s in kernel_names]
            if any(t):
                assert sum(t) == 1
                kernel_time_usages_us[kernel_name] = result.get_kernel_time(kernel_name) * 1e6
            else:
                kernel_time_usages_us[kernel_name] = None
        for main_kernel_name in main_kernel_names:
            pick_kernel_time_usage(main_kernel_name)
        pick_kernel_time_usage(combine_kernel_name)

        # Get E2E time usages
        def have_kernel(name: str):
            return kernel_time_usages_us[name] is not None

        active_main_kernel_name = next((name for name in main_kernel_names if have_kernel(name)), None)
        
        if kk.is_using_profiling_tools():
            e2e_time_usage_us = 1e6
        elif active_main_kernel_name is None:
            print("[WARNING] Cannot find decode kernel in profiler events; skip performance statistics.")
            print("Available kernels:")
            for kernel_name in kernel_names:
                print(f"  - {kernel_name}")
            e2e_time_usage_us = 0.0
        else:
            if have_kernel(combine_kernel_name):
                e2e_time_usage_us = result.get_e2e_time(active_main_kernel_name, combine_kernel_name) * 1e6
            else:
                e2e_time_usage_us = kernel_time_usages_us[active_main_kernel_name]
        assert e2e_time_usage_us is not None

        flops_and_mem_vol = lib.count_flop_and_mem_vol_for_decode(p, t)

        e2e_time_usage_s = e2e_time_usage_us / 1e6
        theoritical_compute_memory_ratio = flops_and_mem_vol.flop / flops_and_mem_vol.mem_vol
        achieved_tflops = flops_and_mem_vol.flop / e2e_time_usage_s / 1e12 if e2e_time_usage_s > 0 else 0.0
        achieved_gBps = flops_and_mem_vol.mem_vol / e2e_time_usage_s / 1e9 if e2e_time_usage_s > 0 else 0.0
        def print_kernel_time_usage(name: str, short_name: str):
            if kernel_time_usages_us[name] is not None:
                print(f'{short_name} time: {kernel_time_usages_us[name]:.1f} us')
        print(f'Compute/Memory: {theoritical_compute_memory_ratio:.2f}')
        print(f'Time (per): {e2e_time_usage_us:.1f} us')
        for main_kernel_name in main_kernel_names:
            print_kernel_time_usage(main_kernel_name, "Decode")
        print_kernel_time_usage(combine_kernel_name, "Combine")
        print(f'TFlops: {achieved_tflops:.1f}')
        print(f'GB/s: {achieved_gBps:.0f}')

        main_kernel_time_usage_us = kernel_time_usages_us[active_main_kernel_name] if active_main_kernel_name is not None else 0.0
        performance_result = Result(True, theoritical_compute_memory_ratio, e2e_time_usage_us, main_kernel_time_usage_us or 0.0, kernel_time_usages_us[combine_kernel_name] or 0.0, achieved_tflops, achieved_gBps)
    
    is_correct = True
    if p.check_correctness:
        torch.cuda.synchronize()
        with torch.profiler.record_function("reference_flash_mla"):
            out_ref, lse_ref = ref.ref_sparse_attn_decode(p, t)

        if lib.is_decode_bf16_kvcache():
            is_out_correct = kk.check_is_allclose("out", out_ans, out_ref, abs_tol=1e-3, rel_tol=2.01/128, cos_diff_tol=6e-6)
            is_correct &= is_out_correct
        else:
            is_out_correct = kk.check_is_allclose("out", out_ans, out_ref, abs_tol=1e-3, rel_tol=2.01/128, cos_diff_tol=2e-5)
            is_lse_correct = kk.check_is_allclose("lse", lse_ans, lse_ref, abs_tol=1e-6, rel_tol=8.01/65536)
            is_correct &= is_out_correct and is_lse_correct

    performance_result.is_correct = is_correct
    return performance_result

def get_gcn_arch_name() -> str:
    GPU_ARCH = torch.cuda.get_device_properties("cuda").gcnArchName
    return GPU_ARCH.split(':')[0]


def main():
    dtype = torch.bfloat16
    device = torch.device("cuda:0")
    torch.set_default_dtype(dtype)
    torch.set_default_device(device)
    torch.cuda.set_device(device)
    torch.set_float32_matmul_precision('high')
    torch.set_num_threads(32)
    _reset_csv(f"{os.path.splitext(os.path.basename(__file__))[0]}_{'bf16' if lib.is_decode_bf16_kvcache() else 'fp8'}.csv")

    raw_testcases = gen_testcase()
    testcases = [t.to_test_param() for t in raw_testcases]
    if lib.is_decode_bf16_kvcache():
        bf16_testcases = []
        seen_bf16_cases = set()
        for t in testcases:
            if t.d_qk == 576:
                t = dataclasses.replace(t, d_qk=512)
            if not lib.is_bf16_decode_supported_param(t):
                continue
            key = dataclasses.asdict(t)
            key["decode"] = tuple(key["decode"].items()) if key["decode"] is not None else None
            key = tuple(key.items())
            if key in seen_bf16_cases:
                continue
            seen_bf16_cases.add(key)
            bf16_testcases.append(t)
        testcases = bf16_testcases

    print(f"{kk.colors['CYAN_BG']}{len(testcases)} testcases to run{kk.colors['CLEAR']}")
    # Record the KV cache layout in the log: the FP8 layouts are selected by environment
    # variables, and a failure list is only interpretable together with the layout used.
    print("KV layouts: d_qk=576 -> %s | d_qk=512 -> %s"
          % (lib.get_fp8_kvcache_layout(576), lib.get_fp8_kvcache_layout(512)), flush=True)

    is_no_cooldown = lib.is_no_cooldown()
    num_testcases_len = len(str(len(testcases)))
    failed_cases = []
    results: List[Tuple[TestParam, Result]] = []
    for testcase_idx, testcase in enumerate(testcases):
        if testcase != testcases[0] and testcase.num_runs > 0 and not is_no_cooldown:
            time.sleep(0.3) # Cooldown
        print(f"[{testcase_idx+1:{num_testcases_len}d}/{len(testcases)}, {testcase_idx/len(testcases)*100:3.0f}%]  ", end='')
        result = test_flash_mla(testcase)
        results.append((testcase, result))

        if testcase.num_runs > 0:
            topk_str = f"{testcase.topk}" if testcase.decode.extra_topk is None else f"{testcase.topk}+{testcase.decode.extra_topk}"
            _append_csv({
                "b": testcase.decode.b, "s_q": testcase.s_q, "s_kv": testcase.s_kv, "topk": topk_str,
                "h_q": testcase.h_q, "h_kv": testcase.h_kv, "d_qk": testcase.d_qk, "d_v": testcase.d_v,
                "is_varlen": testcase.decode.is_varlen, "block_size": testcase.decode.block_size,
                "extra_s_k": testcase.decode.extra_s_k, "extra_block_size": testcase.decode.extra_block_size,
                "have_extra_topk_length": testcase.decode.have_extra_topk_length,
                "compute_memory_ratio": result.compute_memory_ratio, "time_us": result.time_usage_per_us,
                "splitkv_time_us": result.splitkv_time_usage_us, "combine_time_us": result.combine_time_usage_us,
                "tflops": result.achieved_tflops, "gbps": result.achieved_gBps,
            })

        if not result.is_correct:
            failed_cases.append(testcase)
            # Default is fail-fast: the first incorrect case ends the run. Set
            # FLASH_MLA_TEST_NO_FAILFAST=1 to keep going and get the full picture; the summary
            # at the end lists every failed case and the process exits non-zero.
            if os.environ.get("FLASH_MLA_TEST_NO_FAILFAST", "").lower() not in ("1", "true", "yes", "y"):
                import sys
                sys.exit(1)

    console = rich.console.Console(width=120)
    table = rich.table.Table(show_header=True, header_style="bold cyan")
    table.add_column("topk")
    table.add_column("Bsz")
    table.add_column("h_q&k")
    table.add_column("sq")
    table.add_column("sk")
    table.add_column("d_qk")
    table.add_column("Feats")
    table.add_column("C/M")
    table.add_column("TFlops")
    table.add_column("GBps")
    table.add_column("us")
    table.add_column(" ")

    for testcase, result in results:
        assert testcase.decode
        topk_str = f"{testcase.topk}" if testcase.decode.extra_topk is None else f"{testcase.topk}+{testcase.decode.extra_topk}"
        table.add_row(
            topk_str,
            str(testcase.decode.b),
            f"{testcase.h_q:3d} {testcase.h_kv}",
            str(testcase.s_q),
            str(testcase.s_kv),
            str(testcase.d_qk),
            " V"[testcase.decode.is_varlen] + " L"[testcase.have_topk_length] + " E"[testcase.decode.have_extra_topk_length],
            f"{result.compute_memory_ratio:3.0f}",
            f"{result.achieved_tflops:3.0f}",
            f"{result.achieved_gBps:4.0f}",
            f"{result.time_usage_per_us:4.1f}",
            "" if result.is_correct else "X"
        )
    console.print(table)

    def geomean(l) -> float:
        import numpy
        return numpy.exp(numpy.mean(numpy.log(l)))
    
    num_correct_testcases = [result.is_correct for t, result in results if t.check_correctness].count(True)
    num_correctness_cases = sum([1 for t in testcases if t.check_correctness])
    if num_correct_testcases == num_correctness_cases:
        print(f"{kk.colors['GREEN_BG']}{num_correct_testcases}/{num_correctness_cases} correctness cases passed{kk.colors['CLEAR']}")
    else:
        print(f"{kk.colors['RED_BG']}{num_correct_testcases}/{num_correctness_cases} correctness cases passed{kk.colors['CLEAR']}")
        for t in failed_cases:
            print(f"\t{t},")

    if failed_cases:
        import sys
        sys.exit(1)

    valid_achieved_tflops = [result.achieved_tflops for _, result in results if result.achieved_tflops > 0.1]
    if len(valid_achieved_tflops) > 0:
        achieved_tflops_geomean = geomean(valid_achieved_tflops)    # > 0.1 to prune out correctness cases
        print(f"TFlops     geomean: {achieved_tflops_geomean:.1f}")
    

if __name__ == "__main__":
    main()
