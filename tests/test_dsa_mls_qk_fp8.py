"""dsa_mls QK-FP8 快速路径回归（gfx938 / d_qk=576 / topk=2048）。

覆盖：
  1. bf16 基线 vs torch 参考；
  2. QK-FP8（FLASH_MLA_DSA_FP8_QK=1）vs bf16 基线：rel_l2 必须**非 0**（为 0 说明静默回退了
     bf16 kernel），并限制在 fp8 量化误差量级内；
  3. QK-FP8 + attn_sink（含 ±inf、h128 的 q_head_start=64 偏移）；
  4. 非法索引（-1 / >=s_kv / INT_MAX、排序后 -1 在末尾、不排序的首批全非法、
     整行 2048 个全非法时输出 0 / lse=-inf / max_logits=-inf）；
  5. 公共接口 flash_mla_sparse_fwd 在 s_kv>=65536 且 QK env 时可达 QK kernel（含带 sink 的用例）；
  6. PV 开关与 sink 的互斥（QK+PV+sink 走 QK-only；仅 PV+sink 回落 phase1 BF16）；
  7. 性能对比：s_q=5950 / s_kv=85000 上 bf16 resident、bf16 fast、QK-only、
     QK-only + 非法索引（guard 全部生效）的端到端耗时，量化 guard 常开的代价。

为什么大部分用例直接调 flash_mla.cuda.sparse_prefill_fwd：
  Python 接口 flash_mla.flash_mla_sparse_fwd 默认对 d576 会补全长 topk_length，
  而 dsa_mls 的 topk==2048 路径不接受 topk_length（会回退 phase1）。
  设 FLASH_MLA_DSA_FP8_QK=1 后接口会放行（见 check_public_case）。

为什么性能用例不跑 torch 参考：
  s_q=5950 / s_kv=85000 时 ref_sparse_attn_fwd 要 gather [5950, 2048, 576] 的 fp32 KV，
  约 28 GB，单卡放不下；正确性以 bf16 fast kernel 的输出为参考，它与 ref 的一致性
  已由第 1 项小 case 保证。

用法：
    python tests/test_dsa_mls_qk_fp8.py
    TEST_SKIP_PERF=1 python tests/test_dsa_mls_qk_fp8.py      # 跳过性能用例
    TEST_PERF_ITERS=5 python tests/test_dsa_mls_qk_fp8.py     # 每档计时次数
    TEST_PERF_SQ=5950 TEST_PERF_SKV=85000 TEST_PERF_HQ=64 ... # 自定义性能 shape
退出码 0 表示全部通过；非 gfx938 直接跳过（退出码 0）。
"""
import os
import statistics
import sys
import traceback
from functools import partial

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch

import lib
from lib import TestParam
import ref
import flash_mla.flash_mla_interface as fi
import flash_mla.cuda as fc

os.environ["FLASH_MLA_TEST_CONTIG_QKV"] = "1"   # 量化 kernel 与 dsa_mls 的 stride 假设
torch.set_default_device("cuda")

# 与 tests/test_mls_resident_prefill_regression.py（上游 resident16 回归）一致
BF16_OUT_ABS_TOL = 8e-4
BF16_OUT_REL_TOL = 3.01 / 128

FP8_MIN_REL_L2 = 1e-6     # 严格大于：确认没有静默回退 bf16
FP8_MAX_REL_L2 = 1e-2     # step-23 实测约 4.0e-3
FP8_MIN_COS = 0.9999      # 实测约 0.999992
FP8_MAX_LSE_ERR = 2e-2    # 实测约 4.7e-3
FP8_MAX_MAX_REL = 3e-2    # max_logits 相对误差（自然域）
FP8_MAX_MAX_ABS = 5e-2

PERF_SQ = int(os.environ.get("TEST_PERF_SQ", "5950"))
PERF_SKV = int(os.environ.get("TEST_PERF_SKV", "85000"))
PERF_HQ = int(os.environ.get("TEST_PERF_HQ", "64"))
PERF_ITERS = int(os.environ.get("TEST_PERF_ITERS", "3"))
SKIP_PERF = os.environ.get("TEST_SKIP_PERF", "0") == "1"


def _gcn_arch_name():
    return getattr(torch.cuda.get_device_properties(0), "gcnArchName", "")


def _set_qk_env(enabled, flags="1", pv=False):
    if enabled:
        os.environ["FLASH_MLA_DSA_FP8_QK"] = "1"
    else:
        os.environ.pop("FLASH_MLA_DSA_FP8_QK", None)
    if pv:
        os.environ["FLASH_MLA_DSA_FP8_PV"] = "1"
    else:
        os.environ.pop("FLASH_MLA_DSA_FP8_PV", None)
    os.environ["FLASH_MLA_DSA_FP8_FLAGS"] = flags
    os.environ.pop("FLASH_MLA_DISABLE_DSA_MLS_PREFILL", None)


def _set_resident(enabled):
    """None：不设 env（默认开，生产路径）；True/False：显式开关。"""
    if enabled is None:
        os.environ.pop("FLASH_MLA_ENABLE_MLS_RESIDENT_PREFILL", None)
    else:
        os.environ["FLASH_MLA_ENABLE_MLS_RESIDENT_PREFILL"] = "1" if enabled else "0"


def _make_case(s_q, s_kv, h_q, have_sink=False, invalid_mode=None, sort=True):
    p = TestParam(
        s_q=s_q, s_kv=s_kv, topk=2048,
        h_q=h_q, h_kv=1, d_qk=576, d_v=512,
        have_attn_sink=have_sink, have_topk_length=False,
        check_correctness=False, num_runs=0, seed=0,
    )
    t = lib.generate_testcase(p)
    idx = t.indices
    if invalid_mode == "mixed":
        idx[0, 0, 0:3] = torch.tensor(
            [-1, s_kv, 2147483647], dtype=torch.int32, device=idx.device)
        idx[0, 0, 1024:1026] = torch.tensor(
            [-123456, s_kv + 1], dtype=torch.int32, device=idx.device)
        if s_q > 1:
            idx[1, 0, 5:7] = torch.tensor(
                [s_kv, -1], dtype=torch.int32, device=idx.device)
    elif invalid_mode == "first_block":
        idx[0, 0, :64] = 2147483647
        if s_q > 1:
            idx[1, 0, :64] = -1
    if sort:
        idx = fi._safe_sort_sparse_indices_inplace(idx, t.kv.shape[0])
    t.indices = idx
    torch.cuda.synchronize()
    return p, t, idx


def _set_sink_heads(t, heads):
    """其余 head 置 -inf（无效果），只让指定 head +inf（输出置 0）。"""
    t.attn_sink.fill_(float("-inf"))
    for h in heads:
        t.attn_sink[h] = float("inf")


def _call(p, t, idx, sink=None):
    return fc.sparse_prefill_fwd(t.q, t.kv, idx, t.sm_scale, p.d_v, sink, None)


def _run(p, t, idx, sink=None):
    out = _call(p, t, idx, sink)
    torch.cuda.synchronize()
    return out


def _time_ms(fn, iters):
    fn()
    torch.cuda.synchronize()
    events = [(torch.cuda.Event(enable_timing=True),
               torch.cuda.Event(enable_timing=True)) for _ in range(iters)]
    for start, end in events:
        start.record()
        fn()
        end.record()
    torch.cuda.synchronize()
    return statistics.median(s.elapsed_time(e) for s, e in events)


def _rel_l2(a, b):
    a, b = a.float(), b.float()
    return ((a - b).norm() / b.norm()).item()


def _cos_sim(a, b):
    a, b = a.float().flatten(), b.float().flatten()
    return (torch.dot(a, b) / (a.norm() * b.norm())).item()


def _max_err(got, ref_max):
    got, ref_max = got.float(), ref_max.float()
    finite = bool(torch.isfinite(got).all().item())
    rel = _rel_l2(got, ref_max)
    abs_err = (got - ref_max).abs().max().item()
    return finite, rel, abs_err


def _max_ok(finite, rel, abs_err):
    return finite and rel < FP8_MAX_MAX_REL and abs_err < FP8_MAX_MAX_ABS


def check_case(s_q, s_kv, h_q):
    p, t, idx = _make_case(s_q, s_kv, h_q)
    tag = f"s_q={s_q} s_kv={s_kv} h_q={h_q}"

    # bf16 基线：h_q=64 走 mls_resident16_kernel，h_q=128 走 topk2048_fast_kernel。
    _set_qk_env(False)
    base = _run(p, t, idx)
    base_out, base_lse = base[0], base[2]
    _, ref_out_fp32, ref_max, _ = ref.ref_sparse_attn_fwd(p, t)

    try:
        torch.testing.assert_close(
            base_out.float(), ref_out_fp32,
            atol=BF16_OUT_ABS_TOL, rtol=BF16_OUT_REL_TOL,
        )
        print(f"[{tag}] bf16 vs ref: PASS")
        ok = True
    except AssertionError as e:
        print(f"[{tag}] bf16 vs ref: FAIL\n{e}")
        ok = False

    for flags in ("0", "1"):
        _set_qk_env(True, flags)
        got = _run(p, t, idx)
        out, max_logits, lse = got[0], got[1], got[2]
        rel = _rel_l2(out, base_out)
        cos = _cos_sim(out, base_out)
        lse_err = (lse.float() - base_lse.float()).abs().max().item()
        nan = bool(torch.isnan(out).any().item())
        max_ok = _max_ok(*_max_err(max_logits, ref_max))
        passed = (
            FP8_MIN_REL_L2 < rel < FP8_MAX_REL_L2
            and cos > FP8_MIN_COS
            and lse_err < FP8_MAX_LSE_ERR
            and not nan
            and max_ok
        )
        print(
            f"[{tag}] qk_fp8 flags={flags}: rel_l2={rel:.3e} cos={cos:.8f} "
            f"lse_err={lse_err:.3e} max_ok={max_ok} nan={nan} -> {'PASS' if passed else 'FAIL'}"
        )
        ok = ok and passed
        del got, out, max_logits, lse

    del base, base_out, base_lse, ref_out_fp32, ref_max
    torch.cuda.empty_cache()
    return ok


def check_sink_case(s_q, s_kv, h_q, sink_head):
    p, t, idx = _make_case(s_q, s_kv, h_q, have_sink=True)
    _set_sink_heads(t, [sink_head])
    tag = f"sink s_q={s_q} s_kv={s_kv} h_q={h_q} sink_head={sink_head}"

    _set_qk_env(True)
    qk_nosink = _run(p, t, idx, None)
    qk_sink = _run(p, t, idx, t.attn_sink)
    _, ref_out_fp32, ref_max, ref_lse = ref.ref_sparse_attn_fwd(p, t)

    sink_zero = float(qk_sink[0][:, sink_head, :].abs().max().item()) == 0.0
    other_heads = [h for h in range(h_q) if h != sink_head]
    rel_other = _rel_l2(qk_sink[0][:, other_heads, :], qk_nosink[0][:, other_heads, :])
    lse_same = float((qk_sink[2] - qk_nosink[2]).abs().max().item()) < 1e-6
    max_same = float((qk_sink[1] - qk_nosink[1]).abs().max().item()) < 1e-6
    rel = _rel_l2(qk_sink[0], ref_out_fp32)
    cos = _cos_sim(qk_sink[0], ref_out_fp32)
    lse_err = float((qk_sink[2].float() - ref_lse.float()).abs().max().item())
    max_ok = _max_ok(*_max_err(qk_sink[1], ref_max))
    nan = bool(torch.isnan(qk_sink[0]).any().item())

    passed = (
        sink_zero and lse_same and max_same and rel_other < 1e-6
        and rel < FP8_MAX_REL_L2 and cos > FP8_MIN_COS
        and lse_err < FP8_MAX_LSE_ERR and max_ok and not nan
    )
    print(
        f"[{tag}] sink_zero={sink_zero} lse_same={lse_same} max_same={max_same} "
        f"rel_other={rel_other:.3e} rel={rel:.3e} cos={cos:.8f} lse_err={lse_err:.3e} "
        f"max_ok={max_ok} nan={nan} -> {'PASS' if passed else 'FAIL'}"
    )
    del qk_nosink, qk_sink, ref_out_fp32, ref_max, ref_lse
    torch.cuda.empty_cache()
    return passed


def check_invalid_case(s_q, s_kv, h_q, invalid_mode, sort):
    p, t, idx = _make_case(s_q, s_kv, h_q, invalid_mode=invalid_mode, sort=sort)
    tag = f"invalid={invalid_mode} sort={sort} s_q={s_q} s_kv={s_kv} h_q={h_q}"
    if sort:
        # _safe_sort_sparse_indices_inplace 按升序排有效索引，非法项以 keys=INT_MAX
        # 排到末尾后回写 -1，所以断言末尾而不是开头。
        assert int(idx[0, 0, -1].item()) == -1, "sorted invalid indices should be -1 at tail"

    _set_qk_env(True)
    got = _run(p, t, idx)
    _, ref_out_fp32, ref_max, ref_lse = ref.ref_sparse_attn_fwd(p, t)
    rel = _rel_l2(got[0], ref_out_fp32)
    cos = _cos_sim(got[0], ref_out_fp32)
    lse_err = float((got[2].float() - ref_lse.float()).abs().max().item())
    max_ok = _max_ok(*_max_err(got[1], ref_max))
    nan = bool(torch.isnan(got[0]).any().item())
    passed = (
        rel < FP8_MAX_REL_L2 and cos > FP8_MIN_COS
        and lse_err < FP8_MAX_LSE_ERR and max_ok and not nan
    )
    print(
        f"[{tag}] rel={rel:.3e} cos={cos:.8f} lse_err={lse_err:.3e} "
        f"max_ok={max_ok} nan={nan} -> {'PASS' if passed else 'FAIL'}"
    )
    del got, ref_out_fp32, ref_max, ref_lse
    torch.cuda.empty_cache()
    return passed


def check_all_invalid_row():
    """整行 2048 个索引全非法：QK 不提前 return，应给出确定的 0 / -inf（非未初始化）。"""
    p, t, idx = _make_case(1, 32768, 64, sort=False)
    idx[0, 0, :] = -1
    tag = "all_invalid_row"
    _set_qk_env(True)
    got = _run(p, t, idx)
    out, max_logits, lse = got[0], got[1], got[2]
    out_zero = float(out.abs().max().item()) == 0.0
    lse_neg_inf = bool(torch.isneginf(lse).all().item())
    max_neg_inf = bool(torch.isneginf(max_logits).all().item())
    nan = bool(torch.isnan(out).any().item() or torch.isnan(lse).any().item()
               or torch.isnan(max_logits).any().item())
    passed = out_zero and lse_neg_inf and max_neg_inf and not nan
    print(
        f"[{tag}] out_zero={out_zero} lse_neg_inf={lse_neg_inf} "
        f"max_neg_inf={max_neg_inf} nan={nan} -> {'PASS' if passed else 'FAIL'}"
    )
    return passed


def check_s_q_zero():
    device = "cuda"
    q = torch.empty((0, 64, 576), dtype=torch.bfloat16, device=device)
    kv = torch.randn((32768, 1, 576), dtype=torch.bfloat16, device=device)
    idx = torch.empty((0, 1, 2048), dtype=torch.int32, device=device)
    _set_qk_env(False)
    got = fc.sparse_prefill_fwd(q, kv, idx, 0.5, 512, None, None)
    passed = (
        tuple(got[0].shape) == (0, 64, 512)
        and tuple(got[1].shape) == (0, 64)
        and tuple(got[2].shape) == (0, 64)
    )
    print(f"[s_q=0] shapes={tuple(got[0].shape)}/{tuple(got[1].shape)}/{tuple(got[2].shape)} -> "
          f"{'PASS' if passed else 'FAIL'}")
    return passed


def check_public_case(h_q):
    """公共接口 + QK env + s_kv=65536：不再注入全长 topk_length，QK 可达。"""
    p, t, idx = _make_case(64, 65536, h_q)
    tag = f"public s_q=64 s_kv=65536 h_q={h_q}"

    _set_qk_env(False)
    base = fi.flash_mla_sparse_fwd(t.q, t.kv, idx.clone(), t.sm_scale, p.d_v)
    _set_qk_env(True)
    got = fi.flash_mla_sparse_fwd(t.q, t.kv, idx.clone(), t.sm_scale, p.d_v)
    direct = _run(p, t, idx)
    torch.cuda.synchronize()

    rel = _rel_l2(got[0], base[0])
    cos = _cos_sim(got[0], base[0])
    rel_direct = _rel_l2(got[0], direct[0])
    max_finite = bool(torch.isfinite(got[1]).all().item())
    passed = (
        FP8_MIN_REL_L2 < rel < FP8_MAX_REL_L2
        and cos > FP8_MIN_COS
        and rel_direct < 1e-3
        and max_finite
    )
    print(
        f"[{tag}] rel_vs_bf16_public={rel:.3e} cos={cos:.8f} "
        f"rel_vs_direct={rel_direct:.3e} max_finite={max_finite} -> "
        f"{'PASS' if passed else 'FAIL'}"
    )
    del base, got, direct
    torch.cuda.empty_cache()
    return passed


def check_public_sink_case(h_q):
    """公共接口 + QK env + sink + s_kv=65536：不注入 topk_length，sink 生效且与直调一致。"""
    sink_head = 0 if h_q == 64 else 64
    p, t, idx = _make_case(1, 65536, h_q, have_sink=True)
    _set_sink_heads(t, [sink_head])
    tag = f"public sink s_q=1 s_kv=65536 h_q={h_q}"

    _set_qk_env(True)
    got = fi.flash_mla_sparse_fwd(
        t.q, t.kv, idx.clone(), t.sm_scale, p.d_v, attn_sink=t.attn_sink)
    direct = _run(p, t, idx, t.attn_sink)
    torch.cuda.synchronize()

    sink_zero = float(got[0][:, sink_head, :].abs().max().item()) == 0.0
    rel_direct = _rel_l2(got[0], direct[0])
    lse_same = float((got[2] - direct[2]).abs().max().item()) < 1e-6
    max_same = float((got[1] - direct[1]).abs().max().item()) < 1e-6
    passed = sink_zero and rel_direct < 1e-6 and lse_same and max_same
    print(
        f"[{tag}] sink_zero={sink_zero} rel_vs_direct={rel_direct:.3e} "
        f"lse_same={lse_same} max_same={max_same} -> "
        f"{'PASS' if passed else 'FAIL'}"
    )
    del got, direct
    torch.cuda.empty_cache()
    return passed


def check_pv_sink_exclusion():
    """有 sink 时：QK+PV 开关 → QK-only；仅 PV 开关 → phase1 BF16。"""
    p, t, idx = _make_case(16, 32768, 64, have_sink=True)
    _set_sink_heads(t, [0])
    tag = "pv_sink_exclusion"

    _set_qk_env(True, pv=False)
    qk_only = _run(p, t, idx, t.attn_sink)
    _set_qk_env(True, pv=True)
    qk_pv = _run(p, t, idx, t.attn_sink)
    _set_qk_env(False, pv=True)
    bf16_pv = _run(p, t, idx, t.attn_sink)
    _set_qk_env(False, pv=False)
    bf16 = _run(p, t, idx, t.attn_sink)

    same_qk = _rel_l2(qk_pv[0], qk_only[0]) < 1e-6
    same_bf16 = _rel_l2(bf16_pv[0], bf16[0]) < 1e-6
    passed = same_qk and same_bf16
    print(
        f"[{tag}] qk_pv==qk_only={same_qk} pv_only==bf16={same_bf16} -> "
        f"{'PASS' if passed else 'FAIL'}"
    )
    del qk_only, qk_pv, bf16_pv, bf16
    torch.cuda.empty_cache()
    return passed


def check_perf(s_q=None, s_kv=None, h_q=None):
    """s_q=5950 / s_kv=85000：bf16 resident / bf16 fast / QK / QK+guard 的端到端耗时。

    guard 只在索引含非法项时生效（每批一次 normalize 判定 + 每 block 一次 mask）；
    最后一档把两条 1024 批各注入 1 个 -1，量化 guard 全部生效时的最坏开销。
    """
    s_q = PERF_SQ if s_q is None else s_q
    s_kv = PERF_SKV if s_kv is None else s_kv
    h_q = PERF_HQ if h_q is None else h_q
    p, t, idx = _make_case(s_q, s_kv, h_q)
    tag = f"perf s_q={s_q} s_kv={s_kv} h_q={h_q}"

    _set_qk_env(False)
    _set_resident(False)
    fast = _run(p, t, idx)
    _set_qk_env(True)
    qk = _run(p, t, idx)
    rel = _rel_l2(qk[0], fast[0])
    cos = _cos_sim(qk[0], fast[0])
    lse_err = float((qk[2].float() - fast[2].float()).abs().max().item())
    nan = bool(torch.isnan(qk[0]).any().item())
    prec_ok = (
        FP8_MIN_REL_L2 < rel < FP8_MAX_REL_L2
        and cos > FP8_MIN_COS
        and lse_err < FP8_MAX_LSE_ERR
        and not nan
    )
    del qk

    _set_qk_env(False)
    _set_resident(None)
    resident = _run(p, t, idx)
    rel_res = _rel_l2(resident[0], fast[0])
    del resident, fast
    torch.cuda.empty_cache()

    _set_qk_env(False)
    _set_resident(None)
    t_res = _time_ms(partial(_call, p, t, idx), PERF_ITERS)
    _set_qk_env(False)
    _set_resident(False)
    t_fast = _time_ms(partial(_call, p, t, idx), PERF_ITERS)
    _set_qk_env(True)
    _set_resident(False)
    t_qk = _time_ms(partial(_call, p, t, idx), PERF_ITERS)
    guard_idx = idx.clone()
    guard_idx[:, 0, 0] = -1
    guard_idx[:, 0, 1024] = -1
    t_guard = _time_ms(partial(_call, p, t, guard_idx), PERF_ITERS)

    spd_fast = t_fast / t_qk
    spd_res = t_res / t_qk
    g_delta = t_guard - t_qk
    g_pct = g_delta / t_qk * 100.0
    print(
        f"[{tag}] ms: bf16_resident={t_res:.3f} bf16_fast={t_fast:.3f} qk={t_qk:.3f} "
        f"qk_guard={t_guard:.3f} | spd_qk_vs_fast={spd_fast:.3f} "
        f"spd_qk_vs_resident={spd_res:.3f} guard_delta={g_delta:+.3f}ms ({g_pct:+.1f}%) | "
        f"rel_vs_bf16={rel:.3e} cos={cos:.8f} lse_err={lse_err:.3e} "
        f"resident_vs_fast={rel_res:.3e} nan={nan} -> {'PASS' if prec_ok else 'FAIL'}"
    )
    del p, t, idx, guard_idx
    torch.cuda.empty_cache()
    return prec_ok


def main():
    gcn = _gcn_arch_name()
    if "gfx938" not in gcn:
        print(f"[SKIP] dsa_mls QK-FP8 只在 gfx938 上生效，当前 {gcn!r}")
        return 0

    _set_qk_env(False)
    _set_resident(None)

    checks = [
        ("base h64", lambda: check_case(s_q=64, s_kv=32768, h_q=64)),
        ("base h128", lambda: check_case(s_q=64, s_kv=32768, h_q=128)),
        ("sink h64", lambda: check_sink_case(s_q=3, s_kv=32768, h_q=64, sink_head=0)),
        ("sink h128 offset", lambda: check_sink_case(s_q=3, s_kv=32768, h_q=128, sink_head=64)),
        ("sink s_q=1", lambda: check_sink_case(s_q=1, s_kv=32768, h_q=64, sink_head=0)),
        ("invalid sorted", lambda: check_invalid_case(64, 32768, 64, "mixed", True)),
        ("invalid first block", lambda: check_invalid_case(64, 32768, 64, "first_block", True)),
        ("invalid first block unsorted", lambda: check_invalid_case(16, 32768, 64, "first_block", False)),
        ("invalid unsorted", lambda: check_invalid_case(16, 32768, 64, "mixed", False)),
        ("all invalid row", check_all_invalid_row),
        ("s_q=0", check_s_q_zero),
        ("public h64", lambda: check_public_case(h_q=64)),
        ("public h128", lambda: check_public_case(h_q=128)),
        ("public sink h64", lambda: check_public_sink_case(h_q=64)),
        ("public sink h128", lambda: check_public_sink_case(h_q=128)),
        ("pv sink exclusion", check_pv_sink_exclusion),
    ]
    if not SKIP_PERF:
        checks.append(("perf 5950/85000", check_perf))

    all_ok = True
    for name, fn in checks:
        try:
            ok = fn()
        except Exception:
            print(f"[{name}] EXCEPTION")
            traceback.print_exc()
            ok = False
        all_ok = all_ok and ok

    _set_qk_env(False)
    _set_resident(None)
    print("ALL TESTS PASSED" if all_ok else "SOME TESTS FAILED")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
