#!/usr/bin/env python3
"""micro-bench: 新 fp8 NOPE512 sparse decode vs 现有 bf16 路径

对照思路（等价于生产里的两条路）：
  基准(bf16)  : KV 先 dequant 成 bf16（1024 B/token），走 sparse_bf16_dsa
  新版(fp8)   : KV 直接是 fp8 打包布局（512 B latent + 4×fp32 scale = 528 B/token），走 sparse_fp8 NOPE512
两条路喂的是**同一份数值**（fp8 就是 bf16 量化来的），所以 out/lse 应当几乎一致。

用法：
  python3 bench_nope512.py [--batch 20] [--topk 2048] [--blocks 512] [--iters 50]
"""
import argparse
import os
import sys

import torch

REPO = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, REPO)

import flash_mla  # noqa: E402
from flash_mla import cuda as flash_mla_cuda  # noqa: E402

print(f"[env] flash_mla <- {flash_mla.__file__}")
print(f"[env] device = {torch.cuda.get_device_name(0)}  torch={torch.__version__}")

D = 512          # kv_lora_rank，无 rope
PAGE = 64
SCALE_GROUPS = 4  # 每 128 维一个 fp32 scale
FP8_ROW = D + SCALE_GROUPS * 4           # 528
BF16_ROW = D * 2                          # 1024


def build_inputs(b, topk, blocks, h_q, seed=0):
    torch.manual_seed(seed)
    dev = "cuda"
    k_bf16 = torch.randn(blocks * PAGE, D, device=dev, dtype=torch.bfloat16) * 0.5

    # per-128 分组量化到 fp8_e4m3
    groups = k_bf16.view(-1, SCALE_GROUPS, 128)
    # 注意：k_bf16 是 bf16，amax 也会是 bf16；scale 必须是 fp32（kernel 按 float* 读）
    amax = groups.abs().amax(dim=-1, keepdim=True).float().clamp_min(1e-6)
    fp8_max = 448.0
    scales = (amax / fp8_max).squeeze(-1)                    # [N, 4] float32
    q = (groups / scales.unsqueeze(-1)).to(torch.float8_e4m3fn)
    deq = (q.float() * scales.unsqueeze(-1)).to(torch.bfloat16)  # bf16 参照值

    # fp8 KV: [blocks, PAGE, 1, 528]；前 512 是 fp8，后 16 是 4 个 fp32 scale
    kv_fp8 = torch.zeros(blocks, PAGE, 1, FP8_ROW, device=dev, dtype=torch.uint8)
    k8 = q.view(torch.uint8).view(blocks, PAGE, 1, D)
    kv_fp8[..., :D] = k8
    kv_fp8[..., D:] = scales.view(torch.uint8).view(blocks, PAGE, 1, SCALE_GROUPS * 4)

    # bf16 KV: [blocks, PAGE, 1, 1024]
    kv_bf16 = deq.view(blocks, PAGE, 1, D).contiguous()

    # indices: 每个请求随机选 topk 个 token
    total = blocks * PAGE
    idx = torch.randint(0, total, (b, 1, topk), device=dev, dtype=torch.int32)

    q_bf16 = torch.randn(b, 1, h_q, D, device=dev, dtype=torch.bfloat16) * 0.5
    return q_bf16, kv_fp8, kv_bf16, idx


def run(q, kv, idx, sm_scale):
    out, lse, meta, splits = flash_mla_cuda.sparse_decode_fwd(
        q, kv, idx,
        None, None,          # topk_length, attn_sink
        None, None,          # tile_scheduler_metadata, num_splits
        None, None, None,    # extra_kv, extra_indices, extra_topk_length
        512, sm_scale,
    )
    return out, lse


def bench(fn, iters, warmup=10):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ev0, ev1 = torch.cuda.Event(True), torch.cuda.Event(True)
    ev0.record()
    for _ in range(iters):
        fn()
    ev1.record()
    torch.cuda.synchronize()
    return ev0.elapsed_time(ev1) / iters * 1000.0  # µs/call


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, default=20)
    ap.add_argument("--topk", type=int, default=2048)
    ap.add_argument("--blocks", type=int, default=512)
    ap.add_argument("--heads", type=int, default=64)
    ap.add_argument("--iters", type=int, default=50)
    a = ap.parse_args()

    sm_scale = 1.0 / (D ** 0.5)
    q, kv_fp8, kv_bf16, idx = build_inputs(a.batch, a.topk, a.blocks, a.heads)

    print(f"\n[input] b={a.batch} topk={a.topk} heads={a.heads} "
          f"kv_fp8={tuple(kv_fp8.shape)} kv_bf16={tuple(kv_bf16.shape)}")

    out_f, lse_f = run(q, kv_fp8, idx, sm_scale)
    bf16_ok = a.heads in (64, 128)   # bf16 路径只支持 64/128 头
    if bf16_ok:
        out_b, lse_b = run(q, kv_bf16, idx, sm_scale)
    torch.cuda.synchronize()

    if not bf16_ok:
        print("\n[correctness] 跳过（bf16 路径不支持 h_q != 64/128）")
        t_f = bench(lambda: run(q, kv_fp8, idx, sm_scale), a.iters)
        print(f"\n[perf] fp8 NOPE512 : {t_f:8.1f} µs/call  (h_q={a.heads})")
        return

    dif = (out_f.float() - out_b.float()).abs()
    print(f"\n[correctness] out  max|Δ|={dif.max().item():.5f}  mean|Δ|={dif.mean().item():.6f}")
    print(f"[correctness] lse  max|Δ|={(lse_f - lse_b).abs().max().item():.5f}")
    ref = out_b.float()
    cos = torch.nn.functional.cosine_similarity(
        out_f.float().flatten(), ref.flatten(), dim=0).item()
    print(f"[correctness] cosine(fp8, bf16) = {cos:.6f}")

    t_f = bench(lambda: run(q, kv_fp8, idx, sm_scale), a.iters)
    t_b = bench(lambda: run(q, kv_bf16, idx, sm_scale), a.iters)
    print(f"\n[perf] fp8 NOPE512 : {t_f:8.1f} µs/call")
    print(f"[perf] bf16 baseline: {t_b:8.1f} µs/call")
    print(f"[perf] 变化          : {(t_f - t_b) / t_b * 100:+.1f}%")


if __name__ == "__main__":
    main()
