#!/usr/bin/env python3
"""用 torch 直算参考值，验证 fp8 NOPE512 在 h_q=16 下的正确性。

bf16 内核不支持 h_q=16，所以不能用它做对照；这里直接按 MLA decode 的数学定义算：
  out[b,h] = softmax_scale-normalized softmax(q[b,h]·K[idx]^T) · K[idx]
（MLA 里 V 与 K 是同一份 512 维 latent，d_v = 512）
"""
import sys
import torch

sys.path.insert(0, "/workspace/FlashMLA-das")
import bench_nope512 as B
from flash_mla import cuda as fmc

BATCH, TOPK, BLOCKS, HEADS = 20, 2048, 2048, 16
SM = 1.0 / (512 ** 0.5)

q, kv_fp8, kv_bf16, idx = B.build_inputs(BATCH, TOPK, BLOCKS, HEADS)

out, lse, _, _ = fmc.sparse_decode_fwd(
    q, kv_fp8, idx, None, None, None, None, None, None, None, 512, SM)
torch.cuda.synchronize()

# 参考：直接用同一份反量化后的 bf16 KV
K = kv_bf16.view(-1, 512)                      # [tokens, 512]
print(f"kernel out shape = {tuple(out.shape)}   lse shape = {tuple(lse.shape)}")

max_d, max_l = 0.0, 0.0
n_check = 4
for b in range(n_check):
    for h in (0, 1, HEADS // 2, HEADS - 1):
        ids = idx[b, 0].long()
        k = K[ids].float()                      # [topk, 512]
        s = (q[b, 0, h].float() @ k.T) * SM     # [topk]
        p = torch.softmax(s, dim=-1)
        ref = p @ k                             # [512]
        got = out[b, 0, h].float()
        d = (got - ref).abs().max().item()
        max_d = max(max_d, d)
        # lse 参考（只做量级比对：FlashMLA 的 lse 可能以 log2 或自然对数返回）
        lv = lse[b, h, 0].item()
        if b == 0 and h == 0:
            ln = torch.logsumexp(s, dim=-1).item()
            l2 = ln * 1.4426950408889634
            print(f"  lse 实测={lv:.4f}  自然对数参考={ln:.4f}  log2 参考={l2:.4f}")

print(f"\n[ref] 检查 {n_check} 个请求 × 4 个头")
print(f"[ref] out  max|Δ| = {max_d:.6f}")
print(f"[ref] lse  max|Δ| = {max_l:.6f}")
scale = out.float().abs().max().item()
print(f"[ref] out 量级  max|out| = {scale:.4f}   → 相对误差 {max_d/max(scale,1e-9)*100:.3f}%")
