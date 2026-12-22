import argparse
import math
import random

import os
from csv_generate import _reset_csv, _append_csv, dtype_to_name

import torch
import triton

from flash_mla import flash_mla_with_kvcache_fp8, get_mla_decoding_metadata_dense_fp8
torch.set_printoptions(precision=4, profile="default", sci_mode=False)

def scaled_dot_product_attention(query, key, value, h_q, h_kv, is_causal=False, k_scale=1.0):
    query = query.float()
    heads_per_kv = h_q // h_kv
    s_q, d = query.shape[-2:]
    s_k, dv = value.shape[-2:]
    out = torch.empty((h_q, s_q, dv), dtype=torch.float32, device=query.device)
    lse = torch.empty((h_q, s_q), dtype=torch.float32, device=query.device)
    causal_mask = None
    if is_causal:
        q_positions = torch.arange(s_q, device=query.device)[:, None]
        k_positions = torch.arange(s_k, device=query.device)[None, :]
        causal_mask = k_positions > q_positions + s_k - s_q
    # Share each KV head across small query-head groups without materializing
    # the repeated FP32 K/V tensors (about 59 GiB in the reported failing case).
    for kv_head in range(h_kv):
        key_head = key[kv_head].float() * k_scale
        value_head = value[kv_head].float() * k_scale
        first = kv_head * heads_per_kv
        stop = first + heads_per_kv
        for start in range(first, stop, 16):
            end = min(start + 16, stop)
            scores = query[start:end].reshape(-1, d) @ key_head.transpose(0, 1)
            scores = scores.view(end - start, s_q, s_k)
            scores /= math.sqrt(d)
            if causal_mask is not None:
                scores.masked_fill_(causal_mask, float("-inf"))
            lse[start:end] = scores.logsumexp(dim=-1)
            weights = scores.softmax(dim=-1)
            out[start:end] = (weights.reshape(-1, s_k) @ value_head).view(end - start, s_q, dv)
    return out, lse


def reference_mla(q, blocked_k, cache_seqlens, max_seqlen_pad, dv, causal,
                  init_dtype, descale_q=None, descale_k=None):
    b, s_q, h_q, d = q.shape
    h_kv = blocked_k.shape[2]
    q_ref = (q.float() * descale_q).to(init_dtype) if descale_q is not None else q
    cache = blocked_k.view(-1, h_kv, d)
    out = torch.empty((b, s_q, h_q, dv), dtype=torch.float32, device=q.device)
    lse = torch.empty((b, h_q, s_q), dtype=torch.float32, device=q.device)
    for i in range(b):
        begin = i * max_seqlen_pad
        end = begin + int(cache_seqlens[i].item())
        # Decode only the valid portion of this sequence. V is a prefix of K,
        # so both use the same dequantized and rounded storage.
        key = cache[begin:end]
        if descale_k is not None:
            key = (key.float() * descale_k).to(init_dtype)
        value = key[..., :dv]
        o_i, lse_i = scaled_dot_product_attention(
            q_ref[i].transpose(0, 1), key.transpose(0, 1), value.transpose(0, 1),
            h_q, h_kv, is_causal=causal)
        out[i] = o_i.transpose(0, 1)
        lse[i] = lse_i
    return out, lse


def cal_diff(x: torch.Tensor, y: torch.Tensor, name: str, use_fp8: bool=False) -> None:
    torch_dtype = x.dtype
    x, y = x.double(), y.double()
    RMSE = ((x - y) * (x - y)).mean().sqrt().item()
    cos_diff = 1 - 2 * (x * y).sum().item() / max((x * x + y * y).sum().item(), 1e-12)
    amax_diff = (x - y).abs().max().item()
    print(f"{name}: {cos_diff=}, {RMSE=}, {amax_diff=}")
    if use_fp8:
        assert cos_diff < 5e-3
    else:
        assert cos_diff < (1e-4 if torch_dtype == torch.bfloat16 else 1e-5)
    return {"cos_diff": cos_diff, "RMSE": RMSE, "amax_diff": amax_diff}

    


@torch.inference_mode()
def test_flash_mla(b, s_q, mean_sk, h_q, h_kv, d, dv, causal, varlen, is_prof=False,torch_dtype=torch.float16):
    print(
        f"{b=}, {s_q=}, {mean_sk=}, {h_q=}, {h_kv=}, {d=}, {dv=}, {causal=}, {varlen=}, {torch_dtype=}"
    )

    use_fp8 = torch_dtype == torch.float8_e4m3fn

    cache_seqlens = torch.full((b,), mean_sk, dtype=torch.int32)
    if varlen:
        for i in range(b):
            cache_seqlens[i] = max(random.normalvariate(mean_sk, mean_sk / 2), s_q)
    total_seqlens = cache_seqlens.sum().item()
    mean_seqlens = cache_seqlens.float().mean().int().item()
    max_seqlen = cache_seqlens.max().item()
    max_seqlen_pad = triton.cdiv(max_seqlen, 256) * 256
    print(f"{total_seqlens=}, {mean_seqlens=}, {max_seqlen=}, {max_seqlen_pad=}")

    q = torch.randn(b, s_q, h_q, d)
    # for i in range(576):
    #     q[:, :, :, i] = i
    # q[:, :, 1:, :] = 0
    # q = torch.ones(b, s_q, h_q, d)
    # print("q ", q[0, 0, 0:3, :10])
    block_size = 64
    block_table = torch.arange(
        b * max_seqlen_pad // block_size, dtype=torch.int32
    ).view(b, max_seqlen_pad // block_size)
    blocked_k = torch.randn(block_table.numel(), block_size, h_kv, d)
    # blocked_k[:, :, :, 32:] = 0.0
    # blocked_k[:, 32:, :, :] = 0
    # blocked_k[:, :, :, 4:] = 0
    # blocked_k[:, :32, :, :] = 0
    # blocked_k[:, 16:, :, :] = 0
    for i in range(b):
        blocked_k.view(b, max_seqlen_pad, h_kv, d)[i, cache_seqlens[i].item():] = (
            float("nan")
        )
    blocked_v = blocked_k[..., :dv]

    tile_scheduler_metadata, num_splits = get_mla_decoding_metadata_dense_fp8(
        cache_seqlens, s_q * h_q // h_kv, h_kv
    )

    init_dtype = q.dtype
    def prepare_fp8_input():
        q_fp8, blocked_k_fp8, blocked_v_fp8, descale_q, descale_k = None, None, None, None, None

        if use_fp8:
            nonlocal q, blocked_k, blocked_v
            fp8_dtype = torch.float8_e4m3fn
            descale_q = torch.ones((1), dtype=torch.float32)
            descale_k = torch.ones((1), dtype=torch.float32)

            q_fp8 = q.to(fp8_dtype)
            blocked_k_fp8 = blocked_k.to(fp8_dtype)
            blocked_v_fp8 = blocked_k_fp8[..., :dv]

        return q_fp8, blocked_k_fp8, blocked_v_fp8, descale_q, descale_k

    q_fp8, blocked_k_fp8, blocked_v_fp8, descale_q, descale_k = prepare_fp8_input()
    
    # print(blocked_v_fp8[0, 32:36, 0, :4])
    if use_fp8:
        q = q_fp8
        blocked_k = blocked_k_fp8
        blocked_v = blocked_v_fp8
    # print(" descale_q  ", descale_q.shape, descale_q.stride())
    # print(" blocked_k ", blocked_k.shape)
    def flash_mla():
        return flash_mla_with_kvcache_fp8(
            q,
            blocked_k,
            block_table,
            cache_seqlens,
            dv,
            tile_scheduler_metadata,
            num_splits,
            causal=causal,
            descale_q=descale_q,
            descale_k=descale_k,
        )

    out_flash, lse_flash = flash_mla()
    
    out_torch, lse_torch = reference_mla(
        q, blocked_k, cache_seqlens, max_seqlen_pad, dv, causal,
        init_dtype, descale_q, descale_k)
    # print(" ", out_flash.shape, lse_flash.shape, q.shape)
    # print("out max_diff ", (out_flash - out_torch).abs().max())
    # print("lse max_diff ", (lse_flash - lse_torch).abs().max())

    # print(" diff ", torch.nonzero((lse_flash - lse_torch).abs() > 0.1))
    # print(" diff ", torch.nonzero((out_flash - out_torch).abs() > 0.1))
    # print(" out_torch ", out_torch[0, 0, 0, 0:10])
    # print(" out_flash ", out_flash[0, 0, 0,  0:10])
    # print(" lse_flash ", lse_flash[0,  0:3, :1])
    # print(" lse_torch ", lse_torch[0,  0:3, :1])
    # print(" nan ", torch.nonzero(torch.isnan(out_flash)))
    cal_diff(out_flash, out_torch, "out", use_fp8)
    cal_diff(lse_flash, lse_torch, "lse")
    if is_prof: return

    csv_row = {
        "b": b, "s_q": s_q, "s_k": mean_sk, "h_q": h_q, "h_kv": h_kv, "d": d, "dv": dv,
        "causal": causal, "varlen": varlen, "time_ms": "", "tflops": "", "gbps": ""
    }
    t = triton.testing.do_bench(flash_mla)
    FLOPS = s_q * total_seqlens * h_q * (d + dv) * 2
    bytes = (total_seqlens * h_kv * d + b * s_q * h_q * d) * (torch.finfo(torch_dtype).bits // 8) + (b * s_q * h_q * dv) * (torch.finfo(init_dtype).bits // 8)
    tflops = FLOPS / 10 ** 9 / t
    gbps = bytes / 10 ** 6 / t
    print(f"{t:.3f} ms, {tflops:.0f} TFLOPS, {gbps:.0f} GB/s")
    csv_row.update({"time_ms": t, "tflops": tflops, "gbps": gbps})
    _append_csv(csv_row)

def get_gcn_arch_name() -> str:
    GPU_ARCH = torch.cuda.get_device_properties("cuda").gcnArchName
    return GPU_ARCH.split(':')[0]

def main(torch_dtype, is_prof=False):
    if get_gcn_arch_name() != "gfx938":
        print("[WARNING] The architecture is not supported.")
        exit(0) 
    device = torch.device("cuda:0")
    init_dtype = torch.bfloat16 if torch_dtype == torch.float8_e4m3fn else torch_dtype
    torch.set_default_dtype(init_dtype)
    torch.set_default_device(device)
    torch.cuda.set_device(device)
    torch.manual_seed(0)
    random.seed(0)
    '''
    h_kv = 1
    d, dv = 576, 512
    causal = True

    for b in [128]:
        for s in [4096, 8192]:
            for h_q in [16, 32, 64, 128]:  # TP = 8, 4, 2, 1
                for s_q in [1, 2]:  # MTP = 1, 2
                    for varlen in [False, True]:
                        test_flash_mla(b, s_q, s, h_q, h_kv, d, dv, causal, varlen)
    #                b, s_q,    s,   h_q, h_kv,   d,  dv, causal, varlen'''
    # test_flash_mla(  1,   1,  64,    16,    1, 576, 512,   True,  False, is_prof=is_prof)
    # test_flash_mla_fp8( 1,   1, 1000,     1,    1, 576, 512,   True,  False, is_prof=is_prof)
    # test_flash_mla_fp8( 1,   1, 4096,     8,    1, 576, 512,   True,  False, is_prof=is_prof)
    # test_flash_mla_fp8(32,   1, 4096,     16,    1, 576, 512,   False,  False, is_prof=is_prof)
    # '''
    h_kv = 1
    d, dv = 576, 512
    causal = True
    seen_configs = set()

    def run_once(b, s_q, s, h_q, h_kv, d, dv, causal, varlen, is_prof=False):
        config = (b, s_q, s, h_q, h_kv, d, dv, causal, varlen)
        if config in seen_configs:
            print(
                f"skip duplicate: {b=}, {s_q=}, s_k={s}, {h_q=}, {h_kv=}, "
                f"{d=}, {dv=}, {causal=}, {varlen=}"
            )
            return
        seen_configs.add(config)
        test_flash_mla(b, s_q, s, h_q, h_kv, d, dv, causal, varlen, is_prof, torch_dtype)
   

    # for b in [40, 80]:
    #     for s in [3500, 4000, 8192, 16384]:
    #         for h_q in [16]:
    #             for s_q in [1]:  # MTP = 1, 2
    #                 for varlen in [False]:
    #                     test_flash_mla(b, s_q, s, h_q, h_kv, d, dv, causal, varlen,False,torch_dtype)
    # 压测
    for b in [3, 6, 9, 12, 15, 18, 21, 24, 40, 41, 79, 80]:
        for s in [111, 112, 123, 1234, 432, 4325, 4000, 8192, 12345, 45321]:
            for h_q in [32, 16, 64, 128]:
                for s_q in [1, 2, 3]:  # MTP = 1, 2
                    for varlen in [False, True]:
                        run_once(b, s_q, s, h_q, h_kv, d, dv, causal, varlen, True)

    for b in [3, 6, 9, 12, 15, 18, 21, 24, 32, 64, 128, 256]:
        for s in [4000]:
            for h_q in [32, 16, 64, 128]:
                for s_q in [1]:  # MTP = 1, 2
                    for varlen in [False]:
                        run_once(b, s_q, s, h_q, h_kv, d, dv, causal, varlen)

    for b in [3, 6, 9, 12, 15, 18, 21, 24, 32, 64, 128, 256]:
        for s in [4000]:
            for h_q in [16]:
                for s_q in [1,2,3,4]:  # MTP = 1, 2
                    for varlen in [False]:
                        run_once(b, s_q, s, h_q, h_kv, d, dv, causal, varlen)



    # '''

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dtype",
        type=str,
        choices=["bf16", "fp16","e4m3"],
        default="bf16",
        help="Data type to use for testing (bf16/fp16/e4m3)",
    )
    parser.add_argument('--prof', default=False, action='store_true', help='prof or not')

    args = parser.parse_args()

    torch_dtype = torch.float8_e4m3fn
    if args.dtype == "fp16":
        torch_dtype = torch.float16
    elif args.dtype == "e4m3":
        torch_dtype = torch.float8_e4m3fn

    _reset_csv(f"{os.path.splitext(os.path.basename(__file__))[0]}_{dtype_to_name(torch_dtype)}.csv")
    main(torch_dtype, args.prof)
