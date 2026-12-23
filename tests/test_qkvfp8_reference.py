"""CPU checks for the memory-bounded QKV-FP8 test reference."""
import ast
import math
from pathlib import Path
import unittest
from unittest.mock import patch

import torch


def load_reference():
    source = Path(__file__).with_name('test_flash_mla_qkvfp8.py')
    tree = ast.parse(source.read_text(encoding='utf-8'))
    names = {'scaled_dot_product_attention', 'reference_mla'}
    functions = [node for node in tree.body
                 if isinstance(node, ast.FunctionDef) and node.name in names]
    namespace = {'torch': torch, 'math': math}
    # Load only the reference, without importing Triton or a GPU extension.
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(source), 'exec'), namespace)
    return namespace['scaled_dot_product_attention'], namespace['reference_mla']


attention, reference_mla = load_reference()


def repeated_reference(q, k, v, h_q, h_kv, causal, scale=1.0):
    q = q.float()
    k = (k.float() * scale).repeat_interleave(h_q // h_kv, dim=0)
    v = (v.float() * scale).repeat_interleave(h_q // h_kv, dim=0)
    scores = (q @ k.transpose(-2, -1)) / math.sqrt(q.shape[-1])
    if causal:
        mask = torch.ones(q.shape[-2], k.shape[-2], dtype=torch.bool).tril(
            diagonal=k.shape[-2] - q.shape[-2])
        scores = scores.masked_fill(~mask, float('-inf'))
    return scores.softmax(dim=-1) @ v, scores.logsumexp(dim=-1)


class QkvFp8ReferenceTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)

    def test_grouped_attention_matches_repeated_reference(self):
        for dtype in (torch.float32, torch.float16, torch.bfloat16):
            for h_q, h_kv in ((16, 1), (32, 2), (64, 1), (128, 1), (40, 2)):
                for s_q in (1, 3, 4):
                    for causal in (False, True):
                        with self.subTest(dtype=dtype, h_q=h_q, h_kv=h_kv,
                                          s_q=s_q, causal=causal):
                            q = torch.randn(s_q, h_q, 24).to(dtype).transpose(0, 1)
                            k = torch.randn(37, h_kv, 24).to(dtype).transpose(0, 1)
                            v = torch.randn(37, h_kv, 16).to(dtype).transpose(0, 1)
                            expected = repeated_reference(q, k, v, h_q, h_kv, causal, 0.75)
                            actual = attention(q, k, v, h_q, h_kv, causal, 0.75)
                            for a, e in zip(actual, expected):
                                torch.testing.assert_close(a, e, rtol=2e-5, atol=2e-6)

    def test_fp8_dequantization_rounding_and_nan_padding(self):
        b, s_q, h_q, h_kv, d, dv, padded = 2, 3, 32, 2, 24, 16, 16
        lengths = torch.tensor([11, 7], dtype=torch.int32)
        q = torch.randn(b, s_q, h_q, d).to(torch.float8_e4m3fn)
        cache = torch.randn(b, padded, h_kv, d)
        for i, length in enumerate(lengths):
            cache[i, int(length):] = float('nan')
        cache = cache.to(torch.float8_e4m3fn).view(-1, 4, h_kv, d)
        q_scale, k_scale = torch.tensor([0.625]), torch.tensor([1.25])
        for dtype in (torch.float16, torch.bfloat16):
            for causal in (False, True):
                with self.subTest(dtype=dtype, causal=causal):
                    q_ref = (q.float() * q_scale).to(dtype)
                    k_ref = (cache.float() * k_scale).to(dtype).view(b, padded, h_kv, d)
                    v_ref = (cache[..., :dv].float() * k_scale).to(dtype).view(b, padded, h_kv, dv)
                    outputs, lses = [], []
                    for i, length in enumerate(lengths):
                        o, lse = repeated_reference(
                            q_ref[i].transpose(0, 1),
                            k_ref[i, :int(length)].transpose(0, 1),
                            v_ref[i, :int(length)].transpose(0, 1), h_q, h_kv, causal)
                        outputs.append(o.transpose(0, 1))
                        lses.append(lse)
                    actual = reference_mla(q, cache, lengths, padded, dv, causal,
                                           dtype, q_scale, k_scale)
                    for a, e in zip(actual, (torch.stack(outputs), torch.stack(lses))):
                        torch.testing.assert_close(a, e, rtol=2e-5, atol=2e-6)

    def test_bf16_reference_without_scales(self):
        q = torch.randn(1, 2, 16, 24).to(torch.bfloat16)
        cache = torch.randn(2, 4, 1, 24).to(torch.bfloat16)
        lengths = torch.tensor([7], dtype=torch.int32)
        actual = reference_mla(q, cache, lengths, 8, 16, True, q.dtype)
        expected = repeated_reference(q[0].transpose(0, 1),
                                      cache.view(8, 1, 24)[:7].transpose(0, 1),
                                      cache[..., :16].view(8, 1, 16)[:7].transpose(0, 1),
                                      16, 1, True)
        torch.testing.assert_close(actual[0][0], expected[0].transpose(0, 1))
        torch.testing.assert_close(actual[1][0], expected[1])

    def test_reference_does_not_repeat_kv_heads(self):
        q = torch.randn(128, 1, 24)
        k = torch.randn(1, 127, 24)
        with patch.object(torch.Tensor, 'repeat_interleave',
                          side_effect=AssertionError('KV head replication')):
            out, lse = attention(q, k, k[..., :16], 128, 1, True)
        self.assertEqual(out.shape, (128, 1, 16))
        self.assertTrue(torch.isfinite(lse).all())

    def test_dequantization_is_bounded_to_one_sequence(self):
        q = torch.randn(2, 2, 16, 24).to(torch.float8_e4m3fn)
        cache = torch.randn(64, 4, 1, 24).to(torch.float8_e4m3fn)
        lengths = torch.tensor([7, 11], dtype=torch.int32)
        original_float = torch.Tensor.float
        converted_sizes = []

        def bounded_float(tensor, *args, **kwargs):
            if tensor.dtype == torch.float8_e4m3fn:
                converted_sizes.append(tensor.numel())
                self.assertLessEqual(tensor.numel(), max(q.numel(), 11 * 24))
            return original_float(tensor, *args, **kwargs)

        with patch.object(torch.Tensor, 'float', new=bounded_float):
            out, lse = reference_mla(q, cache, lengths, 128, 16, True,
                                     torch.bfloat16, torch.ones(1), torch.ones(1))
        self.assertTrue(converted_sizes)
        self.assertTrue(torch.isfinite(out).all())
        self.assertTrue(torch.isfinite(lse).all())


if __name__ == '__main__':
    torch.set_num_threads(2)
    unittest.main()
