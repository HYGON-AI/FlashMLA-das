import os
import unittest
from unittest import mock

import torch

from flash_mla import flash_mla_sparse_fwd


def padded(tensor):
    shape = tuple(size + (128 if i == 2 else 1) for i, size in enumerate(tensor.shape))
    base = torch.empty(shape, dtype=tensor.dtype, device=tensor.device)
    view = base[tuple(slice(size) for size in tensor.shape)]
    view.copy_(tensor)
    return view


class ResidentPrefillTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not torch.cuda.is_available():
            raise unittest.SkipTest('Requires gfx938')
        arch = torch.cuda.get_device_properties(0).gcnArchName.split(':')[0]
        if arch != 'gfx938':
            raise unittest.SkipTest('Requires gfx938')

    def setUp(self):
        previous = {key: value for key, value in os.environ.items() if key in [
            'FLASH_MLA_ENABLE_MLS_RESIDENT_PREFILL', 'FLASH_MLA_DISABLE_DSA_MLS_PREFILL',
            'FLASH_MLA_FORCE_DSA_MLS_PREFILL']}
        for key in previous:
            os.environ.pop(key)

        def restore():
            for key in ['FLASH_MLA_ENABLE_MLS_RESIDENT_PREFILL', 'FLASH_MLA_DISABLE_DSA_MLS_PREFILL',
                        'FLASH_MLA_FORCE_DSA_MLS_PREFILL']:
                os.environ.pop(key, None)
            os.environ.update(previous)

        self.addCleanup(restore)
        tf32 = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False
        self.addCleanup(setattr, torch.backends.cuda.matmul, 'allow_tf32', tf32)
        torch.manual_seed(20261130)

    def tearDown(self):
        torch.cuda.synchronize()
        torch.cuda.empty_cache()

    @torch.inference_mode()
    def check_reference(self, q, kv, indices, attn_sink=None):
        scale = 0.5
        actual = flash_mla_sparse_fwd(q, kv, indices, scale, 512, attn_sink=attn_sink)
        index = indices[:, 0].long()
        selected = kv[index.clamp(0, kv.shape[0]-1), 0].float()
        scores = torch.einsum('qhd,qtd->qht', q.float(), selected) * scale
        scores.masked_fill_(~((index >= 0) & (index < kv.shape[0]))[:, None], -torch.inf)
        output = torch.einsum('qht,qtv->qhv', scores.softmax(-1).nan_to_num(), selected[..., :512])
        maximum = scores.max(-1).values
        lse = scores.logsumexp(-1)
        if attn_sink is not None:
            empty = ~((index >= 0) & (index < kv.shape[0])).any(-1)
            weight = torch.sigmoid(lse - attn_sink).masked_fill(empty[:, None], 0)
            output *= weight[..., None]
        lse.masked_fill_(torch.isneginf(lse), torch.inf)
        torch.testing.assert_close(actual[0].float(), output, atol=8e-4, rtol=3.01/128)
        torch.testing.assert_close(actual[1], maximum, atol=1e-6, rtol=2.01/65536)
        torch.testing.assert_close(actual[2], lse, atol=1e-6, rtol=2.01/65536)
        return actual

    def test_empty_rows_and_last_valid_key(self):
        for skv in [17, 8192]:
            for strided in [False, True]:
                with self.subTest(skv=skv, strided=strided):
                    q = torch.randn((17, 64, 576), device='cuda', dtype=torch.bfloat16) / 10
                    kv = torch.randn((skv, 1, 576), device='cuda', dtype=q.dtype) / 10
                    indices = torch.full((17, 1, 2048), -1, device='cuda', dtype=torch.int32)
                    count = min(skv, 2048)
                    indices[:, :, :count] = torch.randperm(skv, device='cuda', dtype=torch.int32)[:count]
                    for row, invalid in enumerate([-1, skv, -(2**31), 2**31-1]):
                        indices[row] = invalid
                    indices[4] = -1
                    indices[4, 0, 0] = skv-1
                    if strided:
                        q, kv, indices = (padded(t) for t in [q, kv, indices])
                    out, maximum, lse = self.check_reference(q, kv, indices)
                    self.assertEqual(int(torch.count_nonzero(out[:4])), 0)
                    self.assertTrue(bool(torch.isneginf(maximum[:4]).all()))
                    self.assertTrue(bool(torch.isposinf(lse[:4]).all()))

    def test_noncontiguous_inputs_are_not_rewritten(self):
        q = padded(torch.randn((17, 64, 576), device='cuda', dtype=torch.bfloat16) / 10)
        kv = padded(torch.randn((8192, 1, 576), device='cuda', dtype=q.dtype) / 10)
        indices = padded(torch.randperm(8192, device='cuda', dtype=torch.int32)[:2048].repeat(17, 1, 1))
        before = indices.clone()
        self.check_reference(q, kv, indices)
        self.assertTrue(torch.equal(before, indices))

    def test_sink_with_empty_rows_and_strided_inputs(self):
        for skv in [17, 8192]:
            for strided in [False, True]:
                with self.subTest(skv=skv, strided=strided):
                    q = torch.randn((17, 64, 576), device='cuda', dtype=torch.bfloat16) / 10
                    kv = torch.randn((skv, 1, 576), device='cuda', dtype=q.dtype) / 10
                    indices = torch.randint(skv, (17, 1, 2048), device='cuda', dtype=torch.int32)
                    for row, invalid in enumerate([-1, skv, -(2**31), 2**31-1]):
                        indices[row] = invalid
                    indices[4] = -1
                    indices[4, 0, 0] = skv - 1
                    if strided:
                        q, kv, indices = (padded(t) for t in [q, kv, indices])
                    sink = torch.linspace(-2, 12, 64, device='cuda', dtype=torch.float32)
                    sink[:4] = torch.tensor([-torch.inf, torch.inf, -1e30, 1e30], device='cuda')
                    before = indices.clone()
                    plain = self.check_reference(q, kv, indices)
                    out, maximum, lse = self.check_reference(q, kv, indices, sink)
                    torch.testing.assert_close(maximum, plain[1], atol=1e-6, rtol=2.01/65536)
                    torch.testing.assert_close(lse, plain[2], atol=1e-6, rtol=2.01/65536)
                    self.assertTrue(torch.equal(before, indices))
                    self.assertEqual(int(torch.count_nonzero(out[:4])), 0)
                    self.assertTrue(bool(torch.isneginf(maximum[:4]).all()))
                    self.assertTrue(bool(torch.isposinf(lse[:4]).all()))
                    self.assertEqual(int(torch.count_nonzero(out[:, [1, 3]])), 0)
                    torch.testing.assert_close(out[:, [0, 2]], plain[0][:, [0, 2]], atol=0, rtol=0)

    def test_sink_uses_resident_kernel_and_respects_disable(self):
        if not torch.profiler.kineto_available():
            self.skipTest('Requires GPU profiler for dispatch verification')
        q = torch.randn((1, 64, 576), device='cuda', dtype=torch.bfloat16) / 10
        kv = torch.randn((8192, 1, 576), device='cuda', dtype=q.dtype) / 10
        indices = torch.randint(8192, (1, 1, 2048), device='cuda', dtype=torch.int32)
        sink = torch.full((64,), 8.0, device='cuda', dtype=torch.float32)
        modes = [
            ({}, True),
            ({'FLASH_MLA_ENABLE_MLS_RESIDENT_PREFILL': '1'}, True),
            ({'FLASH_MLA_ENABLE_MLS_RESIDENT_PREFILL': '0'}, False),
            ({'FLASH_MLA_DISABLE_DSA_MLS_PREFILL': '1'}, False),
        ]
        for settings, resident_expected in modes:
            with self.subTest(settings=settings), mock.patch.dict(os.environ, settings):
                self.check_reference(q, kv, indices, sink)
                with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                       torch.profiler.ProfilerActivity.CUDA]) as prof:
                    flash_mla_sparse_fwd(q, kv, indices, 0.5, 512, attn_sink=sink)
                    torch.cuda.synchronize()
                names = [event.name for event in prof.events()
                         if event.device_type == torch.autograd.DeviceType.CUDA]
                self.assertEqual(any('mls_resident16_kernel' in name for name in names), resident_expected, names)


@unittest.skipUnless(os.environ.get('FLASH_MLA_TEST_LARGE_OFFSETS') == '1',
                     'Set FLASH_MLA_TEST_LARGE_OFFSETS=1 on an idle GPU; requires about 12 GiB free')
class ResidentLargeOffsetTests(ResidentPrefillTests):
    def test_strided_query_rows_over_int32(self):
        q = torch.empty_strided((3, 64, 576), (1 << 30, 576, 1), device='cuda', dtype=torch.bfloat16)
        q.copy_(torch.randn(q.shape, device='cuda', dtype=q.dtype) / 10)
        kv = torch.randn((8192, 1, 576), device='cuda', dtype=q.dtype) / 10
        indices = torch.randperm(8192, device='cuda', dtype=torch.int32)[:2048].repeat(3, 1, 1)
        self.check_reference(q, kv, indices)

    def test_strided_query_heads_over_int32(self):
        q = torch.empty_strided((3, 64, 576), (576, 1 << 26, 1), device='cuda', dtype=torch.bfloat16)
        q.copy_(torch.randn(q.shape, device='cuda', dtype=q.dtype) / 10)
        kv = torch.randn((8192, 1, 576), device='cuda', dtype=q.dtype) / 10
        indices = torch.randperm(8192, device='cuda', dtype=torch.int32)[:2048].repeat(3, 1, 1)
        self.check_reference(q, kv, indices)

    def test_strided_indices_over_int32(self):
        q = torch.randn((3, 64, 576), device='cuda', dtype=torch.bfloat16) / 10
        kv = torch.randn((8192, 1, 576), device='cuda', dtype=q.dtype) / 10
        indices = torch.empty_strided((3, 1, 2048), (1 << 30, 2048, 1), device='cuda', dtype=torch.int32)
        indices.copy_(torch.randperm(8192, device='cuda', dtype=torch.int32)[:2048].repeat(3, 1, 1))
        self.check_reference(q, kv, indices)

    @torch.inference_mode()
    def test_dense_query_and_output_over_int32(self):
        sq = 65537
        q = torch.empty((sq, 64, 576), device='cuda', dtype=torch.bfloat16).uniform_(-0.1, 0.1)
        kv = torch.randn((17, 1, 576), device='cuda', dtype=q.dtype) / 10
        key = torch.arange(sq, device='cuda', dtype=torch.int32) % 17
        indices = torch.empty((sq, 1, 2048), device='cuda', dtype=torch.int32)
        indices.copy_(key[:, None, None])
        out, maximum, lse = flash_mla_sparse_fwd(q, kv, indices, 0.5, 512)
        for start in range(0, sq, 4096):
            expected = kv[key[start:start+4096].long(), :, :512].expand(-1, 64, -1)
            self.assertTrue(torch.equal(out[start:start+4096], expected))
        rows = [0, 46930, 58254, 58255, 65535, 65536]
        expected_max = torch.einsum('qhd,qd->qh', q[rows].float(), kv[key[rows].long(), 0].float()) * 0.5
        torch.testing.assert_close(maximum[rows], expected_max, atol=1e-6, rtol=2.01/65536)
        torch.testing.assert_close(lse[rows], expected_max + torch.log(torch.tensor(2048.0, device='cuda', dtype=torch.float32)),
                                   atol=1e-6, rtol=2.01/65536)


if __name__ == '__main__':
    unittest.main(verbosity=2)
