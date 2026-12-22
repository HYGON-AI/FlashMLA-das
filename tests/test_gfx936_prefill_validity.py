import unittest

import torch

from flash_mla import flash_mla_sparse_fwd


class Gfx936PrefillValidityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not torch.cuda.is_available():
            raise unittest.SkipTest('Requires gfx936')
        if torch.cuda.get_device_properties(0).gcnArchName.split(':')[0] != 'gfx936':
            raise unittest.SkipTest('Requires gfx936')

    def setUp(self):
        tf32 = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False
        self.addCleanup(setattr, torch.backends.cuda.matmul, 'allow_tf32', tf32)
        torch.manual_seed(9361116)

    @torch.inference_mode()
    def test_full_valid_tiles(self):
        for heads in [64, 128]:
            for topk in [64, 128, 192, 256, 640, 1024]:
                for padded in [False, True]:
                    with self.subTest(heads=heads, topk=topk, padded=padded):
                        self.check_case(heads, topk, padded, full=True)

    @torch.inference_mode()
    def test_partial_tiles_strides_and_sink(self):
        for heads in [64, 128]:
            for topk in [64, 128, 192, 256, 640, 1024]:
                for padded in [False, True]:
                    with self.subTest(heads=heads, topk=topk, padded=padded):
                        self.check_case(heads, topk, padded, full=False)

    @torch.inference_mode()
    def test_small_split_query_boundaries(self):
        for sq in [1, 4, 5, 8, 16, 17, 32, 33]:
            for full in [False, True]:
                with self.subTest(sq=sq, full=full):
                    self.check_case(64, 640, False, full, sq)

    @torch.inference_mode()
    def test_small_split_large_scale_normalization(self):
        for sq in [1, 8]:
            q = torch.zeros(sq, 64, 512, device='cuda', dtype=torch.bfloat16)
            q[..., 0] = 1
            kv = torch.zeros(640, 1, 512, device='cuda', dtype=q.dtype)
            kv[:, 0, 0] = 1
            kv[:, 0, 1:] = ((torch.arange(640, device='cuda') % 11).float() / 8)[:, None]
            indices = torch.arange(640, device='cuda', dtype=torch.int32)[None, None].expand(sq, 1, -1).contiguous()
            values = [65] if sq == 1 else [0, 1, 63, 64, 65, 127, 129, 640]
            lengths = torch.tensor(values, device='cuda', dtype=torch.int32)
            for scale in [1.0, 1048576.0, 134217728.0]:
                for matching_sink in [False, True]:
                    with self.subTest(sq=sq, scale=scale, matching_sink=matching_sink):
                        sink = torch.full((64,), scale if matching_sink else 0.0, device='cuda')
                        out, maximum, lse = flash_mla_sparse_fwd(
                            q, kv, indices, scale, attn_sink=sink, topk_length=lengths)
                        # All valid logits equal scale. Avoid an LSE subtraction
                        # in the reference, which would repeat the rounding bug.
                        expected = torch.zeros(sq, 64, 512, device='cuda')
                        expected_max = torch.full((sq, 64), -torch.inf, device='cuda')
                        expected_lse = torch.full((sq, 64), torch.inf, device='cuda')
                        for row, count in enumerate(values):
                            if count:
                                sink_mass = 1.0 if matching_sink else float(torch.exp(torch.tensor(-scale)))
                                expected[row] = kv[:count, 0].float().sum(0) / (count + sink_mass)
                                expected_max[row] = scale
                                expected_lse[row] = torch.tensor(scale) + torch.tensor(float(count)).log()
                        torch.testing.assert_close(out.float(), expected, rtol=0.03, atol=0.004)
                        torch.testing.assert_close(maximum, expected_max, rtol=0, atol=0)
                        torch.testing.assert_close(lse, expected_lse, rtol=1e-6, atol=1e-5)

    def check_case(self, heads, topk, padded, full, sq=13):
        skv = 1931
        q = torch.randn(sq, heads, 544 if padded else 512, device='cuda', dtype=torch.bfloat16)[..., :512]
        kv = torch.randn(skv, 1, 1024 if padded else 512, device='cuda', dtype=q.dtype)[..., :512]
        indices = torch.randint(0, skv, (sq, 1, topk + (64 if padded else 0)),
                                device='cuda', dtype=torch.int32)[..., :topk]
        if full:
            lengths = torch.full((sq,), topk, device='cuda', dtype=torch.int32)
        else:
            lengths = torch.tensor([0, 1, 2, 31, 63, 64, min(65, topk), min(96, topk),
                                    min(127, topk), min(129, topk), topk - 1, topk, topk], device='cuda', dtype=torch.int32)
            lengths = lengths.repeat((sq + 12) // 13)[:sq].contiguous()
            indices[:, :, 10:14] = -1
            indices[:, :, 23] = skv
            indices[:, :, 27] = -7
            indices[:, :, 30:34] = 19
            if sq > 10:
                indices[10] = -1
        original = indices.clone()
        sink = torch.randn(heads, device='cuda', dtype=torch.float32)
        sink[0], sink[1] = -torch.inf, torch.inf
        out, maximum, lse = flash_mla_sparse_fwd(
            q, kv, indices, 512 ** -0.5, attn_sink=sink, topk_length=lengths)
        ix = indices[:, 0].long()
        valid = (ix >= 0) & (ix < skv) & (torch.arange(topk, device='cuda')[None] < lengths[:, None])
        selected = kv[ix.clamp(0, skv - 1), 0].float()
        scores = q.float() @ selected.transpose(-1, -2) * (512 ** -0.5)
        scores.masked_fill_(~valid[:, None], -torch.inf)
        ref_lse = scores.logsumexp(-1)
        weights = torch.exp(scores - torch.logaddexp(ref_lse, sink[None])[..., None]).nan_to_num()
        expected = weights @ selected
        ref_max = scores.amax(-1)
        ref_lse.masked_fill_(torch.isneginf(ref_lse), torch.inf)
        torch.testing.assert_close(out.float(), expected, atol=0.004, rtol=0.03)
        torch.testing.assert_close(maximum, ref_max, atol=1e-5, rtol=3e-5)
        torch.testing.assert_close(lse, ref_lse, atol=1e-5, rtol=3e-5)
        error = ((out.float() - expected).square().mean() / expected.square().mean().clamp_min(1e-20)).sqrt()
        self.assertLess(error.item(), 0.012)
        if not full:
            self.assertEqual(int(torch.count_nonzero(out[[0, 10] if sq > 10 else [0]])), 0)
        self.assertTrue(torch.equal(indices, original))


if __name__ == '__main__':
    unittest.main()
