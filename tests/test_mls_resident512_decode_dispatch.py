import os
import unittest

import torch

from flash_mla import flash_mla_sparse_fwd, flash_mla_with_kvcache, get_mla_metadata


class Resident512DecodeDispatchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not torch.cuda.is_available():
            raise unittest.SkipTest('Requires gfx938 with 64 or 72 CUs')
        props = torch.cuda.get_device_properties(0)
        if props.gcnArchName.split(':')[0] != 'gfx938' or props.multi_processor_count not in (64, 72):
            raise unittest.SkipTest('Requires gfx938 with 64 or 72 CUs')

    def setUp(self):
        keys = ['FLASH_MLA_DISABLE_DSA_MLS_PREFILL', 'FLASH_MLA_ENABLE_MLS_RESIDENT_PREFILL',
                'FLASH_MLA_FORCE_DSA_MLS_PREFILL', 'FLASH_MLA_BF16_DSA_FORCE_SPLITS']
        previous = {key: os.environ.pop(key) for key in keys if key in os.environ}

        def restore():
            for key in keys:
                os.environ.pop(key, None)
            os.environ.update(previous)

        self.addCleanup(restore)
        tf32 = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False
        self.addCleanup(setattr, torch.backends.cuda.matmul, 'allow_tf32', tf32)
        torch.manual_seed(20261112)

    def tearDown(self):
        torch.cuda.synchronize()

    def assert_reference(self, actual, lse, q, parts):
        values, masks = [], []
        for cache, index, length in parts:
            page = cache.shape[1]
            tokens = cache.shape[0] * page
            safe = index.long().clamp(0, tokens - 1)
            values.append(cache[safe // page, safe % page, 0].float())
            valid = (index >= 0) & (index < tokens)
            valid &= torch.arange(index.shape[-1], device='cuda')[None, None] < length[:, None, None]
            masks.append(valid)
        selected = torch.cat(values, dim=2)
        valid = torch.cat(masks, dim=2)
        scores = torch.einsum('bqhd,bqtd->bqht', q.float(), selected) * (512**-0.5)
        scores.masked_fill_(~valid[:, :, None], -torch.inf)
        expected_lse = scores.logsumexp(-1)
        weights = torch.exp(scores - expected_lse[..., None]).nan_to_num()
        expected = torch.einsum('bqht,bqtd->bqhd', weights, selected)
        threshold = torch.maximum(torch.full_like(expected, 8e-4),
                                  (3.01 / 128) * (expected.abs() + 1e-6))
        self.assertTrue(bool(((actual.float() - expected).abs() <= threshold).all()))
        a, b = actual.double(), expected.double()
        if b.square().sum() > 1e-12:
            distance = 1 - 2 * (a * b).sum() / (a.square().sum() + b.square().sum())
            self.assertLess(distance.item(), 7e-6)
        expected_lse.masked_fill_(torch.isneginf(expected_lse), torch.inf)
        torch.testing.assert_close(lse.transpose(1, 2), expected_lse,
                                   atol=1e-6, rtol=2.01/65536)

    @torch.inference_mode()
    def test_small_paged_main_and_extra(self):
        for batch, sq in [(1, 1), (1, 16), (1, 64), (4, 1)]:
            for extra_topk in [0, 512, 1024]:
                for padding in [0, 1]:
                    with self.subTest(batch=batch, sq=sq, extra_topk=extra_topk, padding=padding):
                        q = torch.randn((batch, sq, 64, 512), device='cuda', dtype=torch.bfloat16) / 10
                        page = 64 if padding == 0 else 63
                        kv = torch.randn((8, page + padding, 1, 512), device='cuda', dtype=q.dtype)[:, :page] / 10
                        # Preserve gaps between pages when testing paged address translation.
                        if padding:
                            storage = torch.empty((8, page + padding, 1, 512), device='cuda', dtype=q.dtype)
                            storage[:, :page].copy_(kv)
                            kv = storage[:, :page]
                        topk = 512 if extra_topk == 0 else 128
                        index = torch.randint(0, 8 * page, (batch, sq, topk), device='cuda', dtype=torch.int32)
                        index[..., ::17] = -1
                        length = torch.full((batch,), topk - 3, device='cuda', dtype=torch.int32)
                        parts = [(kv, index, length)]
                        kwargs = {}
                        if extra_topk:
                            extra_page = 256 if padding == 0 else 31
                            extra_storage = torch.randn((16, extra_page + padding, 1, 512), device='cuda', dtype=q.dtype) / 10
                            extra = extra_storage[:, :extra_page]
                            extra_index = torch.randint(0, 16 * extra_page, (batch, sq, extra_topk),
                                                        device='cuda', dtype=torch.int32)
                            extra_length = torch.full((batch,), extra_topk - 7, device='cuda', dtype=torch.int32)
                            parts.append((extra, extra_index, extra_length))
                            kwargs = dict(extra_k_cache=extra, extra_indices_in_kvcache=extra_index,
                                          extra_topk_length=extra_length)
                        metadata, _ = get_mla_metadata()
                        out, lse = flash_mla_with_kvcache(q, kv, None, None, 512, metadata,
                            softmax_scale=512**-0.5, indices=index, topk_length=length, **kwargs)
                        self.assert_reference(out, lse, q, parts)

    @torch.inference_mode()
    def test_all_query_sizes_use_resident_mls(self):
        kv = torch.randn((8, 64, 1, 512), device='cuda', dtype=torch.bfloat16) / 10
        for sq in [1, 16, 64, 96, 97, 127, 128, 129, 2048]:
            for interface, extra_topk in [('P', 0), ('D', 0), ('D', 512)]:
                with self.subTest(sq=sq, interface=interface, extra_topk=extra_topk):
                    q = torch.randn((1, sq, 64, 512), device='cuda', dtype=kv.dtype) / 10
                    index = torch.randint(0, 512, (1, sq, 512), device='cuda', dtype=torch.int32)
                    metadata, _ = get_mla_metadata()
                    if interface == 'P':
                        def call():
                            return flash_mla_sparse_fwd(q[0], kv.reshape(512, 1, 512),
                                                       index[0, :, None], 512**-0.5, 512)
                    else:
                        kwargs = dict(extra_k_cache=kv, extra_indices_in_kvcache=index) if extra_topk else {}

                        def call():
                            return flash_mla_with_kvcache(q, kv, None, None, 512, metadata,
                                softmax_scale=512**-0.5, indices=index, **kwargs)

                    call()
                    torch.cuda.synchronize()
                    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                            torch.profiler.ProfilerActivity.CUDA]) as profiler:
                        actual = call()
                        torch.cuda.synchronize()
                    names = [event.name for event in profiler.events()
                             if event.device_type == torch.autograd.DeviceType.CUDA]
                    expected = 'mls_resident512_split_kernel' if sq <= 16 else 'mls_resident512_kernel'
                    self.assertTrue(any(expected in name for name in names), names)
                    self.assertTrue(bool(torch.isfinite(actual[0]).all()))

    @torch.inference_mode()
    def test_graph_replays_changed_lengths(self):
        for interface, extra_topk in [('P', 0), ('D', 0), ('D', 512)]:
            with self.subTest(interface=interface, extra_topk=extra_topk):
                q = torch.randn((1, 4, 64, 512), device='cuda', dtype=torch.bfloat16) / 10
                kv = torch.randn((8, 64, 1, 512), device='cuda', dtype=q.dtype) / 10
                index = torch.randint(0, 512, (1, 4, 512), device='cuda', dtype=torch.int32)
                length = torch.full((4,) if interface == 'P' else (1,), 512,
                                    device='cuda', dtype=torch.int32)
                extra_length = torch.full((1,), extra_topk, device='cuda', dtype=torch.int32)
                metadata, _ = get_mla_metadata()
                if interface == 'P':
                    def call():
                        return flash_mla_sparse_fwd(q[0], kv.reshape(512, 1, 512),
                            index[0, :, None], 512**-0.5, 512, None, length)
                else:
                    kwargs = dict(extra_k_cache=kv, extra_indices_in_kvcache=index,
                                  extra_topk_length=extra_length) if extra_topk else {}

                    def call():
                        return flash_mla_with_kvcache(q, kv, None, None, 512, metadata,
                            softmax_scale=512**-0.5, indices=index, topk_length=length, **kwargs)

                expected = call()
                stream = torch.cuda.Stream()
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    for _ in range(3):
                        call()
                torch.cuda.current_stream().wait_stream(stream)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    captured = call()
                length.zero_()
                extra_length.zero_()
                graph.replay()
                torch.cuda.synchronize()
                self.assertEqual(int(torch.count_nonzero(captured[0])), 0)
                self.assertTrue(bool(torch.isposinf(captured[-1]).all()))
                length.fill_(512)
                extra_length.fill_(extra_topk)
                graph.replay()
                torch.cuda.synchronize()
                for actual, reference in zip(captured, expected):
                    torch.testing.assert_close(actual, reference, atol=0, rtol=0)


if __name__ == '__main__':
    unittest.main(verbosity=2)
