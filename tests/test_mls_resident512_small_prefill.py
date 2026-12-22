import os
import unittest

import torch

from flash_mla import flash_mla_sparse_fwd


class Resident512SmallPrefillTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not torch.cuda.is_available():
            raise unittest.SkipTest('Requires gfx938')
        if torch.cuda.get_device_properties(0).gcnArchName.split(':')[0] != 'gfx938':
            raise unittest.SkipTest('Requires gfx938')

    def setUp(self):
        keys = ['FLASH_MLA_DISABLE_DSA_MLS_PREFILL', 'FLASH_MLA_ENABLE_MLS_RESIDENT_PREFILL',
                'FLASH_MLA_FORCE_DSA_MLS_PREFILL']
        previous = {key: os.environ.pop(key) for key in keys if key in os.environ}

        def restore():
            for key in keys:
                os.environ.pop(key, None)
            os.environ.update(previous)

        self.addCleanup(restore)
        tf32 = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False
        self.addCleanup(setattr, torch.backends.cuda.matmul, 'allow_tf32', tf32)

    def tearDown(self):
        torch.cuda.synchronize()

    def make_inputs(self, sq, topk, scale=0.1, seed=20261112):
        torch.manual_seed(seed)
        q = torch.randn((sq, 64, 512), device='cuda', dtype=torch.bfloat16) * scale
        kv = torch.randn((4096, 1, 512), device='cuda', dtype=q.dtype) * scale
        indices = torch.randint(0, 4096, (sq, 1, topk), device='cuda', dtype=torch.int32)
        if sq > 1:
            indices[0] = -1
            indices[1, :, ::3] = 2**31 - 1
        else:
            indices[:, :, ::7] = -1
        sink = torch.randn(64, device='cuda')
        sink[0], sink[1] = torch.inf, -torch.inf
        return q, kv, indices, sink

    def call(self, data):
        q, kv, indices, sink = data
        return flash_mla_sparse_fwd(q, kv, indices, 512**-0.5, 512, sink)

    def assert_reference(self, outputs, data):
        q, kv, indices, sink = data
        index = indices[:, 0].long()
        valid = (index >= 0) & (index < kv.shape[0])
        selected = kv[index.clamp(0, kv.shape[0] - 1), 0].float()
        scores = torch.einsum('qhd,qtd->qht', q.float(), selected) * (512**-0.5)
        scores.masked_fill_(~valid[:, None], -torch.inf)
        expected_lse = scores.logsumexp(-1)
        denominator = torch.logaddexp(expected_lse, sink[None])
        weights = torch.exp(scores - denominator[..., None]).nan_to_num()
        expected = torch.einsum('qht,qtd->qhd', weights, selected)
        actual, maximum, lse = outputs
        a, b = actual.double(), expected.double()
        threshold = torch.maximum(torch.full_like(expected, 8e-4),
                                  (3.01 / 128) * (expected.abs() + 1e-6))
        self.assertTrue(bool(torch.isfinite(actual).all()))
        self.assertTrue(bool(((actual.float() - expected).abs() <= threshold).all()))
        if b.square().sum() > 1e-12:
            distance = 1 - 2 * (a * b).sum() / (a.square().sum() + b.square().sum())
            self.assertLess(distance.item(), 7e-6)
        expected_lse.masked_fill_(torch.isneginf(expected_lse), torch.inf)
        torch.testing.assert_close(lse, expected_lse, atol=1e-6, rtol=2.01/65536)
        torch.testing.assert_close(maximum, scores.max(-1).values,
                                   atol=1e-6, rtol=2.01/65536)

    @torch.inference_mode()
    def test_split_partitions_and_numerical_range(self):
        shapes = [(1, 16448), (2, 4160), (3, 2112), (8, 4160),
                  (16, 2112), (32, 1088), (48, 2112), (64, 2112)]
        if torch.cuda.get_device_properties(0).multi_processor_count == 72:
            shapes += [(65, 2112), (73, 4160), (96, 4160), (1, 65600)]
        for seed in [1234, 9991, 20261112]:
            for scale in [0.1, 1.0, 4.0]:
                for sq, topk in shapes:
                    with self.subTest(seed=seed, scale=scale, sq=sq, topk=topk):
                        data = self.make_inputs(sq, topk, scale, seed)
                        before = data[2].clone()
                        self.assert_reference(self.call(data), data)
                        self.assertTrue(torch.equal(before, data[2]))

    @torch.inference_mode()
    def test_partial_cancellation_and_range(self):
        shapes = [(1, 16384, 64), (1, 4096, 32), (4, 2048, 16),
                  (16, 2048, 8), (32, 2048, 4), (64, 2048, 2)]
        if torch.cuda.get_device_properties(0).multi_processor_count == 72:
            shapes += [(72, 2048, 2), (96, 4096, 2), (1, 65536, 128)]
        for sq, topk, splits in shapes:
            for pattern in ['cancellation', 'range']:
                with self.subTest(sq=sq, topk=topk, pattern=pattern):
                    q = torch.zeros((sq, 64, 512), device='cuda', dtype=torch.bfloat16)
                    kv = torch.empty((topk, 1, 512), device='cuda', dtype=q.dtype)
                    indices = torch.arange(topk, device='cuda', dtype=torch.int32)
                    indices = indices[None, None].expand(sq, 1, -1).clone()
                    sink = torch.zeros(64, device='cuda')
                    sink[0], sink[1] = torch.inf, -torch.inf
                    if pattern == 'cancellation':
                        width = topk // splits
                        for part in range(splits):
                            first = part * width
                            kv[first:first+width//2].fill_(16. if part % 2 == 0 else -16.)
                            kv[first+width//2:first+width].fill_(
                                16./256 if part % 2 == 0 else -16./512)
                    else:
                        kv.fill_(8192.)
                    data = (q, kv, indices, sink)
                    self.assert_reference(self.call(data), data)

    @torch.inference_mode()
    def test_streams_and_graph_input_mutations(self):
        shapes = [(1, 16448), (4, 2048), (32, 2048), (64, 2048)]
        if torch.cuda.get_device_properties(0).multi_processor_count == 72:
            shapes += [(96, 4096), (1, 65600)]
        datasets = [self.make_inputs(sq, topk, seed=9991+i)
                    for i, (sq, topk) in enumerate(shapes)]
        streams = [torch.cuda.Stream() for _ in datasets]
        torch.cuda.synchronize()
        outputs = [[] for _ in datasets]
        for i, (data, stream) in enumerate(zip(datasets, streams)):
            with torch.cuda.stream(stream):
                for _ in range(8):
                    outputs[i].append(self.call(data))
        torch.cuda.synchronize()
        for data, results in zip(datasets, outputs):
            for result in results:
                self.assert_reference(result, data)
        graphs, captured = [], []
        for data, stream in zip(datasets, streams):
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                result = self.call(data)
            graphs.append(graph)
            captured.append(result)
        for _ in range(3):
            for q, kv, indices, sink in datasets:
                q.mul_(-1.25)
                kv.mul_(0.875)
                indices.copy_(indices.roll(1, dims=-1))
                sink[2:].add_(0.25)
            torch.cuda.synchronize()
            for graph, result, stream in zip(graphs, captured, streams):
                with torch.cuda.stream(stream):
                    for tensor in result:
                        tensor.fill_(float('nan'))
                    graph.replay()
            torch.cuda.synchronize()
            for data, result in zip(datasets, captured):
                eager = self.call(data)
                torch.cuda.synchronize()
                for first, second in zip(result, eager):
                    self.assertTrue(torch.equal(first.contiguous().view(torch.uint8),
                                                second.contiguous().view(torch.uint8)))
                self.assert_reference(result, data)

    @unittest.skipUnless(os.environ.get('FLASH_MLA_TEST_LARGE_OFFSETS') == '1',
                         'Set FLASH_MLA_TEST_LARGE_OFFSETS=1 on an idle GPU; requires about 12 GiB free')
    @torch.inference_mode()
    def test_split_large_offsets(self):
        for kind in ['query_rows', 'query_heads', 'indices_rows', 'long_query_heads', 'split64_query_heads']:
            with self.subTest(kind=kind):
                if kind == 'long_query_heads':
                    q, kv, indices, sink = self.make_inputs(1, 65536)
                elif kind == 'split64_query_heads':
                    q, kv, indices, sink = self.make_inputs(1, 16448)
                else:
                    q, kv, indices, sink = self.make_inputs(3, 2048)
                if kind == 'indices_rows':
                    view = torch.empty_strided(indices.shape, (1 << 30, 2048, 1),
                                               device='cuda', dtype=indices.dtype)
                    view.copy_(indices)
                    indices = view
                else:
                    strides = (1 << 30, 512, 1) if kind == 'query_rows' else (512, 1 << 26, 1)
                    view = torch.empty_strided(q.shape, strides, device='cuda', dtype=q.dtype)
                    view.copy_(q)
                    q = view
                data = (q, kv, indices, sink)
                self.assert_reference(self.call(data), data)
                del data, q, indices, view
                torch.cuda.empty_cache()


if __name__ == '__main__':
    unittest.main(verbosity=2)
