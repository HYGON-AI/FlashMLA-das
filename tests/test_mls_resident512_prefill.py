import os
import unittest

import torch

from flash_mla import flash_mla_sparse_fwd, flash_mla_with_kvcache, get_mla_metadata


def padded_last_dim(tensor, padding=16):
    storage = torch.empty((*tensor.shape[:-1], tensor.shape[-1] + padding),
                          device=tensor.device, dtype=tensor.dtype)
    view = storage[..., :tensor.shape[-1]]
    view.copy_(tensor)
    return view


class Resident512PrefillTests(unittest.TestCase):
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
        torch.manual_seed(20261110)

    def tearDown(self):
        torch.cuda.synchronize()

    def assert_output(self, actual, reference):
        actual = actual.float()
        threshold = torch.maximum(torch.full_like(reference, 8e-4),
                                  (3.01 / 128) * (reference.abs() + 1e-6))
        self.assertTrue(bool(torch.isfinite(actual).all()))
        self.assertTrue(bool(((actual - reference).abs() <= threshold).all()))
        a, b = actual.double(), reference.double()
        if b.square().sum() > 1e-12:
            difference = 1 - 2 * (a * b).sum() / (a.square().sum() + b.square().sum())
            self.assertLess(difference.item(), 7e-6)

    @torch.inference_mode()
    def test_flat_runtime_topk_and_lengths(self):
        for topk in [64, 128, 512, 1024, 2048, 4096, 8192]:
            for strided in [False, True]:
                with self.subTest(topk=topk, strided=strided):
                    q = torch.randn((5, 64, 512), device='cuda', dtype=torch.bfloat16) / 10
                    kv = torch.randn((257, 1, 512), device='cuda', dtype=q.dtype) / 10
                    indices = torch.randint(0, 257, (5, 1, topk), device='cuda', dtype=torch.int32)
                    indices[0] = -1
                    indices[1, :, ::3] = 2**31 - 1
                    lengths = torch.tensor([topk, 17, 0, 1, topk - 1], device='cuda', dtype=torch.int32)
                    sink = torch.randn(64, device='cuda')
                    sink[0], sink[1] = torch.inf, -torch.inf
                    if strided:
                        q, kv = padded_last_dim(q), padded_last_dim(kv)
                    before = indices.clone()
                    out, maximum, lse = flash_mla_sparse_fwd(
                        q, kv, indices, 512**-0.5, 512, sink, lengths)
                    index = indices[:, 0].long()
                    valid = (index >= 0) & (index < kv.shape[0])
                    valid &= torch.arange(topk, device='cuda')[None] < lengths[:, None]
                    selected = kv[index.clamp(0, kv.shape[0] - 1), 0].float()
                    scores = torch.einsum('qhd,qtd->qht', q.float(), selected) * (512**-0.5)
                    scores.masked_fill_(~valid[:, None], -torch.inf)
                    expected_lse = scores.logsumexp(-1)
                    normalizer = torch.logaddexp(expected_lse, sink[None])
                    weights = torch.exp(scores - normalizer[..., None]).nan_to_num()
                    expected = torch.einsum('qht,qtd->qhd', weights, selected)
                    self.assert_output(out, expected)
                    expected_lse.masked_fill_(torch.isneginf(expected_lse), torch.inf)
                    torch.testing.assert_close(lse, expected_lse, atol=1e-6, rtol=2.01/65536)
                    torch.testing.assert_close(maximum, scores.max(-1).values,
                                               atol=1e-6, rtol=2.01/65536)
                    self.assertTrue(torch.equal(before, indices))

    @torch.inference_mode()
    def test_paged_prefill_with_independent_extra_lengths(self):
        for extra_topk in [64, 512, 1024, 4096]:
            for layout in ['contiguous', 'row_padding', 'main_page_padding',
                           'extra_page_padding', 'both_page_padding']:
                with self.subTest(extra_topk=extra_topk, layout=layout):
                    q = torch.randn((2, 129, 64, 512), device='cuda', dtype=torch.bfloat16) / 10
                    main_padding = int(layout in ['main_page_padding', 'both_page_padding'])
                    extra_padding = int(layout in ['extra_page_padding', 'both_page_padding'])
                    kv = torch.randn((64, 64 + main_padding, 1, 512), device='cuda', dtype=q.dtype)[:, :64]
                    extra = torch.randn((16, 256 + extra_padding, 1, 512), device='cuda', dtype=q.dtype)[:, :256]
                    kv.div_(10)
                    extra.div_(10)
                    if layout == 'row_padding':
                        q, kv, extra = (padded_last_dim(t) for t in [q, kv, extra])
                    indices = torch.randint(0, 4096, (2, 129, 128), device='cuda', dtype=torch.int32)
                    extra_indices = torch.randint(0, 4096, (2, 129, extra_topk), device='cuda', dtype=torch.int32)
                    indices[:, 0] = -1
                    extra_indices[:, 0] = 2**31 - 1
                    lengths = torch.tensor([0, 17], device='cuda', dtype=torch.int32)
                    extra_lengths = torch.tensor([extra_topk - 1, 0], device='cuda', dtype=torch.int32)
                    sink = torch.randn(64, device='cuda')
                    metadata, _ = get_mla_metadata()
                    out, lse = flash_mla_with_kvcache(
                        q, kv, None, None, 512, metadata, softmax_scale=512**-0.5,
                        indices=indices, attn_sink=sink, extra_k_cache=extra,
                        extra_indices_in_kvcache=extra_indices, topk_length=lengths,
                        extra_topk_length=extra_lengths)
                    rows = [0, 64, 128]
                    parts, masks = [], []
                    for index, cache, page, limit in [
                        (indices, kv, 64, lengths), (extra_indices, extra, 256, extra_lengths)
                    ]:
                        selected_index = index[:, rows].long()
                        valid = (selected_index >= 0) & (selected_index < 4096)
                        valid &= torch.arange(index.shape[-1], device='cuda')[None, None] < limit[:, None, None]
                        safe = selected_index.clamp(0, 4095)
                        parts.append(cache[safe // page, safe % page, 0].float())
                        masks.append(valid)
                    selected = torch.cat(parts, dim=2)
                    valid = torch.cat(masks, dim=2)
                    scores = torch.einsum('bqhd,bqtd->bqht', q[:, rows].float(), selected) * (512**-0.5)
                    scores.masked_fill_(~valid[:, :, None], -torch.inf)
                    expected_lse = scores.logsumexp(-1)
                    weights = torch.exp(scores - torch.logaddexp(expected_lse, sink[None, None])[..., None])
                    expected = torch.einsum('bqht,bqtd->bqhd', weights, selected)
                    self.assert_output(out[:, rows], expected)
                    expected_lse.masked_fill_(torch.isneginf(expected_lse), torch.inf)
                    torch.testing.assert_close(lse.transpose(1, 2)[:, rows], expected_lse,
                                               atol=1e-6, rtol=2.01/65536)
                    self.assertEqual(int(torch.count_nonzero(out[:, 0])), 0)

    @torch.inference_mode()
    def test_independent_page_mapping(self):
        layouts = [(64, 256, 1, 1), (5, 7, 1, 1), (5, 256, 0, 1),
                   (256, 5, 1, 0), (1, 2, 1, 1), (128, 64, 1, 0)]
        for page, extra_page, gap, extra_gap in layouts:
            for head_padding in [0, 7680]:
                with self.subTest(page=page, extra_page=extra_page,
                                  gap=gap, extra_gap=extra_gap,
                                  head_padding=head_padding):
                    q = torch.randn((2, 129, 64, 512), device='cuda', dtype=torch.bfloat16) / 10
                    if head_padding:
                        q = padded_last_dim(q, head_padding)
                    caches, indices, lengths = [], [], []
                    for size, padding, topk, valid_lengths in [
                        (page, gap, 128, [127, 64]),
                        (extra_page, extra_gap, 512, [511, 257]),
                    ]:
                        blocks = (1024 + size - 1) // size
                        cache = torch.randn((blocks, size + padding, 1, 512),
                                            device='cuda', dtype=q.dtype)[:, :size]
                        cache.div_(10)
                        index = torch.randint(0, blocks * size, (2, 129, topk),
                                              device='cuda', dtype=torch.int32)
                        index[:, 0, ::7] = -1
                        index[:, -1, ::11] = 2**31 - 1
                        caches.append(cache)
                        indices.append(index)
                        lengths.append(torch.tensor(valid_lengths, device='cuda', dtype=torch.int32))
                    before = [index.clone() for index in indices]
                    metadata, _ = get_mla_metadata()
                    out, lse = flash_mla_with_kvcache(
                        q, caches[0], None, None, 512, metadata,
                        softmax_scale=512**-0.5, indices=indices[0],
                        extra_k_cache=caches[1], extra_indices_in_kvcache=indices[1],
                        topk_length=lengths[0], extra_topk_length=lengths[1])
                    rows = [0, 64, 128]
                    parts, masks = [], []
                    for cache, index, limit, size in zip(caches, indices, lengths, [page, extra_page]):
                        selected_index = index[:, rows].long()
                        capacity = cache.shape[0] * size
                        valid = (selected_index >= 0) & (selected_index < capacity)
                        valid &= torch.arange(index.shape[-1], device='cuda')[None, None] < limit[:, None, None]
                        safe = selected_index.clamp(0, capacity - 1)
                        parts.append(cache[safe // size, safe % size, 0].float())
                        masks.append(valid)
                    selected = torch.cat(parts, dim=2)
                    valid = torch.cat(masks, dim=2)
                    scores = torch.einsum('bqhd,bqtd->bqht', q[:, rows].float(), selected) * (512**-0.5)
                    scores.masked_fill_(~valid[:, :, None], -torch.inf)
                    expected = torch.einsum('bqht,bqtd->bqhd', scores.softmax(-1), selected)
                    self.assert_output(out[:, rows], expected)
                    torch.testing.assert_close(lse.transpose(1, 2)[:, rows], scores.logsumexp(-1),
                                               atol=1e-6, rtol=2.01/65536)
                    self.assertTrue(all(torch.equal(a, b) for a, b in zip(indices, before)))

    @torch.inference_mode()
    def test_query_buffer_stride_boundary(self):
        for head_stride in [528, 8184, 8192, 8200]:
            for paged in [False, True]:
                with self.subTest(head_stride=head_stride, paged=paged):
                    sq = 129 if paged else 3
                    q = torch.randn((1, sq, 64, 512), device='cuda', dtype=torch.bfloat16) / 10
                    q = padded_last_dim(q, head_stride - 512)
                    cache = torch.randn((256, 1, 512), device='cuda', dtype=q.dtype) / 10
                    indices = torch.randint(0, 256, (1, sq, 128), device='cuda', dtype=torch.int32)
                    if paged:
                        extra_indices = torch.randint(0, 256, (1, sq, 64), device='cuda', dtype=torch.int32)
                        metadata, _ = get_mla_metadata()
                        out, lse = flash_mla_with_kvcache(
                            q, cache.reshape(4, 64, 1, 512), None, None, 512, metadata,
                            softmax_scale=512**-0.5, indices=indices,
                            extra_k_cache=cache.reshape(4, 64, 1, 512),
                            extra_indices_in_kvcache=extra_indices)
                        all_indices = torch.cat([indices, extra_indices], -1)
                        actual_lse = lse.transpose(1, 2)[0]
                        actual_out = out[0]
                    else:
                        actual_out, _, actual_lse = flash_mla_sparse_fwd(
                            q[0], cache, indices[0, :, None], 512**-0.5, 512)
                        all_indices = indices
                    selected = cache[all_indices[0].long(), 0].float()
                    scores = torch.einsum('qhd,qtd->qht', q[0].float(), selected) * (512**-0.5)
                    expected = torch.einsum('qht,qtd->qhd', scores.softmax(-1), selected)
                    self.assert_output(actual_out, expected)
                    torch.testing.assert_close(actual_lse, scores.logsumexp(-1), atol=1e-6, rtol=2.01/65536)

    @unittest.skipUnless(os.environ.get('FLASH_MLA_TEST_LARGE_OFFSETS') == '1',
                         'Set FLASH_MLA_TEST_LARGE_OFFSETS=1 on an idle GPU; requires about 12 GiB free')
    @torch.inference_mode()
    def test_large_query_and_indices_offsets(self):
        for kind in ['query_rows', 'query_heads', 'indices_rows']:
            with self.subTest(kind=kind):
                q = torch.randn((3, 64, 512), device='cuda', dtype=torch.bfloat16) / 10
                kv = torch.randn((257, 1, 512), device='cuda', dtype=q.dtype) / 10
                indices = torch.randint(0, 257, (3, 1, 512), device='cuda', dtype=torch.int32)
                if kind != 'indices_rows':
                    strides = (1 << 30, 512, 1) if kind == 'query_rows' else (512, 1 << 26, 1)
                    view = torch.empty_strided(q.shape, strides, device='cuda', dtype=q.dtype)
                    view.copy_(q)
                    q = view
                else:
                    view = torch.empty_strided(indices.shape, (1 << 30, 512, 1),
                                               device='cuda', dtype=indices.dtype)
                    view.copy_(indices)
                    indices = view
                out, maximum, lse = flash_mla_sparse_fwd(q, kv, indices, 512**-0.5, 512)
                selected = kv[indices[:, 0].long(), 0].float()
                scores = torch.einsum('qhd,qtd->qht', q.float(), selected) * (512**-0.5)
                expected = torch.einsum('qht,qtd->qhd', scores.softmax(-1), selected)
                self.assert_output(out, expected)
                torch.testing.assert_close(maximum, scores.max(-1).values, atol=1e-6, rtol=2.01/65536)
                torch.testing.assert_close(lse, scores.logsumexp(-1), atol=1e-6, rtol=2.01/65536)
                del q, indices, view
                torch.cuda.empty_cache()


if __name__ == '__main__':
    unittest.main(verbosity=2)
