import os
import unittest

import torch

from flash_mla import flash_mla_sparse_fwd


class Gfx936ReusewideTests(unittest.TestCase):
    SKV = 49152
    @classmethod
    def setUpClass(cls):
        if not torch.cuda.is_available():
            raise unittest.SkipTest('Requires gfx936')
        if torch.cuda.get_device_properties(0).gcnArchName.split(':')[0] != 'gfx936':
            raise unittest.SkipTest('Requires gfx936')

    def setUp(self):
        torch.manual_seed(9361118)
        previous_tf32 = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False
        self.addCleanup(setattr, torch.backends.cuda.matmul, 'allow_tf32', previous_tf32)
        name = 'FLASH_MLA_DISABLE_PREFILL_REUSEWIDE'
        previous = os.environ.pop(name, None)
        self.addCleanup(lambda: os.environ.pop(name, None) if previous is None
                        else os.environ.__setitem__(name, previous))

    def make_inputs(self, sq, padded):
        q = torch.randn(sq, 64, 544 if padded else 512,
                        device='cuda', dtype=torch.bfloat16)[..., :512]
        kv = torch.randn(self.SKV, 1, 1024 if padded else 512,
                         device='cuda', dtype=q.dtype)[..., :512]
        indices = torch.empty(sq, 1, 704 if padded else 640,
                              device='cuda', dtype=torch.int32)[..., :640]
        lengths = torch.full((sq,), 640, device='cuda', dtype=torch.int32)
        sink = torch.randn(64, device='cuda')
        return q, kv, indices, lengths, sink

    def fill_state(self, indices, lengths, state):
        lengths.fill_(640)
        if (state == 'independent' or '_independent' in state or
                state in ('suffix_collision', 'ragged_partial')):
            indices.copy_(torch.randint(0, self.SKV, indices.shape, device='cuda',
                                       dtype=torch.int32).sort(-1).values)
        else:
            indices.copy_(torch.arange(640, device='cuda', dtype=torch.int32)[None, None])
        if state == 'partial':
            lengths[::3] = 127
            lengths[1::3] = 0
            indices[:, :, 10] = -1
            indices[:, :, 23] = self.SKV
        elif state == 'empty':
            lengths.zero_()
        elif state.startswith('length_'):
            length = int(state.split('_')[1])
            lengths.fill_(length)
            indices[:, :, length:] = -1
            if state.endswith('_invalid'):
                indices[:, :, 0] = -1
                indices[:, :, length - 2] = self.SKV
                indices[:, :, length - 1] = self.SKV + 17
        elif state == 'invalid_partial':
            lengths.fill_(256)
            indices.fill_(-1)
        elif state == 'ragged_partial':
            choices = torch.tensor([255, 256, 257, 320, 512, 639], device='cuda', dtype=torch.int32)
            rows = torch.arange(indices.shape[0], device='cuda')
            lengths.copy_(choices[(rows // 16) % len(choices)])
            slots = torch.arange(640, device='cuda')
            indices.masked_fill_(slots[None, None] >= lengths[:, None, None], -1)
        elif state == 'suffix_collision':
            lengths.fill_(512)
            indices[:, :, 509:512] = torch.tensor(
                [self.SKV - 3, self.SKV - 2, self.SKV - 1], device='cuda')
            indices[:, :, 512:] = -1

    def assert_reference(self, outputs, q, kv, indices, lengths, sink):
        # Bound reference memory independently of SQ; verify every query row.
        for start in range(0, q.shape[0], 16):
            stop = min(start + 16, q.shape[0])
            ix = indices[start:stop, 0].long()
            valid = ((ix >= 0) & (ix < kv.shape[0]) &
                     (torch.arange(640, device='cuda')[None] < lengths[start:stop, None]))
            values = kv[ix.clamp(0, kv.shape[0] - 1), 0].float()
            scores = q[start:stop].float() @ values.transpose(-1, -2) * (512 ** -0.5)
            scores.masked_fill_(~valid[:, None], -torch.inf)
            lse = scores.logsumexp(-1)
            maximum = scores.amax(-1)
            weights = torch.exp(scores - torch.logaddexp(lse, sink[None])[..., None]).nan_to_num()
            expected = weights @ values
            actual = outputs[0][start:stop].float()
            difference = actual - expected
            relative = (difference.square().mean() / expected.square().mean().clamp_min(1e-20)).sqrt()
            self.assertLess(relative.item(), 0.012)
            self.assertLess(difference.abs().max().item(), 0.04)
            torch.testing.assert_close(outputs[1][start:stop], maximum, atol=1e-5, rtol=3e-5)
            torch.testing.assert_close(outputs[2][start:stop], lse.masked_fill(torch.isneginf(lse), torch.inf),
                                       atol=1e-5, rtol=3e-5)

    @torch.inference_mode()
    def test_unsorted_indices_preserve_valid_prefix(self):
        for partial in (False, True):
            with self.subTest(partial=partial):
                q, kv, indices, lengths, sink = self.make_inputs(512, False)
                indices.copy_(torch.randint(0, self.SKV, indices.shape,
                                            device='cuda', dtype=torch.int32))
                if partial:
                    lengths[::3] = 256
                    lengths[1::3] = 0
                    indices[:, :, 17] = -1
                    indices[:, :, 31] = self.SKV
                original = indices.clone()
                outputs = flash_mla_sparse_fwd(
                    q, kv, indices, 512 ** -0.5,
                    attn_sink=sink, topk_length=lengths)
                self.assert_reference(outputs, q, kv, original, lengths, sink)
                self.assertTrue(torch.equal(indices, original))

    @torch.inference_mode()
    def test_graph_input_changes_and_repeatability(self):
        for sq, padded in [(512, False), (513, True), (1024, False), (1025, True)]:
            with self.subTest(sq=sq, padded=padded):
                q, kv, indices, lengths, sink = self.make_inputs(sq, padded)

                def call():
                    return flash_mla_sparse_fwd(q, kv, indices, 512 ** -0.5,
                                               attn_sink=sink, topk_length=lengths)

                stream = torch.cuda.Stream()
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    self.fill_state(indices, lengths, 'shared')
                    for _ in range(3):
                        call()
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph, stream=stream):
                        captured = call()
                    states = ['shared', 'independent', 'partial', 'empty']
                    states += [f'length_{length}_{pattern}' for length in (255, 256, 257, 320, 512, 639)
                               for pattern in ('independent', 'shared')]
                    states += [f'length_{length}_independent_invalid' for length in (256, 639)]
                    states += ['invalid_partial', 'ragged_partial', 'suffix_collision', 'shared']
                    for state in states:
                        with self.subTest(state=state):
                            self.fill_state(indices, lengths, state)
                            original = indices.clone()
                            eager = call()
                            graph.replay()
                            self.assert_reference(captured, q, kv, indices, lengths, sink)
                            for actual, expected in zip(captured, eager):
                                self.assertTrue(torch.equal(actual, expected))
                            first = [value.clone() for value in captured]
                            for _ in range(32):
                                graph.replay()
                                for actual, expected in zip(captured, first):
                                    self.assertTrue(torch.equal(actual, expected))
                            self.assertTrue(torch.equal(indices, original))
                torch.cuda.current_stream().wait_stream(stream)


if __name__ == '__main__':
    unittest.main()
