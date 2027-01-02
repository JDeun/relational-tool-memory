"""Hand fixtures for the ordered retention expansion."""

import math
import unittest
from types import SimpleNamespace as Box

import rtm_repair_memodaydory_oncilla as o
import torch


def tensor(x):
    return torch.tensor(x, dtype=torch.float64)


class TestExpansion(unittest.TestCase):
    def test_order_with_prefix(self):
        # Start (2,4), decay to (1,2), add (1,0), then subtract (.5,.5).
        start = tensor([[[[2], [4]]]])
        decay = tensor([[[-math.log(2)]]])
        beta = tensor([[[0.5, 0.5]]])
        key = tensor([[[[[1, 0]], [[0.5, 0.5]]]]])
        value = tensor([[[[[3]], [[0]]]]])
        q = tensor([[[[0, 1]]]])
        raw, state = o.triangular(start, decay, beta, key, value, q)
        torch.testing.assert_close(state, tensor([[[[1.5], [1.5]]]]))
        self.assertAlmostEqual(float(raw.item()), 1.5 / math.sqrt(2))
        _, reverse = o.triangular(start, decay, beta, key.flip(2), value.flip(2), q)
        self.assertFalse(torch.allclose(reverse, state))

    def test_paused_clock_is_still_causal(self):
        start = tensor([[[[2]]]])
        decay = tensor([[[0], [0], [0]]])
        beta = tensor([[[1], [0], [1]]])
        key = tensor([[[[[1]]], [[[1]]], [[[1]]]]])
        value = tensor([[[[[3]]], [[[-10]]], [[[7]]]]])
        q = tensor([[[[1]], [[1]], [[1]]]])
        raw, state = o.triangular(start, decay, beta, key, value, q)
        torch.testing.assert_close(raw.flatten(), tensor([3, 3, 7]))
        self.assertEqual(float(state.item()), 7.0)

    def test_ordered_oracle(self):
        start = tensor([[[[0.5, -0.75], [0, 1]], [[2, 3], [4, 5]]]])
        decay = tensor(
            [[[-0.1, -0.2], [0, -0.5], [-0.3, 0]], [[0, -0.125], [-0.5, -0.2], [0, 0]]]
        )
        beta = (torch.arange(24, dtype=torch.float64).reshape(2, 3, 2, 2) % 7) / 8
        key = ((torch.arange(48, dtype=torch.float64) % 13) - 6).reshape(
            2, 3, 2, 2, 2
        ) / 10
        value = ((torch.arange(48, dtype=torch.float64) % 5) - 2).reshape(
            2, 3, 2, 2, 2
        ) / 3
        q = key[:, :, 1]
        raw, final = o.triangular(start, decay, beta, key, value, q)
        state = start
        for i in range(3):
            state = state * decay[:, i].exp()[..., None, None]
            for j in range(2):
                k = key[:, i, j]
                delta = beta[:, i, j, :, None] * (
                    value[:, i, j] - (k[..., None] * state).sum(-2)
                )
                state = state + k[..., None] * delta[..., None, :]
            expected = (q[:, i, ..., None] * state).sum(-2) / math.sqrt(2)
            torch.testing.assert_close(expected, raw[:, i], atol=1e-13, rtol=0)
        torch.testing.assert_close(final, state, atol=1e-13, rtol=0)

    def test_direct_tail_advances_even_when_retention_pauses(self):
        # One head, one scalar innovation, two layers with identity readout.
        # The first holds either the first or the second value through the end.
        def parts(net, history):
            v = history[..., -1, None, None]
            return v, torch.ones_like(v), torch.ones_like(v[..., 0])

        cache = Box(
            _MIX="",
            Cache=lambda t, s: Box(tail=t, state=s),
            _project=lambda net, x: (x, x, torch.zeros_like(x), torch.ones_like(x)),
            _parts=parts,
            unit=lambda x: x,
        )
        layer = Box(linear=lambda name, u: u)
        model = Box(
            SITES=(0, 2),
            g=Box(cache=cache, post=lambda net, h, x, gate, raw, count: raw.flatten(1)),
        )
        prefix = cache.Cache(tensor([[[3]]]), tensor([[[[3]]]]))
        stack = Box(
            ctx=Box(net=Box(w={"model.embed_tokens.weight": tensor([[5], [7]])})),
            nets=(layer, layer),
            prev=(prefix, prefix),
        )
        reads, saved = o.direct(
            model, stack, torch.tensor([[0, 1], [0, 1]]), (0,), tensor([[1, 0], [0, 1]])
        )
        torch.testing.assert_close(reads[..., 0], tensor([[5, 5], [3, 7]]))
        torch.testing.assert_close(saved[0].tail.flatten(), tensor([7, 7]))
        torch.testing.assert_close(saved[1].tail.flatten(), tensor([5, 7]))
        torch.testing.assert_close(saved[1].state.flatten(), tensor([5, 7]))

    def test_sign_ties(self):
        self.assertEqual(o.mismatches(tensor([0, 0, 1]), tensor([1e-13, -1e-13, 0])), 2)
