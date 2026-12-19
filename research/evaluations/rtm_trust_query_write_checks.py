"""Verify bounded token updates, isolation and query dependence without model weights."""

import unittest
from types import SimpleNamespace

import rtm_trust_query_write as w
import torch


class QueryChecks(unittest.TestCase):
    def test_radius_and_positions(self):
        h = torch.randn(
            22, 40, dtype=torch.float64, generator=torch.Generator().manual_seed(144701)
        )
        layer = SimpleNamespace(basis=w.directions(h), lengths=h[w.SLOTS].norm(dim=1))
        q = torch.ones(3, 4)
        m = torch.ones(3, 2, 8, dtype=h.dtype)
        offsets = w.Query.offset(layer, q, m)
        frac = offsets.norm(dim=-1) / layer.lengths
        torch.testing.assert_close(frac, h.new_tensor([[1.0, 1.0, 0.5]] * 3))
        diff = w.Query.offset(layer, -q, m)
        torch.testing.assert_close(diff[:, :2], offsets[:, :2])
        torch.testing.assert_close(diff[:, 2], -offsets[:, 2])

    def test_rotate(self):
        t = torch.arange(6, dtype=torch.float64)
        a = t.new_tensor([0.5, 0.25, 0.5, 0.25])
        out = w.rotate(t, a.cos(), a.sin())
        torch.testing.assert_close(out.norm(), t.norm())
        torch.testing.assert_close(w.rotate(out, a.cos(), -a.sin()), t)

    def test_branches(self):
        x = torch.eye(8)
        weight = torch.ones(8, 8)
        m = w.writes(x, weight)
        for n, coords in enumerate(w.base.INDICES):
            self.assertTrue((m[list(coords), n] > 0).all())
            self.assertEqual(m[list(coords), 1 - n].count_nonzero().item(), 0)

    def test_grouped_query(self):
        rng = torch.Generator().manual_seed(144702)

        def draw(*shape):
            return torch.randn(*shape, dtype=torch.float64, generator=rng)

        k, v = draw(2, 5, 2, 8), draw(2, 5, 2, 8)
        q = draw(2, 2, 4, 8)
        got = (q @ k.permute(0, 2, 3, 1)).softmax(-1) @ v.transpose(1, 2)
        ks, vs = [a.transpose(1, 2).repeat_interleave(4, 1) for a in (k, v)]
        control = (q.reshape(2, 8, 1, 8) @ ks.transpose(-1, -2)).softmax(-1) @ vs
        torch.testing.assert_close(got, control.reshape_as(got))
