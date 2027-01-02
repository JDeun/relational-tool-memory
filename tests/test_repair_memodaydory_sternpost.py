"""Gradient, initialization and correction checks for learned writes."""

import unittest

import rtm_repair_memodaydory_sternpost as s
import torch
from test_repair_memodaydory_gunport_read import small


class Sternpost(unittest.TestCase):
    def test_prior(self):
        *_, b = small()
        q = b.pair
        self.assertTrue(torch.equal(s.slot(q.xp, s.prior()), q.xp))
        torch.testing.assert_close(s.read(q, s.prior()), (q.mass * q.table).sum(2))

    def test_gradients(self):
        net, v, _, _, b = small()
        cache = s.r.prepare(net, v).state
        w = s.prior() + 0.06 * torch.sin(torch.arange(49, dtype=v.x.dtype))
        w.requires_grad_()
        x = b.pair.xp.clone().requires_grad_()
        z = s.slot(x, w)
        full = s.cw.layer(net, v.x, z)[:, :, -1]
        compact = s.differentiable(net, cache, z.flatten(0, 1)).reshape_as(full)
        torch.testing.assert_close(full, compact, atol=1e-10, rtol=1e-10)
        for a, c in zip(
            torch.autograd.grad(
                s.value(z, full - z, w).sum(), (w, x), retain_graph=True
            ),
            torch.autograd.grad(s.value(z, compact - z, w).sum(), (w, x)),
            strict=True,
        ):
            torch.testing.assert_close(a, c, atol=1e-9, rtol=1e-9)
            self.assertGreater(float(a.norm()), 0.0)
        self.assertGreater(float((z.detach() - x.detach()).norm()), 0.0)

    def test_replay(self):
        net, v, empty, est, b = small()
        y = torch.tensor(
            [[1.0, -1.0], [-1.0, 1.0], [-1.0, -1.0], [1.0, -1.0]], dtype=v.x.dtype
        ).repeat(2, 1)
        standard = s.rd.heads([b], y)
        w = s.prior() + 0.05 * torch.cos(torch.arange(49, dtype=v.x.dtype))
        weights = standard, dict.fromkeys(s.KINDS, w)
        *_, a, z, changes = s.run(net, v, empty, est, weights)
        self.assertEqual(len(changes), 16)
        self.assertLess(max(a[2], z[2]), 1e-9)
        self.assertTrue(torch.equal(a[1]["noWrite"], z[1]["noWrite"]))
        self.assertFalse(torch.equal(a[1]["off"], a[1]["internal"]))
