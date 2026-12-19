"""R1539. Separate memory channels, finite differences and safe odds updates."""

import unittest

import numpy as np
import rtm_age_audit_write as w
import torch


class AuditWriteTests(unittest.TestCase):
    def test_channel_independence(self):
        rng = np.random.default_rng(12)
        z = rng.dirichlet(np.ones(8), size=64).reshape(64, 2, 2, 2)
        changed = z.copy()
        changed[31:] = changed[31:, ..., ::-1]
        pack = w.data.transfer.source.encode
        before, after = pack(z), pack(changed)
        x, q, p = w.encode(before, after)
        y, r, s = w.encode(before, before)
        episode, relation = w.query.base.INDICES
        self.assertFalse(y[:, list(episode)].any())
        self.assertTrue(x[31:, list(episode)].abs().max() > 0)
        self.assertTrue(x[:, list(relation)].abs().max() > 0)
        self.assertFalse(x[0].any())
        for a, b in ((x, y), (q, r), (p, s)):
            self.assertTrue(torch.equal(a[:31], b[:31]))
        a, b, c = w.encode(before, after)
        for old, new in ((x, a), (q, b), (p, c)):
            self.assertTrue(torch.equal(old, new))

    def test_odds_limits(self):
        p = torch.tensor([0.0, 1.0, 0.5, 0.05], dtype=torch.double)
        torch.testing.assert_close(w.combine(p, torch.zeros_like(p)), p)
        s = p.new_tensor([1.0, -1.0, 3.0, -2.0])
        self.assertTrue(torch.equal(w.combine(p, s)[:2], p[:2]))
        torch.testing.assert_close(w.combine(p, s), 1 - w.combine(1 - p, -s))

    def test_gradient(self):
        g = torch.Generator().manual_seed(153901)
        x = torch.randn(10, 8, generator=g, dtype=torch.double)
        u = torch.randn(8, 8, generator=g, dtype=x.dtype, requires_grad=True)

        def loss(m):
            mem = w.query.writes(x, m)
            t = (mem[:, :, 0] + mem[:, :, 5]).sum(1)
            return w.combine(x[:, 1].sigmoid(), t).sum()

        self.assertTrue(torch.autograd.gradcheck(loss, u))
        for half in torch.autograd.grad(loss(u), u)[0].chunk(2):
            self.assertGreater(half.norm(), 0)
