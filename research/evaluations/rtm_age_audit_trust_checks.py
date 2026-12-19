"""R1547. Event locality, confidence and differentiation of the paired loss."""

import unittest

import numpy as np
import rtm_age_audit_trust as r
import torch


class TrustTests(unittest.TestCase):
    def test_temporal(self):
        rng = np.random.default_rng(154701)
        pi = rng.dirichlet(np.ones(2), size=(3, 64))
        p = rng.uniform(0, 1, size=pi.shape)
        d = {
            "answers": p.tolist(),
            "pi": pi.tolist(),
            "steps": [1, 30, 51],
            "baseline": (p * pi).sum(-1).tolist(),
        }
        x, q, _, _ = r.encode(d)
        xb = x.reshape(3, 64, 2, 8)
        e, h = r.w.query.base.INDICES
        for i, t in enumerate(d["steps"]):
            self.assertFalse(xb[i, :t].any())
            self.assertFalse(q.view(3, 64, 2, 4)[i, :t].any())
            a = xb[i, t:, :, list(e)]
            self.assertTrue(torch.equal(a, a[0:1].expand_as(a)))
            self.assertFalse(xb[i, t, :, h[1]].any())
        pi[:, 40:] = pi[:, 40:, ::-1].copy()
        p[:, 40:] = p[:, 40:, ::-1].copy()
        x2, q2, _, _ = r.encode(d | {"pi": pi.tolist(), "answers": p.tolist()})
        for a, b in ((x, x2), (q, q2)):
            self.assertTrue(
                torch.equal(a.view(3, 64, 2, -1)[:, :40], b.view(3, 64, 2, -1)[:, :40])
            )

    def test_paired_loss(self):
        a = torch.tensor([[0.25, 0.75], [0.6, 0.1]], dtype=torch.float64)
        pi = torch.tensor([[0.5, 0.5], [0.35, 0.65]], dtype=torch.float64)
        bits = torch.tensor([0, 1])
        y = torch.tensor([1.0, 0.0], dtype=torch.float64)
        s = torch.zeros(4, dtype=torch.float64, requires_grad=True)
        p, _ = r.combine(pi, a, s)
        expected = (
            (15 * (p[0, 0] - 1) ** 2 + (p[0, 1] - 1) ** 2)
            + (15 * p[1, 1] ** 2 + p[1, 0] ** 2)
        ) / 32
        torch.testing.assert_close(r.objective(p, y, bits), expected)
        torch.testing.assert_close(
            r.objective(p, y, bits), r.objective(p.flip(-1), y, 1 - bits)
        )
        self.assertTrue(
            torch.autograd.gradcheck(
                lambda z: r.objective(r.combine(pi, a, z)[0], y, bits), s
            )
        )
