"""Check exact scalar factorization, its counterexample and the Qwen grid."""

import unittest
from fractions import Fraction

import numpy as np
import rtm_trust_cause_certificate as cert
import rtm_trust_cause_grid as grid
import torch


class SlopeTests(unittest.TestCase):
    def test_signed_projection(self):
        with np.load(grid.fit.PATH, allow_pickle=False) as f:
            w = f["matrix"][grid.fit.ARMS.index("direct")]
        m = cert.matrix(w)
        proof = cert.bound(m)
        interior = proof["interior"]
        u, v = (np.array(list(map(Fraction, interior[k]))) for k in ("u", "v"))
        f, q = map(Fraction, (interior["f"], interior["q"]))
        self.assertEqual((sum(u), sum(v)), (1, 1))
        e = (1 - f) * u + f * v
        d = (q - f) * (v - u)
        z = (e @ np.vectorize(Fraction, otypes=[object])(w[0])) * (
            d @ np.vectorize(Fraction, otypes=[object])(w[1])
        )
        self.assertEqual(z[2] - z[3] - z[4] + z[5], e @ m @ d)
        self.assertEqual(e @ m @ d, Fraction(interior["exact"]) * (q - f))
        self.assertLess(Fraction(interior["exact"]), 0)

    def test_grid(self):
        x = grid.grid()
        self.assertEqual(len(torch.unique(x, dim=0)), 1320)
        e, current = (2 * x).chunk(2, -1)
        q = current[:, 2:].sum(-1, keepdim=True)
        f = e[:, 2:].sum(-1, keepdim=True)
        u = e[:, :2] / (1 - f)
        v = e[:, 2:] / f
        torch.testing.assert_close(
            current - e, (q - f) * torch.cat([-u, v], -1), rtol=0, atol=1e-12
        )

    def test_margins(self):
        m = np.tile(np.array([Fraction(0)] * 2 + [Fraction(1)] * 6), (8, 1))
        p = cert.bound(m)
        self.assertTrue(p["positive"])
        self.assertEqual(p["upper"]["exact"], "1")
        self.assertEqual(p["lower"]["exact"], "1")
