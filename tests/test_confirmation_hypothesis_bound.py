import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_hypothesis_bound as s


class HypothesisCeiling(unittest.TestCase):
    def test_simplex_certification(self):
        rng = np.random.default_rng(5590)
        x = rng.random((3, 91, 6))
        x[:, :, -1] = x[:, :, 1]
        w = rng.random((3, 91))
        w[0] = 0
        y = rng.integers(2, size=91)
        ids = np.arange(91) % 7
        g, b = s.moments(x, y, w, ids)
        r, one, lo, gap = s.optimize(g, b)
        self.assertTrue((gap >= 0).all())
        z, _ = s.combine(x, r, ids)
        gain = (x[..., 0] - y) ** 2 - (z - y) ** 2
        np.testing.assert_allclose((gain * w).sum(), lo.sum(), atol=1e-12)
        v = 2 * b - np.diagonal(g, axis1=1, axis2=2)
        np.testing.assert_allclose(s.dot(v, one), v.max(1))
        for _ in range(100):
            q = rng.dirichlet(np.ones(6), len(r))
            test = s.dot(q, 2 * b - s.product(g, q))
            self.assertTrue((test <= lo + gap + 1e-12).all())

    def test_known_optimum(self):
        g = np.diag([0.0, 1.0, 1.0, 1.0, 1.0, 1.0])[None]
        b = np.array([[0.0, 0.4, 0.4, 0.4, 0.4, 0.4]])
        r, _, lo, gap = s.optimize(g, b)
        self.assertLessEqual(lo[0], 0.6 + 1e-12)
        self.assertGreaterEqual(lo[0] + gap[0], 0.6 - 1e-12)
        self.assertLess(gap[0], 1e-8)
        np.testing.assert_allclose(r[0, 1:], 0.2, atol=1e-6)
        _, _, lo2, gap2 = s.optimize(g, b, limit=0)
        self.assertTrue(lo2[0] < 0.6 <= lo2[0] + gap2[0])

    def test_invalid_mass_and_zero(self):
        r, _, lo, gap = s.optimize(np.zeros((3, 6, 6)), np.zeros((3, 6)))
        self.assertFalse((lo + gap).any())
        self.assertTrue((r[:, 0] == 1).all())
        with self.assertRaises(ValueError):
            s.moments(
                np.zeros((2, 2, 6)),
                np.zeros(2),
                -np.ones((2, 2)),
                np.zeros(2, dtype=int),
            )
