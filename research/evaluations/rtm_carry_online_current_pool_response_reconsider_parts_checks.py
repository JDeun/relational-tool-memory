"""R2955 invariants. Verify state separation, convex shrinkage and exclusions."""

import unittest

import numpy as np
import rtm_carry_online_current_pool_response_reconsider_parts as audit


class StateDiagnostics(unittest.TestCase):
    def test_sign(self):
        use = np.array([True, True, True, False])
        a = np.array([0.0, 0.2, 1.0, 1.0])
        start = np.full(4, 0.5)
        new = np.array([0.4, 0.9, 0.7, 0.5])
        y = np.array([0.0, 0.0, 1.0, 1.0])
        stats = audit.parts(a, use, start, start, new, y)
        np.testing.assert_array_equal(stats[1, :, :3], np.eye(3))
        np.testing.assert_allclose(stats[3].sum(-1), [0.09, -0.56, 0.16])
        with self.assertRaises(AssertionError):
            audit.parts(a, use, start, start, new + 0.01, y)

    def test_rates(self):
        g = np.random.default_rng(295501)
        q = g.uniform(size=100)
        l = g.normal(size=100)
        q[0] = l[0] = 0.0
        a, v = audit.optimum(l, q)
        self.assertTrue((a >= 0).all() and (a <= 1).all())
        u = np.linspace(0, 1, 1001)[:, None]
        grid = (u * (l - u * q)).max(0)
        self.assertTrue((v >= grid - 1e-14).all())
        self.assertTrue((v - grid <= q * 0.0005**2 + 1e-14).all())


if __name__ == "__main__":
    unittest.main()
