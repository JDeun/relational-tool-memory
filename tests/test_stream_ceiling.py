import unittest

import numpy as np
import rtm_carry_online_budget_stream_ceiling as m


def row(u, v, b, c, d):
    z = np.zeros(149)
    z[1:3] = u, v
    z[3], z[27], z[51] = b, c, d
    return z


class CeilingTests(unittest.TestCase):
    def test_shared_cap(self):
        # -a^2 + 2t - t^2 with t<=a is maximised at a=t=1/2.
        obj = row(0, 1, 2, 0, 1)
        x, val, eps = m.peak(obj)
        self.assertLess(eps, 1e-13)
        self.assertAlmostEqual(val, 0.5)
        np.testing.assert_allclose(x[0, :2], 0.5)
        g = row(-1, 0, 0, 0, 0)
        g[0] = 0.25
        fit = m.certify(obj, g[None], np.zeros((2, 25)))
        self.assertTrue(fit["certified"])
        self.assertAlmostEqual(fit["upper"], 0.375)
        self.assertGreaterEqual(fit["minimum"], 0)

    def test_cross_and_linear(self):
        # -(a-t)^2 - (a-.6)^2 + .36.
        x, val, _ = m.peak(row(1.2, 2, 0, -2, 1))
        np.testing.assert_allclose(x[0, :2], 0.6)
        self.assertAlmostEqual(val, 0.36)
        self.assertAlmostEqual(m.peak(row(-1, 0, 3, 0, 0))[1], 2)
        with self.assertRaises(ValueError):
            m.peak(row(0, 0, 0, 1, 1))

    def test_interior_and_invalid_anchor(self):
        x, v, _ = m.peak(row(1.2, 1, 0.4, 0, 1))
        np.testing.assert_allclose(x[0, :2], [0.6, 0.2])
        self.assertAlmostEqual(v, 0.4)
        with self.assertRaises(ValueError):
            m.certify(row(1, 0, 0, 0, 0), np.zeros((1, 149)), x)
