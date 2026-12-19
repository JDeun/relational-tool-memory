import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_envelope as f


class TestEnvelope(unittest.TestCase):
    def test_piecewise(self):
        rng = np.random.default_rng(5490)
        for i in range(8):
            r = rng.random(15)
            d = r - rng.random(15)
            d[::3] = 0
            w = rng.random(15)
            result = f.optimize(r, d, w)
            grid = np.linspace(0, 2, 50001)[:, None]
            actual = (r**2 - np.clip(r - grid * d, 0, 1) ** 2) @ w
            self.assertGreaterEqual(result["peak"] + 1e-12, actual.max())
            self.assertLess(result["peak"] - actual.max(), 1e-8)
            self.assertAlmostEqual(result["single"], actual[25000])

    def test_edges(self):
        r = np.array([0.0, 1.0, 0.5, 0.5])
        w = np.ones_like(r)
        a = f.optimize(r, r, w)
        self.assertEqual(a["peak"], 1.5)
        self.assertEqual(f.optimize(r, np.zeros_like(r), w)["peak"], 0.0)
        with self.assertRaises(ValueError):
            f.optimize(r, r, -w)
