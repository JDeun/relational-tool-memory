"""Shared-bit and concave-envelope checks independent of the archived outcomes."""

import unittest

import numpy as np
import rtm_trust_receipt_certify as bound

err = bound.err


class DeliveryTests(unittest.TestCase):
    def test_shared_and_separate(self):
        masks = {k: err.placement(32, k) for k in (1, 2)}
        self.assertEqual([len(m) for m in masks.values()], [33, 529])
        x = np.tile([[0.0, 1.0]], (16, 1))
        a = np.zeros(16, int)
        s = err.by_domain((x, a), (x, a), masks)
        self.assertTrue(all(v[0] == 0 for v in s.values()))
        r = err.by_domain((x, a), (x, 1 - a), masks)
        self.assertEqual(r["random"][0], 0)
        self.assertEqual(r["worst1"][0], -1 / 16)
        self.assertEqual(r["worst2"][0], -2 / 16)

    def test_counterfactual(self):
        rng = np.random.default_rng(150201)
        y = rng.integers(2, size=(128, 5))
        base = rng.random(y.shape)
        forks = rng.random((128, 2, 5))
        poly = bound.polynomials(bound.coefficients(y, base, forks))
        for x in (0.0, 0.13, 0.5, 1.0):
            worst = []
            for j in range(8):
                sl = slice(16 * j, 16 * (j + 1))
                vals = []
                for i in range(17):
                    pick = (np.arange(16) == i).astype(int)
                    pred = (1 - x) * base[sl] + x * forks[sl][np.arange(16), pick]
                    vals.append(((base[sl] - y[sl]) ** 2 - (pred - y[sl]) ** 2).mean())
                worst.append(min(vals))
            self.assertAlmostEqual(np.mean(worst), bound.support(poly, x)[0])
        result = bound.solve(poly)
        self.assertLessEqual(
            max(bound.support(poly, x)[0] for x in np.linspace(0, 1, 101)),
            result["upper"],
        )

    def test_known_extrema(self):
        def solve(a, b):
            return bound.solve(np.repeat(np.array([[a], [b]], float), 8, axis=0))

        self.assertAlmostEqual(solve([0.3, 0.3], [0.4, 0.3])["alpha"], 0.5)
        self.assertEqual(solve([0.2, 0.1], [-0.01, 0.2])["alpha"], 0)
        self.assertEqual(solve([0.7, 0.2], [0.8, 0.1])["alpha"], 1)
        # The worst panel switches at a nonsmooth maximum, x=.6.
        r = solve([0.2, 0.05], [0.44, 0.45])
        self.assertAlmostEqual(r["alpha"], 0.6)
        self.assertAlmostEqual(r["gain"], 0.102)
        self.assertLess(r["upper"] - r["gain"], 2e-12)
