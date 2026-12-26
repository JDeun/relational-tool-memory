"""Independent validation of four-read mixtures and degenerate scores."""

import unittest

import numpy as np
import rtm_trust_live_corners_limit as bound


class Bounds(unittest.TestCase):
    def test_simplex(self):
        x = np.eye(4)
        for y, true in [
            (np.zeros(4), np.full(4, 0.25)),
            (np.array([0, 0, 1, 1]), np.array([0, 0, 0.5, 0.5])),
        ]:
            w, loss, gap = bound.solve(x, y)
            np.testing.assert_allclose(w, true, atol=1e-12, rtol=0)
            self.assertLess(gap, 1e-12)
            self.assertAlmostEqual(loss, np.mean((true - y) ** 2))
        rng = np.random.default_rng(133901)
        for n in (1, 2, 8, 300):
            for _ in range(10):
                x = rng.random((n, 4))
                x[:, 1] = x[:, 2]
                y = rng.integers(2, size=n)
                w, loss, gap = bound.solve(x, y)
                self.assertTrue(w.min() >= 0 and abs(w.sum() - 1) < 1e-12)
                self.assertLess(gap, 1e-9)
                self.assertLessEqual(
                    loss, np.mean((x - y[:, None]) ** 2, axis=0).min() + 1e-12
                )
                check = np.mean(2 * (x @ w - y)[:, None] * (x - x @ w[:, None]), axis=0)
                self.assertGreaterEqual(check.min(), -1e-9)

    def test_strata(self):
        z = np.full((64, 4, 2), 0.125)
        corners = np.full((64, 4), 0.5)
        keys = bound.study.groups(z, corners)
        np.testing.assert_array_equal(keys["detail"], np.repeat(np.arange(4, 8), 16))
        y = np.arange(64) % 2
        test = bound.upper(corners, y, keys, 0.25)
        for k in test:
            self.assertAlmostEqual(test[k]["loss"], 0.25)
            self.assertTrue(test[k]["below"])
