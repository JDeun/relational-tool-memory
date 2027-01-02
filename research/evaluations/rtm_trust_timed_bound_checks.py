"""Checks for R1355–56 constrained oracle bounds."""

import unittest
from itertools import product

import numpy as np
import rtm_trust_timed_bound as run


class TimedChecks(unittest.TestCase):
    def test_order(self):
        raw = np.arange(192 * 8).reshape(192, 8)
        aligned = run.reorder(raw)
        for i in range(128):
            a, j = divmod(i, 64)
            q, h = divmod(j, 2)
            np.testing.assert_array_equal(aligned[i], raw[64 * a + 32 * h + q])
        np.testing.assert_array_equal(aligned[128:], raw[128:])

    def test_oracle(self):
        rng = np.random.default_rng(135501)
        for _ in range(12):
            x = rng.random((7, 4))
            y = rng.integers(2, size=7)
            schedule = [0, 2, 6]
            values, w = run.interval_fit(x, y, schedule)
            hard = min(
                ((x[np.arange(7), np.repeat(a, [2, 4, 1])] - y) ** 2).mean()
                for a in product(range(4), repeat=3)
            )
            self.assertAlmostEqual(hard, values[0])
            self.assertEqual(len(w), 3)
            mix = rng.dirichlet(np.ones(4), size=(128, 3))
            witness = (
                (np.einsum("ij,kij->ki", x, np.repeat(mix, [2, 4, 1], axis=1)) - y) ** 2
            ).mean(1)
            self.assertGreaterEqual(witness.min(), values[1] - values[2] - 1e-12)
            fine, _ = run.interval_fit(x, y, range(7))
            self.assertAlmostEqual(fine[0], fine[1])
            self.assertLessEqual(fine[1], values[1] + 1e-12)

    def test_shared_mixture_and_boundary(self):
        x = np.tile([0.0, 0.0, 1.0, 1.0], (4, 1))
        y = np.array([0, 0, 1, 1])
        np.testing.assert_allclose(
            run.interval_fit(x, y, [])[0], [0.5, 0.25, 0], atol=1e-12
        )
        np.testing.assert_allclose(run.interval_fit(x, y, [2])[0], 0, atol=1e-12)
        for bad in ([2, 2], [-1], [4], [3, 2]):
            with self.assertRaises(AssertionError):
                run.interval_fit(x, y, bad)
