import unittest
from itertools import product
from math import factorial

import numpy as np
import rtm_carry_online_budget_confirmation_source_stop_population as s


class TestPopulation(unittest.TestCase):
    def test_explicit_support(self):
        # Independent expansion over ordered triples with varying orientations.
        q = 0.72
        read = (np.arange(32) ** 2 % 17) / 16.0
        x, w = s.support(3, read, np.array([q]))
        exact = np.zeros((len(x), 2))
        for kind, c, y in np.ndindex(4, 2, 2):
            for row in product(range(4), repeat=3):
                k = sum(read[kind * 8 + 2 * z + c] for z in row)
                u = np.prod([q if (z % 2) ^ c == y else 1 - q for z in row])
                exact[np.nonzero(x == k)[0][0], y] += u / (16 * 8)
        np.testing.assert_allclose(exact, w[..., 0], rtol=0, atol=1e-14)
        with self.assertRaises(ValueError):
            s.support(3, read + 2, np.array([q]))

    def test_primary(self):
        k = np.array([0.0, 0.03, 3.7, 4.85, 9.0])
        got = s.forecasts(k, 9)
        expect = s.frozen.predict(k[:, None], 9, s.I, s.J, s.D)
        np.testing.assert_allclose(got, expect, rtol=0, atol=1e-14)
        with self.assertRaises(ValueError):
            s.forecasts(k, 9, "no")

    def test_both_late_ablations(self):
        def beta(a, b):
            return factorial(a) * factorial(b)

        for mode in ("stay", "recent"):
            p = s.forecasts(np.array([6.0]), 9, mode)
            for h, (d, i, j) in enumerate(zip(s.D, s.I, s.J, strict=True)):
                a = j + (i if mode == "stay" else 0)
                b = 4 + d - j + (8 - i if mode == "stay" else 0)
                u, v = beta(a + 6, b + 3), beta(a + 3, b + 6)
                self.assertAlmostEqual(p[0, h], u / (u + v), places=12)

    def test_crossing(self):
        x = s.crossover(
            np.array([[1, -3], [-2, 2], [1, 2], [-2, -2], [0, 0], [1, 0], [0, -1]])
        )
        np.testing.assert_allclose(x, [0.25, 0.5, -1, -1, -1, 1, 0])
