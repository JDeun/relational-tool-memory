"""Enumerate switch paths, hull chords and continuous blend losses."""

import unittest
from itertools import product

import numpy as np
import rtm_trust_live_switch as s


class Switching(unittest.TestCase):
    def test_paths(self):
        rng = np.random.default_rng(134001)
        for arms in (1, 2, 4):
            for t in range(1, 7):
                loss = rng.random((2, t, arms))
                paths = np.array(list(product(range(arms), repeat=t)))
                used = (np.diff(paths, axis=1) != 0).sum(1)
                for x, y in zip(loss, s.costs(loss), strict=True):
                    brute = x[np.arange(t), paths].mean(1)
                    expected = [brute[used <= j].min() for j in range(t)]
                    np.testing.assert_allclose(y, expected, rtol=0, atol=1e-12)
                    q = s.hull(y)
                    for j in range(t):
                        chords = [
                            ((b - j) * y[a] + (j - a) * y[b]) / (b - a)
                            for a in range(j + 1)
                            for b in range(j, t)
                            if a < b
                        ]
                        self.assertAlmostEqual(q[j], min([y[j], *chords]))

    def test_relaxation(self):
        rng = np.random.default_rng(134101)
        for _ in range(50):
            x = rng.random((8, 4))
            y = rng.integers(2, size=(8, 1))
            weights = rng.dirichlet(np.ones(4), 8)
            v = np.abs(np.diff(weights, axis=0)).sum() / 2
            q = s.hull(s.costs(((x - y) ** 2)[None])[0])
            lower = np.interp(v, np.arange(8), q) - (np.ptp(x, axis=1) ** 2).mean() / 4
            actual = (((x * weights).sum(1) - y.ravel()) ** 2).mean()
            self.assertLessEqual(lower, actual + 1e-12)
