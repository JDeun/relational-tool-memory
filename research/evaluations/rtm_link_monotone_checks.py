"""Exhaust all contiguous partitions of small weighted persistence sequences."""

import itertools
import unittest

import numpy as np
import rtm_link_monotone as study


def brute(h, start, end, y, mass):
    keys = np.unique(h)
    best = np.inf
    for cuts in itertools.product((0, 1), repeat=len(keys) - 1):
        labels = np.cumsum([0, *cuts])[np.searchsorted(keys, h)]
        score = 0.0
        last = 0.0
        for i in range(1 + sum(cuts)):
            idx = labels == i
            d = end[idx] - start[idx]
            r = y[idx] - start[idx]
            w = mass[idx]
            if not (w * d * d).sum():
                score += np.sum(w * r**2)
                continue
            z = np.clip(np.sum(w * d * r) / np.sum(w * d * d), 0.0, 1.0)
            if z < last:
                break
            last = z
            score += np.sum(w * (z * d - r) ** 2)
        else:
            best = min(score, best)
    return best


class MonotoneTests(unittest.TestCase):
    def test_exact(self):
        rng = np.random.default_rng(1182)
        for _ in range(32):
            x = rng.integers(0, 7, 10)
            start, end, y, w = rng.random((4, 10))
            end[::4] = start[::4]
            w[::3] = 0.0
            w /= w.sum()
            for h in (x, -x):
                ref = brute(h, start, end, y, w)
                row = study.solve(h, start, end, y, w)
                self.assertAlmostEqual(row["error"], ref, places=12)
                self.assertLessEqual(row["lower"], ref)
                self.assertLess(ref - row["lower"], 1e-10)

    def test_constant(self):
        x = np.array([0.0, 0.0, 1.0, 1.0])
        r = study.solve(x, x, x, 1 - x, np.full(4, 0.25))
        self.assertEqual(r["error"], 1.0)
        self.assertEqual(r["gap"], 0.0)
