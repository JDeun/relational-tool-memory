"""Check R1968 against exhaustive enumeration and a tie-only optimum."""

import itertools
import unittest

import numpy as np
import rtm_carry_delivery_scale_sweep as study


class SweepTests(unittest.TestCase):
    def test_tie_only(self):
        b = np.array([[-1.0], [1.0]])
        u = np.array([[1.0], [-1.0]])
        g = np.array([[1.0, 0.0], [1.0, 0.0]])
        _, _, t, right, gain, count = study.sweep(b, u, g, np.full(2, 0.5))
        self.assertEqual(t, np.arctanh(0.5))
        self.assertEqual((right, gain, count), (False, 0.5, 3))

    def test_zero_and_extremes(self):
        b = np.array([[0.0, -2.0, 2.0]])
        u = np.array([[-1.0, 3.0, -4.0]])
        g = np.array([[0.0, 10.0, 1.0, 100.0]])
        initial, one, t, right, gain, count = study.sweep(b, u, g, np.ones(1))
        self.assertEqual(
            (initial.item(), one.item(), t, right, gain, count),
            (0, 2, 0.0, True, 1.0, 2),
        )

    def test_exhaustive(self):
        rng = np.random.default_rng(196801)
        for _ in range(16):
            b = rng.integers(-4, 5, (8, 4)) * 0.5
            u = rng.integers(-2, 3, (8, 4)).astype(float)
            g = rng.normal(size=(8, 5))
            w = rng.dirichlet(np.ones(8))
            _, _, _, _, gain, _ = study.sweep(b, u, g, w)
            # Independent exact action sets at a transition or in an open cell.
            cuts = {0.0}
            for v, s in zip(b.ravel(), u.ravel(), strict=True):
                if s and abs(v) < 2:
                    cuts.add(max(0.0, -np.arctanh(v / 2) / s))
            points = sorted(cuts)
            points.extend([(a + c) / 2 for a, c in itertools.pairwise(points)])
            points.append(max(points) + 1)
            rewards = []
            for t in points:
                threshold = np.arctanh(np.clip(-b / 2, -0.9999, 0.9999))
                hit = (b >= 2) | ((abs(b) < 2) & (t * u >= threshold))
                r = np.column_stack([hit, np.ones(8, bool)]).argmax(1)
                rewards.append(g[np.arange(8), r] @ w)
            self.assertAlmostEqual(gain, max(rewards) - rewards[0])
