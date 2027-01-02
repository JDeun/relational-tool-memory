import unittest
from itertools import product

import numpy as np
import rtm_carry_online_budget_confirmation_bound as f


class TestBound(unittest.TestCase):
    def test_vertices_and_interior(self):
        rng = np.random.default_rng(5485)
        x = rng.uniform(-0.5, 0.5, size=(30, 3))
        r = np.column_stack([rng.random(30), x, rng.random(30) / 30])
        q = f.Bound(r)
        for lo, hi in [
            (f.model.LOW, f.model.HIGH),
            (np.array([1.0, -0.25, 0.125]), np.array([1.5, 1.0, 1.5])),
        ]:
            cap = q.box(lo, hi)
            for v in product([0.0, 0.25, 0.5, 0.75, 1.0], repeat=3):
                t = lo + (hi - lo) * v
                raw, clipped = f.direct(r, t)
                self.assertAlmostEqual(raw, q.raw(t), places=13)
                self.assertAlmostEqual(clipped, q.raw(t) + q.improvement(t), places=13)
                self.assertLessEqual(clipped, cap + 1e-13)

    def test_corner_clip(self):
        r = np.column_stack([np.full(3, 0.25), -np.eye(3), np.ones(3) / 3])
        b = f.Bound(r)
        self.assertAlmostEqual(b.improvement(np.ones(3)), 0.75**2)
        self.assertAlmostEqual(
            b.improvement(np.array([0.0, -2.0, -2.0])), 2 * (2.25**2 - 1) / 3
        )
        result = f.search(r, 0.0625, 7)
        self.assertEqual(result["verdict"], "open")
        self.assertEqual(len(result["leaves"]), 8)
        self.assertAlmostEqual(result["lower"] + f.PAD, 0.0625)

    def test_reject_negative(self):
        with self.assertRaises(ValueError):
            f.Bound(-np.ones((4, 5)))
