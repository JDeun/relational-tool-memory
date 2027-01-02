import unittest

import numpy as np
from rtm_switch_bound import lower_bound, paired


class BoundTest(unittest.TestCase):
    def test_exact_factorization(self):
        h = np.array([[s // 2, s % 2, g] for g in range(4) for s in range(4)], float)
        for kind in ("same", "cross"):
            for a in (0, 1):
                info = lower_bound(paired(h, kind, a), np.eye(3)[a])
                for k in ("anti", "pair", "shared", "training_rank1"):
                    self.assertAlmostEqual(info[k], 0)

    def test_shift(self):
        # Both targets are simply shifted. Antisymmetric updates cannot help.
        h = np.array([[[0.0, 0]], [[1.0, 0]], [[0.0, 1]], [[1.0, 1]]])
        info = lower_bound(h, np.array([0.0, 1.0]))
        self.assertEqual(info["anti"], 1.0)
        self.assertAlmostEqual(info["shared"], 1.0)

    def test_impossible_length(self):
        h = np.array([[[-1.0, 0]], [[1.0, 0]], [[-2.0, 0]], [[2.0, 0]]])
        info = lower_bound(h, np.array([0.0, 1.0]))
        self.assertAlmostEqual(info["anti"], 0)
        self.assertAlmostEqual(info["pair"], 1)
        self.assertAlmostEqual(info["shared"], 1)

    def test_optimum_reflection(self):
        rng = np.random.default_rng(512109904)
        for _ in range(10):
            x, y, a, b = rng.normal(size=(4, 1, 4))
            delta = y - x
            target = (b - a) * (np.linalg.norm(delta) / np.linalg.norm(b - a))
            v = (delta - target) / np.linalg.norm(delta - target)
            r = lower_bound((x, y, a, b), v[0])
            self.assertAlmostEqual(r["pair"], r["training_rank1"])
            self.assertAlmostEqual(r["pair"], r["shared"])
