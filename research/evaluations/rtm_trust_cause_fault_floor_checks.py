"""Confirm normalized state weights and the two orders of attribution."""

import unittest

import numpy as np
import rtm_trust_cause_fault_floor_score as score


class Protection(unittest.TestCase):
    def test_proportional(self):
        rng = np.random.default_rng(1765)
        a = rng.random((128, 4, 2))
        a /= a.sum((-2, -1), keepdims=True)
        z = a * rng.uniform(0.4, 2, (128, 4, 1))
        z /= z.sum((-2, -1), keepdims=True)
        for mode, fn in (("pin", lambda x, y: x), ("floor", max), ("cap", min)):
            v = score.trial.project(a, z, mode)
            for initial, old, new in zip(a, z, v, strict=True):
                goal = fn(initial[2].sum(), old[2].sum())
                self.assertAlmostEqual(new[2].sum(), goal)
                self.assertAlmostEqual(new.sum(), 1)
                other = [0, 1, 3]
                np.testing.assert_allclose(
                    new[other] / (1 - goal), old[other] / old[other].sum()
                )
                np.testing.assert_allclose(new[2] / goal, initial[2] / initial[2].sum())

    def test_endpoints(self):
        a = np.zeros((2, 4, 2))
        a[0, 0, 1] = a[1, 2, 0] = 1
        for mode in score.trial.MODES:
            np.testing.assert_array_equal(score.trial.project(a, a, mode), a)

    def test_split(self):
        v = score.split(0.25, 0.2, 0.1, 0.3, 0.22)
        self.assertAlmostEqual(v["other"], 0.03)
        self.assertAlmostEqual(v["up"], 0.11)
        self.assertAlmostEqual(v["down"], -0.09)
        self.assertAlmostEqual(v["floorVsFree"], 0.1)
        self.assertAlmostEqual(v["free"], 0.05)
