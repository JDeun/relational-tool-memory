"""Bounds, stationary points, clipping and conflicting scalar objectives."""

import unittest

import numpy as np
import rtm_carry_online_current_scalar_score as score

trial = score.trial


def case(q, d, y):
    return np.array(q), np.array(d), np.array(y), np.ones(len(q)) / len(q)


class Scalar(unittest.TestCase):
    def test_optimum(self):
        z = case([0.4, 0.4], [0.4, 0.4], [0.0, 1.0])
        a, v = trial.optimum(z)
        self.assertAlmostEqual(a, 0.25)
        self.assertAlmostEqual(v, -0.01)
        frozen = case([0.5], [0.1], [0.5])
        self.assertEqual(trial.optimum(frozen), (0.0, 0.0))

    def test_clipping(self):
        z = case([0.8, 0.11, 0.45], [0.6, -0.2, 0.4], [1.0, 0.0, 0.0])
        points = trial.knots(z)
        np.testing.assert_allclose(points, [-1.0, 0.0, 1 / 3, 0.55, 1.0])
        q, d, y, w = z
        for a in np.linspace(-1, 1, 51):
            direct = w @ ((np.clip(q + a * d, 0.0, 1.0) - y) ** 2 - (q - y) ** 2)
            self.assertAlmostEqual(trial.value(z, a), direct)
        self.assertTrue(score.joint(z, z)["joint"] or trial.optimum(z)[1] == 0)

    def test_conflict(self):
        z = case([0.5], [0.2], [1.0])
        bad = case([0.5], [0.2], [0.0])
        out = score.joint(z, bad)
        self.assertEqual(out["jointIntervals"], [])
        self.assertFalse(out["joint"])
        self.assertEqual(out["maxMinGain"], 0.0)
        good = case([0.5], [0.1], [1.0])
        self.assertTrue(score.joint(z, good)["joint"])
        self.assertAlmostEqual(score.joint(z, good)["maxMinGain"], 0.09)
