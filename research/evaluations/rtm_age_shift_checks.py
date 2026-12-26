"""R1141. Piecewise-linear endpoint, crossing and degeneracy tests."""

import unittest

import numpy as np
import rtm_age_shift as test


class Shift(unittest.TestCase):
    def test_interior(self):
        lines = {"a": [-0.001, 0.003], "b": [0.003, -0.001]}
        ref = test.analyze(lines)
        self.assertAlmostEqual(ref["gain"], 0.001)
        self.assertEqual(ref["limiting"], ["a", "b"])
        self.assertEqual(ref["ranges"]["0.0"], [0.25, 0.75])
        self.assertEqual(ref["ranges"]["0.0005"], [0.375, 0.625])

    def test_parallel(self):
        w = test.analyze({"a": [0.0, 0.0], "b": [0.0, 0.0], "c": [1.0, 1.0]})
        self.assertEqual(w["rate"], 0.0)
        self.assertEqual(w["gain"], 0.0)
        self.assertEqual(w["ranges"]["0.0"], [0.0, 1.0])
        self.assertIsNone(w["ranges"]["0.0005"])
        self.assertIsNone(test.intervals({"a": [-2.0, 1.0], "b": [1.0, -2.0]}, 0.0))

    def test_grid(self):
        rng = np.random.default_rng(1141)
        z = np.linspace(0, 1, 4097)
        for _ in range(64):
            x = rng.uniform(-1, 1, (8, 2))
            d = test.analyze(dict(enumerate(x.tolist())))
            grid = (x[:, :1] * (1 - z) + x[:, 1:] * z).min(0).max()
            self.assertGreaterEqual(d["gain"] + 1e-12, grid)
            self.assertLessEqual(d["gain"], grid + 2 / 4096)
            rev = test.analyze(dict(enumerate(x[:, ::-1].tolist())))
            self.assertAlmostEqual(rev["gain"], d["gain"])
            self.assertAlmostEqual(rev["rate"], 1 - d["rate"])
