"""Causal gating, boundary and recovery checks for evidence deferral."""

import unittest

import numpy as np
import rtm_trust_defer as study


class Deferral(unittest.TestCase):
    def test_thresholds(self):
        r = np.array([0.5, 20 / 21, 0.8, 0.5, 0.99, 0.49])
        np.testing.assert_array_equal(study.decide(r, "strict"), [0, 1, 0, 0, 1, 0])
        np.testing.assert_array_equal(study.decide(r, "hysteresis"), [0, 1, 1, 0, 1, 0])
        np.testing.assert_allclose(
            study.decide(r, "smooth"), [0, 19 / 21, 0.6, 0, 0.98, 0]
        )
        _, stats = study.apply(np.full((6, 4), 0.8), np.arange(6), "hysteresis", r)
        self.assertEqual(
            stats,
            {"fraction": 0.5, "mean": 0.5, "first": 2, "exits": 2, "reentries": 1},
        )

    def test_current_data_excluded(self):
        rng = np.random.default_rng(128301)
        order = rng.permutation(64)
        q = rng.uniform(0.83, 0.98, (64, 6))
        edited = q.copy()
        edited[order[20], 2:] = 0.01
        edited[order[21:]] = 0.3
        r = [study.previous.calculate(v, order, "learn")[1][:, 0] for v in (q, edited)]
        np.testing.assert_array_equal(r[0][:21], r[1][:21])
        for mode in study.MODES:
            x, y = [
                study.apply(v, order, mode, p)[0]
                for v, p in zip((q, edited), r, strict=True)
            ]
            np.testing.assert_array_equal(x[order[:20]], y[order[:20]])
            np.testing.assert_array_equal(x[order[20], :2], y[order[20], :2])
            self.assertGreater(np.abs(x - q).max(), 0.01)

    def test_indifference(self):
        q = np.full((256, 2), 0.5)
        for mode in study.MODES:
            v, events = study.apply(q, np.arange(256), mode, q[:, 0])
            np.testing.assert_array_equal(v, q)
            self.assertIsNone(events["first"])
            self.assertEqual(events["fraction"], 0)
