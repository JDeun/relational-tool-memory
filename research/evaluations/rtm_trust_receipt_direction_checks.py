"""Check analytic direction and optimal scale against a direct sweep."""

import unittest

import numpy as np
import rtm_trust_receipt_direction as test


class DirectionTests(unittest.TestCase):
    def test_boundaries(self):
        self.assertTrue(test.line(0.3, 0.3, 0.0)["noPositive"])
        self.assertTrue(test.line(0.1, 0.4, 0.2)["noPositive"])
        self.assertEqual(test.line(0.4, 0.1, 0.1)["bestStrength"], 1.0)
        self.assertAlmostEqual(test.line(0.3, 0.3, 0.2)["bestStrength"], 0.5)

    def test_paired_brier(self):
        rng = np.random.default_rng(181301)
        y = rng.integers(2, size=(64, 7))
        p = rng.uniform(size=(len(test.score.NAMES), 2, 64, 7))
        costs = {
            k: ((v - y) ** 2).mean((1, 2))
            for k, v in zip(test.score.NAMES, p, strict=True)
        }
        for e in test.score.tool.RATES:

            def risk(a, e=e):
                return test.score.source.loss(a, y, e).mean()

            for path, info in test.block(p, costs, e).items():
                a, b = [p[test.score.NAMES.index(test.KEYS[k])] for k in path]
                for t in (0, 0.01, 0.2, 0.5, 1.0, info["bestStrength"]):
                    self.assertAlmostEqual(
                        risk(a) - risk(a + t * (b - a)),
                        t * (info["linear"] - t * info["quadratic"]),
                    )
                low = min(risk(a + t * (b - a)) for t in np.linspace(0, 1, 201))
                self.assertLessEqual(risk(a) - low, info["upper"] + 1e-12)
