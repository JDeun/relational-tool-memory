"""Exhaustively compare the suffix-sum bound with tied threshold decisions."""

import unittest

import numpy as np
import rtm_notice_reuse as trial


class ReuseChecks(unittest.TestCase):
    def test_search(self):
        rng = np.random.default_rng(81201)
        for _ in range(128):
            r = rng.integers(0, 7, (3, 8)) / 6
            cost = rng.normal(size=r.shape) * (rng.random(r.shape) < 0.5)
            ref = min(0.2 + float(((r > t) * cost).mean()) for t in [-1, *np.unique(r)])
            bound = trial.threshold_bound(r, cost, 0.2, 0.2 + float(cost.mean()))
            self.assertAlmostEqual(bound["best"], ref)
            self.assertEqual(bound["possible"], bound["gain"] >= 0.0005)

    def test_no_changes(self):
        a = np.zeros((1, 8))
        bound = trial.threshold_bound(a, a, 0.1, 0.1)
        self.assertEqual(bound["best"], 0.1)
        self.assertFalse(bound["possible"])


if __name__ == "__main__":
    unittest.main()
