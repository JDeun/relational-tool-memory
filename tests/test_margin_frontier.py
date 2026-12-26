import unittest

import numpy as np
import rtm_carry_online_budget_margin_frontier as trial


class TestMarginFrontier(unittest.TestCase):
    def test_weighted_ties_and_search(self):
        rng = np.random.default_rng(12)
        data = [
            (rng.random(30), rng.integers(-2, 6, (30, 3)), rng.integers(1, 3, (30, 3)))
            for _ in range(4)
        ]
        cuts, s = trial.frontier(data)
        for r, (w, g, c) in enumerate(data):
            for j, t in enumerate(cuts):
                false = np.average(g[:, 0] > t, weights=w)
                good = (
                    sum(
                        np.average((g[:, k] > t) & (c[:, k] == 3 - k), weights=w)
                        for k in [1, 2]
                    )
                    / 2
                )
                np.testing.assert_allclose(s[r, j], [false, good])
        constrained = trial.select(cuts, s)
        for i, t in enumerate(constrained):
            p = i / 1000
            ids = [
                k
                for k in range(len(cuts))
                if np.min(0.01 * s[:, k, 1] - 0.99 * s[:, k, 0]) >= -1e-12
            ]
            ref = max(
                ids,
                key=lambda k: (
                    p * s[:, k, 1].mean() - (1 - p) * s[:, k, 0].mean(),
                    cuts[k],
                ),
            )
            self.assertEqual(t, cuts[ref])

    def test_fresh_vote_does_not_change_threshold(self):
        t = np.arange(161) / 1000
        rate = np.array([[0.01, 0.08]])
        g = np.array([[[0.010, 0.011], [0.09, 0.07]]])
        c = np.array([[[1, 2], [2, 1]]])
        a = trial.apply(t, rate, g, c)
        np.testing.assert_array_equal(a, [[[0, 2], [2, 0]]])
        with self.assertRaises(ValueError):
            trial.apply(t, rate + 1, g, c)

    def test_no_acceptable_changes(self):
        s = np.array([[[0.2, 0.9], [0, 0]]])
        c = np.array([0, np.inf])
        self.assertTrue(np.isinf(trial.select(c, s)).all())
