"""Synthetic probability, budget and decision checks for the shared role intervention."""

import unittest

import numpy as np
import rtm_patch_score as s
import rtm_patch_weights as alt


class PatchTests(unittest.TestCase):
    def test_odds(self):
        z, a = s.plan.feed.update(np.array([-1.0, 0.0, 1.0]))
        np.testing.assert_allclose(a[:, 1], [-0.8, 0.8])
        np.testing.assert_allclose(a[0], -a[1, ::-1])
        np.testing.assert_allclose((1 + a[1]) / (1 - a[1]), 9 * (1 + z) / (1 - z))
        with self.assertRaises(ValueError):
            s.plan.feed.update(np.array([1.1]))

    def test_independent_cases(self):
        for scenario in (*s.CASES, (0.31, 0.9, True), (0.71, 0.0, False)):
            w = s.weights(*scenario)
            np.testing.assert_allclose(w, alt.weights(*scenario), atol=1e-14, rtol=0)
            np.testing.assert_allclose(w.sum((0, 3)), 1)

    def test_budget(self):
        mass = np.stack([s.weights(*c) for c in s.CASES])
        y = np.full((2, 9, 2, 2, 4, 96, 4, 4), 2, dtype=int)
        c, r = s.cost(y, mass)
        np.testing.assert_allclose(c[:, 0], 2 + 0.0675)
        np.testing.assert_allclose(c[:, 4], 2 * 7 / 8 + 0.0675)
        np.testing.assert_allclose(r[:, 4, ..., 0], 0.125)
        np.testing.assert_allclose(r[:, 8, ..., 2], 0.875)
        y.fill(0)
        c, r = s.cost(y, mass)
        np.testing.assert_allclose(c, 0.0675)

    def test_decision_gate(self):
        costs = np.ones((2, 9, 7, 48)) * 0.5
        rates = np.zeros((*costs.shape, 4))
        costs[:, 0] = 0.4
        costs[:, 2, 0] = 0.45
        self.assertTrue(s.judge(costs, rates)["keep"].all())
        self.assertTrue(s.judge(costs, rates)["prior"].all())
        costs[1, 0, 4] = 0.7
        rates[0, 2, 0, :, 2] = 0.02
        out = s.judge(costs, rates)
        np.testing.assert_array_equal(out["prior"], [False, True])
        np.testing.assert_array_equal(out["keep"], [True, False])
