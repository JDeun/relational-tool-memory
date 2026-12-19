"""Enumerate all deterministic choices for pairs with shared or distinct histories."""

import itertools
import unittest

import numpy as np
import rtm_trust_choice_bound as bound


class FrozenChoiceTests(unittest.TestCase):
    def test_action_constraints(self):
        rng = np.random.default_rng(1217)
        for mask in itertools.product([True, False], repeat=3):
            same = np.array(mask)
            gain = rng.integers(-12, 11, (2, 3, 2)) / 10
            actions = np.concatenate([np.zeros((1, 3, 2)), gain])
            candidates = [
                [(i, j) for i in range(3) for j in range(3) if i == j or not tied]
                for tied in mask
            ]
            best = max(
                sum(
                    actions[i, g, 0] + actions[j, g, 1] for g, (i, j) in enumerate(rule)
                )
                / 6
                for rule in itertools.product(*candidates)
            )
            report = bound.ceiling(gain, same, 0.01)
            self.assertAlmostEqual(best, report["off"])
            self.assertAlmostEqual(best - 0.01, report["vsBest"])
            self.assertAlmostEqual(report["cost"], report["independent"] - best)

    def test_conflict(self):
        values = np.array([[[0.2, -0.3]], [[-0.3, 0.2]]])
        tied = bound.ceiling(values, np.array([True]))
        self.assertEqual(tied["off"], 0)
        self.assertAlmostEqual(tied["independent"], 0.2)
        self.assertAlmostEqual(bound.ceiling(values, np.array([False]))["off"], 0.2)

    def test_single_pair(self):
        d = np.zeros((64, 2))
        d[19] = [0.3, -0.6]
        result = bound.influence(d)
        self.assertEqual(result["worst"], 19)
        self.assertEqual(result["dropWorst"], 0)
        np.testing.assert_allclose(result["jackRange"], [-0.15 / 63, 0], atol=1e-14)
