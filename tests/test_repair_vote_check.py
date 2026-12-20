"""Closed-form synthetic checks against exhaustive inspection policy enumeration."""

import unittest
from fractions import Fraction
from itertools import product

import numpy as np
from rtm_repair_vote_check import _table, _trees, verify


class TestRepairVoteCheck(unittest.TestCase):
    def setUp(self):
        q = np.array([0, 0.1, 0.25, 0.5])
        self.cost = np.empty((2, 4, 5))
        self.cost[..., 0] = 0.5
        self.cost[..., 1] = q + 0.04
        majority_error = 3 * q**2 - 2 * q**3
        self.cost[0, :, 2:4] = (majority_error + 0.12)[:, None]
        self.cost[1, :, 2] = q + 0.12
        self.cost[1, :, 3] = q + 0.08
        # A third independent call changes the result only on disagreement.
        conditional = majority_error + 0.04 * (2 + 2 * q * (1 - q))
        self.cost[0, :, 4] = np.minimum.reduce(
            [self.cost[0, :, 0], q + 0.04, conditional]
        )
        self.cost[1, :, 4] = np.minimum(0.5, q + 0.04)

    def test_every_tree_stops_once_per_report_path(self):
        for depth, size in ((2, 5), (3, 26)):
            trees = list(_trees(depth))
            self.assertEqual(len({frozenset(tree) for tree in trees}), size)
            for tree in trees:
                for reports in product((0, 1), repeat=depth):
                    self.assertEqual(sum(reports[: len(p)] == p for p in tree), 1)

    def test_calibrated_cost_and_inclusive_threshold(self):
        result = verify(self.cost)
        self.assertEqual(result["passed"].dtype, np.bool_)
        np.testing.assert_array_equal(result["passed"], [True, True])
        np.testing.assert_array_equal(
            result["minimum"],
            [[0.04, 0.1152, 0.25125, 0.5], [0.04, 0.14, 0.29, 0.5]],
        )
        rows = [_table(2, q) for q in map(Fraction, ("0", "0.1", "0.25", "0.5"))]
        self.assertEqual(sum(row[1] - row[4] for row in rows) / 4, Fraction(1, 100))
        # A rounding perturbation within the audit tolerance must not change the gate.
        self.cost[1, :, 4] += 1e-14
        self.assertTrue(verify(self.cost)["passed"].all())

    def test_each_policy_is_verified(self):
        for i, j in product(range(2), range(5)):
            with self.subTest(sources=3 - i, policy=j):
                cost = self.cost.copy()
                cost[i, 2, j] += 1e-8
                with self.assertRaises(ValueError):
                    verify(cost)

    def test_copy_still_costs_one_call(self):
        self.cost[1, :, 2] -= 0.04
        with self.assertRaises(ValueError):
            verify(self.cost)

    def test_invalid_table(self):
        with self.assertRaises(ValueError):
            verify(self.cost[:, :3])
        self.cost[0, 0, 1] = np.nan
        with self.assertRaises(ValueError):
            verify(self.cost)
