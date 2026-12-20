"""Check the decision objective independently of the archived target scores."""

import unittest
from fractions import Fraction as F

import numpy as np
import rtm_rounding_objective as obj


class TestObjective(unittest.TestCase):
    def test_mean_variance(self):
        y = np.array([[0, 1, 1], [1, 1, 0], [1, 0, 0]])
        weights = (3, 2, 5)
        v = obj.variance_cost((0, 1, 2), weights, y, obj.pair_distance(y))
        self.assertEqual(v, F(7 * 3 + 5 * 5 + 3 * 7, 30))
        self.assertEqual(obj.variance_cost((0,), weights, y, obj.pair_distance(y)), 0)

    def test_unnecessary_probe_is_skipped(self):
        # Probe distinguishes two settings that give the same target.
        x = np.array([[0], [1]])
        y = np.array([[1], [1]])

        def action(goal):
            return obj.policy(x, y, (1, 1), goal)((0, 1), 1)

        self.assertEqual(action("target"), (0, 0, -1))
        self.assertEqual(action("cause"), (F(2, 50), 2, 0))

    def test_choice_can_depend_on_target(self):
        x = np.array([[0, 0], [1, 0], [1, 1]])
        y = x[:, 1:2]

        def first(goal):
            return obj.policy(x, y, (1, 1, 1), goal)((0, 1, 2), 1)[2]

        self.assertEqual(first("cause"), 0)
        self.assertEqual(first("target"), 1)

    def test_same_evidence_same_future_action(self):
        raw = obj.plan_all()
        for a in range(3):
            for arm in range(2):
                seen = {}
                for row, history in enumerate(raw["history"]):
                    prefix = tuple(history)
                    for j, reply in zip(
                        raw["queries"][a, arm, row],
                        raw["replies"][a, arm, row],
                        strict=True,
                    ):
                        self.assertEqual(seen.setdefault(prefix, j), j)
                        prefix += ((j, reply),)
                    key = prefix + ("pred",)
                    y = tuple(raw["forecast"][a, arm, row])
                    self.assertEqual(seen.setdefault(key, y), y)
