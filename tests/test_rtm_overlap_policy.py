import unittest
from itertools import product

import numpy as np

from research.evaluations.rtm_overlap_policy import Plan


def _catalog():
    return [
        {
            "hits": [int(s == a) for s in pair for a in range(7)],
            "labels": [int(1 <= s <= 4) for s in pair],
        }
        for pair in product(range(8), repeat=2)
    ]


class OverlapPolicyTests(unittest.TestCase):
    def setUp(self):
        self.plan = Plan(_catalog())

    def test_uniform_tie_order_and_bit_order(self):
        mass = np.ones((4, 64))
        np.testing.assert_array_equal(self.plan.first(mass), [0] * 4)
        a, b = self.plan.first(mass, fixed=True)
        np.testing.assert_array_equal(a, [0] * 4)
        np.testing.assert_array_equal(b, [7] * 4)
        replies = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
        actions = np.tile([1, 8], (4, 1))
        np.testing.assert_array_equal(
            self.plan.predict(mass, actions, replies), [0, 1, 2, 3]
        )
        np.testing.assert_array_equal(
            self.plan.predict(mass, actions[:, :1], replies[:, :1]), [0, 0, 2, 2]
        )

    def test_adaptive_choice_can_beat_every_fixed_pair(self):
        # Probe 3 separates two pairs. Only one of probes 0 and 1 can
        # distinguish the members within each pair. Any fixed pair gets 3/4.
        catalog = [
            {
                "hits": [int(i == 1), int(i == 3), 0, int(i >= 2)] + [0] * 10,
                "labels": [i // 2, i % 2],
            }
            for i in range(4)
        ] * 16
        plan = Plan(catalog)
        mass = np.ones((2, 64))
        first = plan.first(mass)
        np.testing.assert_array_equal(first, [3, 3])
        second = plan.second(mass, first, np.array([0, 1]))
        np.testing.assert_array_equal(second, [0, 1])
        a, b = plan.first(mass, fixed=True)
        np.testing.assert_array_equal(a, [0, 0])
        np.testing.assert_array_equal(b, [1, 1])

    def test_replan_masks_incompatible_mass_and_forbids_repeats(self):
        mass = np.zeros((2, 64))
        mass[:, 8] = 1000
        mass[0, [0, 2]] = 1
        mass[1, 0] = 1
        actions = np.array([0, 0])
        replies = np.array([1, 1])
        for arr in (mass, actions, replies):
            arr.flags.writeable = False
        np.testing.assert_array_equal(self.plan.second(mass, actions, replies), [7, 1])
        np.testing.assert_array_equal(
            self.plan.predict(mass, actions[:, None], replies[:, None]), [0, 0]
        )

    def test_joint_mode_sums_worlds_before_maximizing(self):
        mass = np.zeros((1, 64))
        # Code 0 has mass 6, codes 1 and 2 have mass 7 and 5.
        # The heaviest world votes 0 and the two marginal modes vote 0.
        mass[0, [0, 1, 2, 8]] = [6, 3, 4, 5]
        np.testing.assert_array_equal(self.plan.predict(mass, [[6]], [[0]]), [1])

    def test_impossible_and_malformed_histories(self):
        mass = np.ones((1, 64))
        for actions, replies in (
            ([[1, 2]], [[1, 1]]),
            ([[1, 1]], [[0, 0]]),
            ([[14]], [[1]]),
            ([[-1]], [[1]]),
            ([[0]], [[2]]),
            ([[0]], [[0.0]]),
            ([0], [0]),
            ([[0]], [[0, 1]]),
        ):
            with self.assertRaises(ValueError):
                self.plan.predict(mass, actions, replies)
        mass[:, :8] = 0
        with self.assertRaises(ValueError):
            self.plan.second(mass, [0], [1])
        with self.assertRaises(ValueError):
            self.plan.predict(mass, [[0]], [[1]])
        with self.assertRaises(ValueError):
            self.plan.second(mass, [[0]], [[0]])

    def test_invalid_mass(self):
        for bad in (0.0, -1.0, np.nan, np.inf):
            with self.assertRaises(ValueError):
                self.plan.first(np.full((1, 64), bad))
        with self.assertRaises(ValueError):
            self.plan.first(np.ones((1, 63)))
