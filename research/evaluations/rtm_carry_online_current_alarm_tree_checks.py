"""R2348–2351. Exhaustive histories and the cost of tying identical observations."""

import itertools
import unittest

import numpy as np
import rtm_carry_online_current_alarm_tree as tree


class Tree(unittest.TestCase):
    def test_tie_before_signal(self):
        c = np.array([[0.0, 1.0, 1.0, 1.0], [1.0, 0.0, 1.0, 1.0]])[..., None]
        yes = np.ones((2, 3), bool)
        p = np.array([0.25, 0.75])
        for flips, expected in [(np.array([0, 2]), 0.25), (np.array([0, 1]), 0)]:
            v, _ = tree.solve(c, flips, yes, yes, p)
            self.assertEqual(v[0], expected)

    def test_eight_prefixes(self):
        flips = np.arange(8)
        rng = np.random.default_rng(234901)
        cost = rng.random((8, 4, 3))
        yes = np.ones((8, 3), bool)
        w = np.ones(8) / 8
        v, count = tree.solve(cost, flips, yes, yes, w)
        self.assertEqual(count, 676)
        # Independently enumerate all binary labels on the 14 internal nodes.
        plans = np.array(list(itertools.product((0, 1), repeat=14)), bool)
        act = np.stack(
            [plans[:, flips % 2], plans[:, 2 + flips % 4], plans[:, 6 + flips]], axis=-1
        )
        j = np.where(act.any(-1), act.argmax(-1), 3)
        expected = cost[np.arange(8), j].mean(1).min(0)
        np.testing.assert_allclose(v, expected, atol=1e-13, rtol=0)
        self.assertEqual(len(np.unique(j, axis=0)), count)

    def test_origin_and_ties(self):
        v = np.array(
            [[1.0, 2.0, 3.0, 4.0], [-1.0, -2.0, -3.0, -4.0], [0.0, 0.0, 0.0, 0.0]]
        )
        yes, wait = tree.allowed(v, np.array([-0.1, 0.0, 0.0]))
        np.testing.assert_array_equal(yes, [True, True, True])
        np.testing.assert_array_equal(wait, [True, True, False])
