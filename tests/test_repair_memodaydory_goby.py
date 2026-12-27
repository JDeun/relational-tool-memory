import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_goby as g


class ValueOfChecking(unittest.TestCase):
    def test_tie(self):
        self.assertEqual(g.prefer(g.EMPTY, g.Value(g.COST, Q(1))), 0)

    def test_missing_is_neutral(self):
        state = (Q(0), Q(0), Q(1), Q(0))
        self.assertEqual(
            g.branches(state, 0), ((Q(1), Q(1), (0, 0, Q(2, 3), Q(1, 3))),)
        )

    def test_uninformative_reward(self):
        state = (Q(1), Q(0), Q(0), Q(0))
        self.assertEqual(g.plan(state, 1, "always")[1], g.Value(Q(1), Q(1)))
        self.assertEqual(g.plan(state, 1, "myopic")[0], 0)

    def test_normalization(self):
        state = (Q(1, 5), Q(2, 5), Q(1, 10), Q(3, 10))
        rows = g.branches(state, 1)
        self.assertEqual(sum(w for w, _, _ in rows), 1)
        for _, _, after in rows:
            self.assertEqual(sum(after), 1)

    def test_bad_schedule(self):
        with self.assertRaises(ValueError):
            g.plan(g.P, 3, (0, 1))
        with self.assertRaises(ValueError):
            g.plan(g.P, 0, "always")

    def test_synthetic_single_path(self):
        weighted = [((1, -1), Q(1))]
        self.assertEqual(g.expand(weighted, 2, "optimal"), (0, g.Value(Q(2), Q(0))))
        self.assertEqual(g.expand(weighted, 2, (1, 0)), (1, g.Value(Q(2), Q(1))))

    def test_fixed_cost(self):
        state = (Q(1, 3), Q(0), Q(1, 3), Q(1, 3))
        v = g.plan(state, 3, (0, 1, 1))[1]
        self.assertEqual(v.checks, 2)
        self.assertEqual(v.hits - v.net, 2 * g.COST)
