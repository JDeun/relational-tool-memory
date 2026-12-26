import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_deneb as x


class DenebTest(unittest.TestCase):
    def test_polarity_shared(self):
        # At zero noise a fixed fair polarity yields only 0 or 2 errors.
        self.assertEqual(x.forced(Q(0), 0, Q(1, 2)), (Q(1, 4), 0, Q(1, 4)) * 2)
        self.assertEqual(x.forced(Q(0), 1, Q(1, 2)), (Q(1, 2), 0, 0) * 2)
        self.assertEqual(x.forced(Q(0), -1, Q(1, 2)), (0, 0, Q(1, 2)) * 2)
        with self.assertRaises(ValueError):
            x.forced(Q(0), 0, Q(1, 3))

    def test_natural_mixture(self):
        natural, outer, center = x.experiments(Q(1, 8), Q(2, 3), 1)
        self.assertEqual(sum(outer[3:]), Q(25, 32))
        self.assertEqual(sum(center[3:]), Q(1, 2))
        self.assertEqual(natural[1] + natural[4], Q(7, 32))

    def test_linear_scores(self):
        # With perfect stable signs a single Z observation solves both tasks.
        for kind in x.KINDS:
            self.assertEqual(x.value(x.forms(kind), (1, 1, 1, 1, 1)), 127)
            self.assertEqual(x.value(x.forms(kind), (0, 0, 0, 0, 0)), 0)

    def test_cost_and_ties(self):
        out = x.aggregate([(1, 3, [3, 4, 3]), (2, 6, [8, 6, 8])], 3, 8)
        self.assertEqual(
            out["choice"], {"natural": Q(2, 3), "edge": Q(1, 3), "center": 0}
        )
        self.assertEqual(out["tie"], Q(2, 3))
        self.assertEqual(out["adaptive_minus_best"], Q(1, 24))
        self.assertEqual(out["pair_break_even"], Q(1, 8))
        with self.assertRaises(ArithmeticError):
            x.aggregate([(1, 1, [0, 1, 1])], 1, 8)
