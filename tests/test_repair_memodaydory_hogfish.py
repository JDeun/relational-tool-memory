import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_hogfish as h


class HogfishTest(unittest.TestCase):
    def test_branch_order(self):
        self.assertEqual(h.actions("0/10", 1), ((0, 2), (1, 2), (0, 1), (0, 1)))

    def test_first_signal(self):
        masses = (1, 1, 0, 1)
        left = h.conditional(0, masses, 1, "0/1")
        right = h.conditional(1, masses, 1, "0/1")
        self.assertEqual((left.independent, left.worst), (Q(-1, 9), Q(-1, 3)))
        self.assertEqual((right.independent, right.worst), (Q(2, 9), Q(0)))
        self.assertEqual(left.calls, 1)
        self.assertEqual(sum(left.witness), 1)
        self.assertEqual(sum(right.witness[:2]), 1)

    def test_ties(self):
        rows = [
            h.Decision(name, Q(0), Q(-1), Q(calls), (), 0)
            for name, calls in (("0/1", 1), ("1", 0), ("0", 0))
        ]
        self.assertEqual(h.choose(rows, "worst").rule, "0")
