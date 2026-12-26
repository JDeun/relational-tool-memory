import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_driftwood as w


class DriftwoodTest(unittest.TestCase):
    def test_polarity(self):
        self.assertEqual(
            [w.plus(Q(1, 8), s) for s in w.SIGMA], [Q(1, 8), Q(1, 2), Q(7, 8)]
        )

    def test_tie(self):
        # A branch-specific gain of exactly the fee must not trigger a probe.
        low, high = (Q(0),) * 4, (Q(0),) * 3 + (2 * w.COST,)
        t = {1: {"a": high, "b": low}, -1: {"a": low, "b": high}}
        plan = w.choose([t])
        self.assertEqual(plan["mandatory_minus_without"], 0)
        self.assertEqual(plan["mandatory"], ("a", "b"))
        self.assertEqual(plan["selective"], ("a",))

    def test_two_costs(self):
        row = (Q(1), Q(1), Q(1), 1 - w.COST)
        t = {1: {"a": row}, -1: {"b": row}}
        self.assertEqual(w.evaluate(("a", "b"), t)["net"], Q(63, 64))

    def test_no_signal(self):
        self.assertEqual(w.closed(Q(1, 2), Q(2, 3), "F"), Q(31, 64))
        self.assertEqual(w.closed(Q(1, 2), Q(2, 3), "joint"), Q(47, 128))
