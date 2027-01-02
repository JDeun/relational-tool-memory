import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_moray as m


class PaidTransition(unittest.TestCase):
    def test_policies(self):
        self.assertEqual(len({p.code() for p in m.SCHEDULES}), 8)
        self.assertEqual(len(m.FIXED), 4)

    def test_selection_only_after_observation(self):
        plan = m.Schedule("B", 1, -1)
        self.assertEqual(plan.channel(-1), 1)
        self.assertEqual(plan.channel(1), -1)
        self.assertEqual(plan.code(), "B+-")

    def test_fixed_channel(self):
        expected = m.Result(Q(3, 4), Q(3, 4), Q(9, 16))
        self.assertEqual(m.direct(Q(2, 9), m.Schedule("B", 1, 1)), expected)
        self.assertEqual(expected.net, Q(11, 8))

    def test_hidden_wiring(self):
        a = m.Schedule("A", 1, -1)
        b = m.Schedule("B", 1, -1)
        self.assertEqual(m.direct(Q(1, 7), a), m.direct(Q(6, 7), b))

    def test_reset(self):
        plan = m.Schedule("A", 1, -1)
        self.assertEqual(
            m.enumerate_outcomes("B", plan), m.Result(Q(3, 4), Q(3, 4), Q(9, 16))
        )

    def test_latched_reverse(self):
        plan = m.Schedule("B", 1, -1)
        expected = m.Result(Q(3, 4), Q(11, 16), Q(15, 32))
        self.assertEqual(m.enumerate_outcomes("B", plan), expected)
        self.assertEqual(m.direct(Q(0), plan), expected)
