import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_ibisbill as p


class IbisbillTest(unittest.TestCase):
    def test_ties(self):
        self.assertEqual(p.sign(Q(0)), -1)
        self.assertEqual(p.moment_rule(Q(1, 7), Q(1, 7)).signs, (-1, 1))
        stop = p.moment_rule(Q(1, 9))
        check = p.moment_rule(Q(1, 9), Q(1, 9) + Q(1, 32))
        self.assertEqual(stop.utility, check.utility)
        self.assertEqual(p.choose([stop, check]), 0)

    def test_unregistered_inputs(self):
        point = (Q(2, 7), Q(3, 10), Q(1, 9), Q(1, 11), Q(6, 7))
        m, cross = p.moments(point)
        self.assertEqual(
            p.expanded(point),
            (p.moment_rule(m),) + tuple(p.moment_rule(m, r) for r in cross),
        )

    def test_stop_is_not_enough(self):
        self.assertFalse(p.same_stop([(0, (-1,)), (0, (1,))]))
        self.assertFalse(p.same_stop([(2, (-1, -1))]))
        self.assertTrue(p.same_stop([(0, (1,)), (0, (1,))]))
