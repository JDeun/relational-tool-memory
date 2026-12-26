import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_bean as b


class TestPlanes(unittest.TestCase):
    def test_multiplier(self):
        self.assertEqual(b.exact(Q(1, 2), Q(2, 3), [(2, 2, -3)]), [0, 6])

    def test_stop(self):
        q = b.r.QUESTIONS[0]
        out = b.pay(q, (0, (0,)))
        self.assertEqual(out, (256 * 11 * 10 * 6, 0, 0))

    def test_useless(self):
        q = b.r.QUESTIONS[0]
        call = b.pay(q, (2, (0, 0)))
        self.assertEqual(call[1:], (0, 0))
        self.assertLess(call[0], b.pay(q, (0, (0,)))[0])
