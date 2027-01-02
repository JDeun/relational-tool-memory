import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_takin as t


class TestEnvelope(unittest.TestCase):
    def test_one(self):
        self.assertEqual(t.prob((1,), True, True), Q(85, 128))
        self.assertEqual(t.prob((-1, 1), True, True), 0)
        self.assertEqual(t.prob((1, 1), True, True), Q(85, 128))

    def test_stop(self):
        self.assertEqual(t.oracle(0, 0, Q(1, 5)), (Q(13, 16), Q(13, 16), 0))

    def test_randomization(self):
        a, b = t.Line(Q(3), Q(1), 0), t.Line(Q(0), Q(4), 1)
        value, h = t.lower([a, b])
        self.assertEqual((value, h), (2, Q(1, 2)))
        self.assertEqual(t.mixture([a, b], h, value), [(Q(2, 3), a), (Q(1, 3), b)])

    def test_boundary(self):
        a, b = t.Line(Q(1), Q(0), 0), t.Line(Q(3), Q(5), 1)
        value, h = t.lower([a, b])
        self.assertEqual((value, h), (3, 0))
        self.assertEqual(t.mixture([a, b], h, value), [(1, b)])
