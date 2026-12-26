"""MIMOSA hand calculations on one prefix and synthetic payoff lines."""

import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_mimosa as m


class SmallBook:
    mass = 1

    def raw(self, p):
        up = (128, 0, 0, 127)
        down = (0, 0, 0, -1)
        return up + down if p >= Q(1, 2) else down + up


class MimosaTests(unittest.TestCase):
    def test_drop_prefix(self):
        a = [(0, 0)] * 32
        a[7] = (1, 0)
        a[23] = (0, 2)
        b = [(3, 0)] * 32
        self.assertEqual(m._collapse((a, b), (2, 1), 2)[7], (8, 4))

    def test_observable_tie(self):
        r = m._different([(3, 3)], [(1, 5)], (0,))
        self.assertEqual(r["count"], 1)
        self.assertEqual(r["mass"], 1)
        self.assertEqual(r["tv"], 0)
        self.assertEqual(r["mean_abs_U"], Q(1, 3))

    def test_assumed_winner(self):
        self.assertEqual(m._value(SmallBook(), (1, 4), (3, 2)), (251, 256, 2))

    def test_first_probe_tie(self):
        a = [(2, 2), (2, 0), (0, 2), (0, 2), (2, 0)]
        self.assertEqual(m._policy(SmallBook(), a, 1), ["7"])

    def test_price(self):
        a = [(2, 2), (2, 0), (0, 2), (0, 2), (2, 0)]
        r = m._evaluate(SmallBook(), a, a, ["8"], 256)
        self.assertEqual(r["net"], Q(127, 128) - Q(1, 128 * 256))
        self.assertEqual(r["F"], 1)
