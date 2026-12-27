"""Hand checks for noisy directional evidence with imperfect correspondence."""

import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_tinamou as t


class TestTinamou(unittest.TestCase):
    def test_channel(self):
        self.assertEqual(t.channel(Q(1, 8), Q(1, 8), Q(0)), Q(25, 32))
        self.assertEqual(t.channel(Q(1, 8), Q(1, 4), Q(1, 2)), Q(19, 32))
        self.assertEqual(t.channel(Q(1, 4), Q(1, 8), Q(1)), Q(1, 2))

    def test_single_informative(self):
        row = t.evaluate(Q(3, 4), 1)
        self.assertEqual(row["direction"], Q(3, 4))
        self.assertEqual(row["single"], Q(7, 8))
        self.assertEqual(row["pair"], Q(49, 64))
        self.assertEqual(row["brier"], Q(3, 16))
        self.assertEqual(row["excess"], Q(1, 1024))

    def test_no_link(self):
        row = t.evaluate(Q(1, 2), 1)
        self.assertEqual(row["posterior_by_positive_count"], [Q(1, 2)] * 2)
        self.assertEqual(row["single"], Q(3, 4))
        self.assertEqual(row["pair"], Q(9, 16))
        self.assertEqual(row["single_excess"], Q(81, 2048))

    def test_two_of_three(self):
        row = t.evaluate(Q(3, 4), 3)
        self.assertEqual(
            row["posterior_by_positive_count"], [Q(1, 28), Q(1, 4), Q(3, 4), Q(27, 28)]
        )
        self.assertEqual(row["direction"], Q(27, 32))
