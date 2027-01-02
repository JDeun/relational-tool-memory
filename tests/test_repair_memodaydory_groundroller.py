"""Hand checks for within-event crossings and neutral-event interleavings."""

import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_groundroller as g


class TestGroundroller(unittest.TestCase):
    def test_persistent_truth(self):
        words, d = g.law(2)
        self.assertEqual(Q(words[1, 1], d), Q(337, 1024))
        self.assertEqual(Q(words[1, -1], d), Q(175, 1024))

    def test_first_hit_not_endpoint(self):
        target = Q(5, 4)
        self.assertEqual(g.first_only(2, target), Q(1, 2))
        self.assertEqual(g.naive(1, 2, target), Q(1, 2))
        self.assertEqual(g.averaged(1, 2, target), Q(337, 1024))

    def test_neutral_interleavings(self):
        yes = Q(337, 1024)
        neutral = Q(350, 1024)
        self.assertEqual(g.averaged(2, 2, Q(5, 4)), yes + neutral * yes)

    def test_single_report(self):
        for f in (g.naive, g.averaged):
            self.assertEqual(f(2, 1, Q(3, 2)), Q(1, 4))
