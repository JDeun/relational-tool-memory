"""Hand checks on one or two ballots."""

import unittest
from fractions import Fraction as F

import rtm_repair_memodaydory_oystercatcher as o


class OystercatcherTests(unittest.TestCase):
    def test_shared_factor(self):
        law = o.joint((4, 4), (1, 1))
        self.assertEqual(law[1, 1], 5 * 5 + 3 * 3)
        self.assertEqual(law[0, 1], 30)

    def test_bad_rank_or(self):
        result = o.compare(o.joint((7, 1), (0, 0)), 1, (1, 7))
        self.assertEqual(result["initial"]["mean_reads"], F(15, 8))
        self.assertEqual(result["posterior"]["mean_reads"], F(9, 8))
        self.assertEqual(result["optimal"]["mean_reads"], F(9, 8))

    def test_unlikely_vote_first_for_and(self):
        result = o.compare(o.joint((7, 1), (0, 0)), 2, (7, 1))
        self.assertEqual(result["optimal"]["first"], 1)
        self.assertEqual(result["initial"]["mean_reads"], F(9, 8))

    def test_even_impossible_ballots(self):
        result = o.compare(o.joint((8, 0), (0, 0)), 1, (8, 0))
        self.assertEqual(result["optimal"]["mean_reads"], 1)
        self.assertEqual(result["optimal"]["mismatches"], 0)
