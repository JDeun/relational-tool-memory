"""Tiny SHROUD hand checks. No registered full comparison or calibration grid."""

import unittest
from fractions import Fraction as F

import rtm_repair_memodaydory_shroud as shroud


class Shroud(unittest.TestCase):
    def test_unrequested_signals(self):
        self.assertEqual(shroud.decision("1"), (1, 0))
        self.assertEqual(shroud.decision("0/10", 0), (0, 1))
        self.assertEqual(shroud.decision("0/10", 1, 0), (1, 2))
        self.assertEqual(shroud.decision("0/10", 1, 1), (0, 2))

    def test_copy_channel(self):
        conditional = shroud.channel(0)
        self.assertEqual(conditional[0, 1], F(3, 128))
        self.assertEqual(conditional[1, 0], F(7, 128))
        self.assertEqual(conditional[0, 0], F(93, 128))
        self.assertEqual(conditional[1, 1], F(25, 128))

    def test_fixed_action(self):
        self.assertEqual(shroud.score("0", F(1, 8)), (F(5, 8), 0))
        self.assertEqual(shroud.score("0/1", F(1, 8)), (F(39, 64), 1))

    def test_integer_tails(self):
        self.assertEqual(shroud.binomial(2, F(1, 3)), ([4, 4, 1], 9))
        self.assertEqual(shroud.binomial(2, F(0)), ([1, 0, 0], 1))
        self.assertEqual(shroud.binomial(2, F(1)), ([0, 0, 1], 1))
        # Both extreme one-event tails equal exactly 1/40. Neither passes.
        self.assertEqual(shroud.switch_limits(1, F(1, 40), F(39, 40)), (2, -1))
        # At n=2 both tails at count 1 are below 1/40.
        self.assertEqual(shroud.switch_limits(2, F(1, 100), F(99, 100)), (1, 1))

    def test_ties(self):
        costly = shroud.Line(F(1, 2), F(0), F(1))
        cheap = shroud.Line(F(1, 2), F(0), F(0))
        lines = {"0/1": costly, "1": cheap, "0": cheap}
        self.assertEqual(shroud.choose(lines), "0")
        self.assertEqual(shroud.choose(lines, F(1, 6)), "0")
