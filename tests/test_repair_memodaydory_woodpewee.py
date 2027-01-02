"""Hand fixtures for event-wise copying and equal-prior classification."""

import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_woodpewee as w


class TestWoodpewee(unittest.TestCase):
    def test_one_flag_per_event(self):
        # At C=0, a mixed triple requires the independent half of the mixture.
        self.assertEqual(w.conditional((1, -1, -1), 0, Q(1, 2)), Q(1, 16))
        self.assertEqual(w.conditional((1, 1, 1), 0, Q(1, 2)), Q(5, 16))

    def test_separate_last_sign(self):
        self.assertEqual(w.conditional((1, 1, -1), 1, Q(1)), Q(0))
        self.assertEqual(w.conditional((1, 1, -1), 1, Q(1), True), Q(3, 16))
        self.assertEqual(
            w.law(2, Q(0), Q(1), True), dict.fromkeys(("++", "+-", "-+", "--"), Q(1, 4))
        )

    def test_equal_priors(self):
        a = {"+": Q(3, 4), "-": Q(1, 4)}
        b = {"+": Q(1, 4), "-": Q(3, 4)}
        result = w.compare(a, b)
        self.assertEqual(result["tv"], Q(1, 2))
        self.assertEqual(result["optimal"], Q(3, 4))
