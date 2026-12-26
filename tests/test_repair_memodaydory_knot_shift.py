"""A fixed mixture crossover and the strict value of a more likely check."""

import unittest
from fractions import Fraction as F

import rtm_repair_memodaydory_knot_shift as shift


class TestShift(unittest.TestCase):
    def test_boundary(self):
        def pair(score):
            return {"cue": {"accuracy": "1/2"}, "key": {"accuracy": score}}

        rows = {
            "1/5": pair("3/4"),
            "4/5": pair("3/4"),
            "1/2": pair("3/8"),
            "mixture": pair("5/8"),
        }
        self.assertEqual(
            shift.crossing(rows, "accuracy")["independentShareAtTie"], "2/3"
        )
        rows["1/2"] = pair("1/2")
        with self.assertRaises(ValueError):
            shift.crossing(rows, "accuracy")

    def test_strict_neutral_action(self):
        gains = [shift.separation(F(i, 9)) for i in range(1, 9)]
        self.assertEqual(max(gains) / min(gains), F(6875, 1292))
        self.assertLess(max(gains), 9 * min(gains))
        self.assertEqual(gains, list(reversed(gains)))
