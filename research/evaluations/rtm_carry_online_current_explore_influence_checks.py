"""Examples for R2255 history deletion and exact signed tails."""

import unittest

from rtm_carry_online_current_explore_influence import influence, tails


class InfluenceTests(unittest.TestCase):
    def test_request_denominator(self):
        r = influence([1, 0, 4, 1], [2, 0, -1, 0], True)
        self.assertEqual(r["history"], [0, 2, 3])
        self.assertEqual(r["omitted"], [-0.2, 1, 0.2])
        self.assertEqual(r["mean"], 1 / 6)
        self.assertEqual(r["largestShare"], 2 / 3)
        self.assertEqual(r["flips"], 1)

    def test_zero_mass(self):
        r = influence([3, 2], [0, 0], True)
        self.assertIsNone(r["largestShare"])
        self.assertEqual(r["zeros"], 2)
        self.assertEqual(r["tails"], {"combinations": 1, "lower": 1, "upper": 1})

    def test_inclusive_tails(self):
        self.assertEqual(
            tails([0, 1, -1]), {"combinations": 4, "lower": 0.75, "upper": 0.75}
        )
        self.assertEqual(tails([-1, -1, -1, -1, 0])["lower"], 1 / 16)
        self.assertEqual(tails([1, 1, 1, 1, 0])["upper"], 1 / 16)

    def test_guard(self):
        with self.assertRaises(ValueError):
            tails([1] * 17)
        with self.assertRaises(ValueError):
            influence([1, 0], [1, 0], True)
