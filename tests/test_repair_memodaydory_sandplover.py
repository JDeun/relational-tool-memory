"""Short analytic checks for SANDPLOVER."""

import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_sandplover as m


class TestSandplover(unittest.TestCase):
    def test_reuse_then_switch(self):
        # Correct probability at the next step is 7/8 * 3/4 + 1/8 * 1/4.
        result = m.evaluate(Q(1, 4), Q(1, 4), 2, "first")
        self.assertEqual(
            result,
            {"hits": "25/16", "net": "21/16", "purchases": "1", "rates": ["1", "0"]},
        )

    def test_myopic_tie_versus_future_use(self):
        # A fee of 3/8 exactly cancels one gain, but not two with no drift.
        result = m.compare(Q(0), Q(3, 8), 2)
        self.assertEqual(result["myopic"]["rates"], ["0", "0"])
        self.assertEqual(result["optimal"]["rates"], ["1", "0"])
        self.assertEqual(result["gain"], "3/8")

    def test_three_readings(self):
        # Two readings tie as often as they disagree. Three use a majority.
        result = m.evaluate(Q(0), Q(0), 3, "always")
        self.assertEqual(
            Q(result["hits"]), 2 * Q(7, 8) + Q(7, 8) ** 3 + 3 * Q(7, 8) ** 2 * Q(1, 8)
        )

    def test_conditional_purchase(self):
        # Second test does not help now. After two opposite responses, use
        # a third one. This is better at low cost than stopping after one.
        result = m.compare(Q(0), Q(1, 16), 3)
        self.assertEqual(result["optimal"]["rates"], ["1", "1", "7/32"])
        self.assertEqual(result["myopic"]["rates"], ["1", "0", "0"])
        self.assertEqual(result["gain"], "3/512")
