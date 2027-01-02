import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_dotterel as d


class Hand(unittest.TestCase):
    def test_witnesses(self):
        row = d.check(Q(1, 2), Q(1, 4), Q(3, 4))
        self.assertEqual(row["naive"], "follow")
        self.assertEqual(row["maximin"], "skip")
        self.assertEqual(
            [(x["e"], x["f"], x["oracle"]) for x in row["worlds"]],
            [(0, 1, "invert"), (1, Q(2, 3), "follow")],
        )
        self.assertEqual(row["worlds"][0]["utility"]["follow"], -Q(1, 64))
        self.assertEqual(d.summary([row], "naive")["possibleLoss"], 1)
        self.assertEqual(d.summary([row], "maximin")["endpointSkippedGains"], 2)

    def test_degenerate_and_invalid(self):
        self.assertEqual(d.bounds(1, Q(5, 8)), (Q(5, 8),) * 2)
        self.assertEqual(d.witness(1, Q(5, 8), Q(5, 8)), 0)
        with self.assertRaises(ValueError):
            d.bounds(0, Q(1, 2))
        with self.assertRaises(ValueError):
            d.witness(Q(3, 4), Q(7, 8), Q(1, 2))

    def test_threshold_and_inversion(self):
        self.assertEqual(d.policy(Q(1, 4), Q(49, 64), 1), "skip")
        self.assertEqual(d.policy(Q(1, 4), Q(50, 64), 1), "follow")
        self.assertEqual(d.policy(Q(1, 4), 0, Q(15, 64)), "skip")
        self.assertEqual(d.policy(Q(1, 4), 0, Q(14, 64)), "invert")
        self.assertEqual(d.enumerate_rules(Q(1, 4), Q(1, 8))["invert"], Q(55, 64))

    def test_constant(self):
        self.assertEqual(d.enumerate_rules(Q(1, 2), 1, (1, 1))["skip"], 1)
        self.assertEqual(d.enumerate_rules(Q(1, 2), 1, (1, 1))["follow"], Q(31, 64))

    def test_bias(self):
        a, b = d.biased()
        for row in (a, b):
            self.assertEqual((row["h"], row["sampleRate"]), (Q(1, 2), Q(1, 2)))
        self.assertEqual((a["oracle"], b["oracle"]), ("invert", "follow"))
