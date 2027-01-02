"""Small exact examples of conditional source rechecks."""

import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_brambling as b


class Recheck(unittest.TestCase):
    def test_reversed_signal_channel(self):
        self.assertEqual(b.bounds(15), (12, 16))
        self.assertEqual(b.channel(0, 0, 15, 12), (0, 48))
        self.assertEqual(b.channel(1, 0, 15, 12), (12, 4))
        self.assertEqual(b.channel(0, 1, 15, 16), (0, 16))
        self.assertEqual(b.channel(1, 1, 15, 16), (44, 4))
        with self.assertRaises(ValueError):
            b.channel(1, 0, 15, 11)

    def test_b_observed_without_purchase(self):
        row = b.evaluate(4, 2, 4, 0)
        self.assertEqual(row["skipRule"], (0, 0, 1))
        self.assertEqual(row["fixedRule"], (0, 0, 0, 0, 1, 1))
        self.assertEqual(row["skip"], Q(7, 12))
        self.assertEqual(row["fixed"], Q(7, 12) - Q(1, 64))
        self.assertEqual(row["robust"], row["fixed"])
        self.assertFalse(row["robustBuy"])

    def test_harm_avoided_by_skipping(self):
        # q=3/4 becomes 1/2 after Z=0. Only b=1 could benefit. At the
        # adverse corner the recheck gets this case right 1/4 of the time.
        row = b.evaluate(6, 0, 6, 0)
        self.assertEqual(row["skip"], Q(3, 4))
        self.assertEqual(row["fixedRule"], (0, 0, 0, 0, 0, 1))
        self.assertEqual(row["robustRule"], (0,) * 6)
        self.assertEqual(row["fixed"], Q(2, 3) - Q(1, 64))
        self.assertEqual(row["forcedGain"], Q(1, 12))
        self.assertEqual(row["optionalGain"], 0)
        self.assertFalse(row["fixedBuy"] or row["robustBuy"])

    def test_informative_even_at_worst_corner(self):
        row = b.evaluate(6, 0, 1, 0)
        self.assertEqual(len(row["corners"]), 4)
        self.assertEqual(row["expected"], Q(43, 48) - Q(1, 64))
        self.assertEqual(row["fixed"], Q(31, 36) - Q(1, 64))
        self.assertTrue(row["fixedBuy"] and row["robustBuy"])
        self.assertEqual(row["forcedGain"], 0)
        self.assertEqual(len(set(b.RULES)), 64)

    def test_response_order_above_half_noise(self):
        row = b.evaluate(2, 0, 15, 1)
        self.assertEqual(row["fixedRule"], (0, 0, 0, 0, 1, 0))
        self.assertEqual(row["fixed"], Q(31, 36) - Q(1, 64))
        self.assertTrue(row["robustBuy"])


if __name__ == "__main__":
    unittest.main()
