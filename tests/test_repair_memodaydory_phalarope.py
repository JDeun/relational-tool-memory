import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_phalarope as p


class Hand(unittest.TestCase):
    def test_fair_commands(self):
        # Exact observation of A=0, B=1 identifies each potential answer.
        clean = p.hidden((0, 0))
        self.assertEqual(clean[0][1], [64, 0])
        self.assertEqual(clean[1][1], [0, 64])
        noisy = p.hidden((1, 3))
        self.assertEqual(noisy[0][1], [56, 8])
        self.assertEqual(noisy[1][1], [24, 40])

    def test_equal_error(self):
        clean = p.evaluate(4, 1, 7, 0, 0)
        noisy = p.evaluate(4, 1, 7, 3, 3)
        self.assertEqual(clean["sourceGain64"], 24)
        for reader in p.READERS:
            self.assertEqual(clean["readers"][reader]["routes"], (0, 0, 1))
            self.assertEqual(clean["readers"][reader]["gross"], 192)
            self.assertEqual(noisy["readers"][reader]["gross"], 48)

    def test_strict_price(self):
        x = p.evaluate(2, 1, 4, 0, 0)
        self.assertEqual(x["proxy"]["half"], 16)
        self.assertEqual(x["readers"]["aware"]["net"], 0)
        self.assertFalse(any(x["buy"].values()))

    def test_bad_direction(self):
        x = p.evaluate(4, 3, 4, 0, 3)
        self.assertEqual(x["readers"]["source"]["gross"], -64)
        self.assertEqual(x["readers"]["aware"]["gross"], 0)
        self.assertEqual(p.loss(x, "source", "half"), 80)
        self.assertTrue(all(x["buy"].values()))

    def test_miss_even_with_no_source_gain(self):
        x = p.evaluate(2, 3, 7, 3, 0)
        self.assertEqual(x["sourceGain64"], 0)
        self.assertEqual(x["readers"]["aware"]["routes"], (1, 0, 1))
        self.assertEqual(x["readers"]["aware"]["net"], 28)
        report = p.summarize([x], "aware", "discounted")
        self.assertEqual(report["missed"], 1)
        self.assertEqual(report["maxRegret"], Q(7, 256))

    def test_uninformative(self):
        x = p.evaluate(3, 5, 5, 2, 1)
        for reader in p.READERS:
            self.assertEqual(x["readers"][reader]["gross"], 0)
        self.assertFalse(any(x["buy"].values()))
