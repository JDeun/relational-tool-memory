import unittest
from fractions import Fraction as F

import rtm_repair_memodaydory_cedar as c


class Cedar(unittest.TestCase):
    def test_reversed(self):
        rates = (F(3, 4), F(1, 4))
        self.assertEqual(c.estimate(rates, 0, 4), (1, True))
        self.assertEqual(c.estimate(rates, 1, 4), (1, False))
        self.assertEqual(c.estimate(rates, 3, 4), (0, False))
        self.assertEqual(c.estimate(rates, 2, 4), (F(1, 2), False))

    def test_equal(self):
        r = c.condition((F(1, 3), F(1, 3)), F(1, 4), n=2)
        self.assertEqual(r["independent"]["mse"], F(1, 16))
        self.assertEqual(r["copies"]["neutral"], 1)
        self.assertEqual(r["fixed"]["wrong_random_tie"], F(1, 2))

    def test_perfect(self):
        r = c.condition((0, 1), F(1, 4), n=3)
        self.assertEqual(r["independent"]["mean"], F(1, 4))
        self.assertEqual(r["independent"]["mse"], F(1, 16))
        self.assertEqual(r["copies"]["mse"], F(3, 16))
        self.assertEqual(r["copies"], r["dedup"])
        self.assertEqual(r["copies"]["wrong_side"], F(1, 4))
        self.assertEqual(r["independent"]["wrong_side"], F(5, 32))

    def test_law(self):
        self.assertEqual(c.law(F(1, 2), 2, True), {0: F(1, 2), 2: F(1, 2)})
        self.assertEqual(c.law(F(1, 2), 2, False), {0: F(1, 4), 1: F(1, 2), 2: F(1, 4)})

    def test_neutral(self):
        r = c.condition((1, 0), F(1, 2), n=2)["independent"]
        self.assertIsNone(r["wrong_side"])
        self.assertEqual(r["neutral"], F(1, 2))
        self.assertEqual(r["mae"], F(1, 4))

    def test_invalid(self):
        with self.assertRaises(ValueError):
            c.estimate((1, 0), 3, 2)
        with self.assertRaises(ValueError):
            c.law(F(3, 2), 3, False)
