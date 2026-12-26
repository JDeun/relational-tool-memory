import unittest
from fractions import Fraction as F

import rtm_repair_memodaydory_redpoll as r


class Bounds(unittest.TestCase):
    def test_xor(self):
        self.assertFalse(r.classes([0, 1, 0, 1, 0, 0, 1, 1])["add"])

    def test_nested(self):
        self.assertTrue(r.classes([0, 1, 1, 1, 0, 0, 1, 1])["add"])

    def test_bad(self):
        with self.assertRaises(ValueError):
            r.classes([])

    def test_one(self):
        self.assertEqual(r.law(1, 0, 1, 1), F(21, 256))

    def test_identical(self):
        row = r.enumerate_rules(F(3, 4), F(3, 4))
        self.assertEqual(set(row["best"].values()), {"3/4"})

    def test_fair(self):
        self.assertEqual(
            set(r.enumerate_rules(F(1, 2), F(1, 2))["best"].values()), {"1/2"}
        )
