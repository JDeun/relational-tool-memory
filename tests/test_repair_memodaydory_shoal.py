"""Hand-built checks separate from the SHOAL population."""

import unittest
from fractions import Fraction as F

import rtm_repair_memodaydory_shoal as s


class Shoal(unittest.TestCase):
    def test_uninformative(self):
        result = s.moments((F(1, 2), F(1, 2)), F(1, 2), F(1, 2), F(1, 2))
        self.assertEqual(set(s.decisions(result).values()), {"skip"})
        self.assertEqual(result["skip"]["defer"], 1)
        self.assertEqual(result["skip"]["flip"], 0)

    def test_verify_role(self):
        result = s.moments((0, 1), F(0), F(1, 2), F(0))
        self.assertEqual(s.decisions(result)["allAccuracy"], "role")
        self.assertEqual(result["role"]["accuracy"], 1)
        self.assertEqual(result["role"]["flip"], F(1, 2))

    def test_verify_link(self):
        result = s.moments((1, 0), F(1, 2), F(1))
        self.assertEqual(s.decisions(result)["allAccuracy"], "orientation")
        self.assertEqual(result["orientation"]["brier"], F(4, 25))

    def test_strict_price(self):
        result = s.moments((F(1, 2), F(1, 2)), F(0), F(1), F(49, 100))
        self.assertEqual(s.decisions(result)["allAccuracy"], "effect1")
        self.assertEqual(s.decisions(result)["allCost"], "skip")
