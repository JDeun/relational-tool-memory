"""Short hand-verifiable paths only."""

import unittest
from fractions import Fraction as F

import rtm_repair_memodaydory_tropicbird as t


class TropicbirdTests(unittest.TestCase):
    def test_report_channel(self):
        self.assertEqual(t.agreement(0), F(7, 32))
        self.assertEqual(t.agreement(1), F(25, 32))
        self.assertEqual(t.agreement(F(1, 2)), F(1, 2))

    def test_inclusive_boundary(self):
        self.assertEqual(t.boundary(1, F(5, 4)), 1)
        self.assertEqual(t.boundary(1, 2), 2)
        self.assertEqual(t.boundary(2, F(25, 16)), 2)

    def test_hit_then_drop(self):
        row = t.first_passage(F(1, 2), (2,), F(5, 4))["2"]
        self.assertEqual(row["first_hit"], F(1, 2))
        self.assertEqual(row["strictly_before_cap"], F(1, 2))
        self.assertEqual(row["first_at_cap"], 0)
        self.assertEqual(row["terminal_only"], F(1, 4))
        self.assertEqual(row["mean_checks"], F(3, 2))
        self.assertEqual(row["mean_cost"], F(9, 512))

    def test_two_agreements_required(self):
        row = t.first_passage(F(1, 3), (2,), F(25, 16))["2"]
        self.assertEqual(row["first_at_cap"], F(1, 9))
        self.assertEqual(row["mean_checks"], 2)
