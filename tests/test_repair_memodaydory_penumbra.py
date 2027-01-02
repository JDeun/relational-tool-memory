import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_penumbra as p
import torch


class Checks(unittest.TestCase):
    def test_mass(self):
        self.assertEqual(
            p.aggregate([[(1, 2), (3, 4)], [(5, 6), (7, 8)]]), [(6, 8), (10, 12)]
        )

    def test_threshold(self):
        self.assertEqual(
            p.choices([(Q(1, 2), 1)], [Q(1, 2), Q(3, 4), Q(1, 3)]),
            [(True, 0), (True, 1), (False, 0)],
        )

    def test_row_change(self):
        self.assertEqual(
            p.changes(
                torch.tensor([[0.0, 1.0], [0.0, 2.0]]),
                torch.tensor([[0.0, 1.0], [3.0, 4.0]]),
            ),
            1,
        )

    def test_close_but_different(self):
        r = p.compare(
            torch.tensor([0.5], dtype=torch.float64),
            torch.tensor([0.5 - 1e-12], dtype=torch.float64),
            [],
        )
        self.assertFalse(r["tie"])
        self.assertEqual(r["decision_changes"], 1)

    def test_price(self):
        class Book:
            def evaluate(self, b, t):
                return (t, 0, 0, t - Q(1, 128))

        r = p.report(Book(), [Q(1, 2), Q(1, 4)], [(1, 0), (0, 3)])
        self.assertEqual(r["accuracy"], 1.0)
        self.assertEqual(r["brier"], 7 / 64)
        self.assertEqual(r["net"], 31 / 128)
