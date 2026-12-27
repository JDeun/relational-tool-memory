import unittest
from fractions import Fraction as F

import rtm_repair_memodaydory_bushchat as b


class Hand(unittest.TestCase):
    def test_cells(self):
        self.assertEqual(b.cells(0), (137, 215, 215, 457))
        self.assertEqual(b.cells(1), (121, 231, 231, 441))
        self.assertEqual(b.cells(2), (105, 247, 247, 425))
        self.assertEqual(b.likelihood(0, (1, -1), (1, 1)), F(215, 4096))
        for law in range(3):
            self.assertEqual(b.likelihood(law, (1, 1), (-1,)), F(21, 128))

    def test_uniform_and_redraw(self):
        self.assertEqual(b.plan((1, 1, 1)), (2, 2))
        self.assertEqual(b.plan((0, 1, 0)), (2, 2))
        hits, paid = b.payoff((2, 2), 1)
        self.assertEqual(F(paid, b.UNIT), F(5, 15))
        # Purchased hit rate (1+5/16)/2 with five central priors.
        self.assertEqual(
            F(hits, b.UNIT),
            (5 * F(21, 32) + 2 * sum(F(i, 16) for i in range(11, 16))) / 15,
        )

    def test_tiny_off_grid(self):
        x = b.evaluate(2, 1)
        self.assertEqual(x["map"], F(1, 3))
        self.assertIsNone(x["same"]["questions"])
        self.assertEqual(
            x["same"]["means"]["posterior"], x["reversed"]["means"]["posterior"]
        )
        y = b.evaluate(2, 2)
        self.assertGreaterEqual(y["map"], y["oneBitMap"])
        self.assertEqual(y["fourCellRows"], 10)

    def test_fee(self):
        self.assertEqual(b.payback(F(1, 8), F(1, 32)), 4)
        self.assertEqual(b.payback(F(1, 8), F(1, 33)), 5)
        self.assertIsNone(b.payback(F(1, 8), 0))
