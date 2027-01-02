import unittest
from fractions import Fraction as F

import rtm_repair_memodaydory_nutcracker as n


class Hand(unittest.TestCase):
    def setUp(self):
        self.ind = n.law(6, 6, "independent")
        self.overlap = n.law(6, 6, "overlap")
        self.initial = (0, 0)

    def test_passive_tie(self):
        for cells in (self.ind, self.overlap):
            self.assertEqual(sum(cells[2:4]), F(15, 64))
            self.assertEqual(sum(cells[6:8]), F(15, 64))
            self.assertEqual(n.policy(cells, passive=True), self.initial)
            self.assertEqual(n.evaluate(cells, self.initial, self.initial).net, F(5, 8))

    def test_independent(self):
        rule = n.policy(self.ind)
        self.assertEqual(rule, (0, 3))
        result = n.evaluate(self.ind, rule, self.initial)
        self.assertEqual(result.paid, F(15, 32))
        self.assertEqual(result.hits, F(175, 256))
        self.assertEqual(result.net, F(1385, 2048))
        self.assertEqual(result.net - F(5, 8), F(105, 2048))
        self.assertEqual(result.fixed - result.lost, F(15, 256))

    def test_overlap(self):
        self.assertEqual(n.policy(self.overlap), self.initial)
        mistaken = n.evaluate(self.overlap, n.policy(self.ind), self.initial)
        self.assertEqual(mistaken.net, F(1265, 2048))
        self.assertEqual(mistaken.fixed, mistaken.lost)
        self.assertEqual(mistaken.changed, F(15, 32))

    def test_purchase_tie(self):
        self.assertEqual(
            n.policy(n.mixture(self.ind, self.overlap, F(1, 8))), self.initial
        )
        self.assertEqual(n.policy(n.mixture(self.ind, self.overlap, F(1, 4))), (0, 3))

    def test_minimax(self):
        _, _, _, rule = n.solve(6, 6)
        self.assertEqual(rule, (0, 3))
        self.assertEqual(len(set(n.RULES)), 36)
