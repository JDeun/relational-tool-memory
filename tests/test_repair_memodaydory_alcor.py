import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_alcor as a


class AlcorChecks(unittest.TestCase):
    def test_prior(self):
        self.assertEqual(a.latest()[:4], [Q(1, 14), Q(49, 86)] * 2)

    def test_pooled_cells(self):
        values = a.calibrated([1, 0, 1], [(1, 0), (0, 1), (2, 3)])
        self.assertEqual(values, [Q(1, 2), 0, Q(1, 2)])

    def test_change(self):
        d = a.shifts([Q(1, 2), Q(1, 8)], [Q(1, 4), Q(3, 4)], [(1, 2), (0, 1)])
        self.assertEqual(d, {"weaker": 0.75, "reverse": 1.0})

    def test_summary_order(self):
        vals = list(range(8))
        q = [Q(i, 8) for i in vals]
        _, codes, beliefs = a.unpack({"masks": [1, 2, 4], "beliefs": q}, 3)
        self.assertEqual(codes[:8], vals)
        self.assertEqual(beliefs[8:16], q)

    def test_redundant(self):
        with self.assertRaises(ValueError):
            a.unpack({"masks": [1, 2, 3], "beliefs": [0.5] * 8}, 3)

    def test_losses(self):
        rows = [{"method": "full", "net": 1, "brier": 0}]
        for k in a.METHODS:
            rows.append({"method": k + "_true", "net": 0.75, "brier": 0.25})
            rows.append({"method": k, "net": 0.25, "brier": 0.375})
        result = a.decompose(rows)["learned"]
        self.assertEqual(result["summary_loss"], 0.25)
        self.assertEqual(result["estimation_loss"], 0.5)
        self.assertEqual(result["total_loss"], 0.75)
        self.assertEqual(result["estimation_brier"], 0.125)

    def test_group_price(self):
        class Book:
            def evaluate(self, b, t):
                return t, 0, 0, t - Q(1, 128)

        prior = [Q(3, 4)] * 2
        r = a.score(Book(), prior, prior, [(1, 0), (1, 2)])
        self.assertEqual(r["net"], 0.5 - 1 / 128)
        self.assertEqual(r["brier"], 0.3125)
