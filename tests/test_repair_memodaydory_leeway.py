import unittest
from fractions import Fraction as F

import rtm_repair_memodaydory_leeway as l


class LeewayTest(unittest.TestCase):
    def test_slope_eligibility(self):
        self.assertIsNone(l.singular_a((3, 1, 1, 3)))
        self.assertEqual(l.singular_a((1, 0, 1, 0)), F(1, 2))
        self.assertIsNone(l.singular_a((17, 0, 1, 15)))
        self.assertEqual(l.singular_a((16, 0, 1, 14)), F(15, 16))
        self.assertEqual(l.singular_a((1, 14, 16, 0)), F(1, 16))

    def test_off_grid_root(self):
        pi = (4, 1, 1, 1)
        a = l.singular_a(pi)
        self.assertEqual(a, F(2, 3))
        rows = l.cases(pi, 0, 1, a)
        self.assertEqual(len(rows), 15)
        self.assertEqual({row[0] for row in rows}, {(3 * 8 * 48, 4 * 8 * 48)})
        self.assertEqual(l.pool(rows)["forecast"], F(4, 7))

    def test_disjoint_and_loss(self):
        # The two unique choices are C and D. Pooled C gives 42/64,
        # rising to 46/64 if b is available after choosing C.
        first = ((16, 16), (15, 1), (1, 15), (10, 6), (6, 10))
        second = ((16, 16), (7, 9), (9, 7), (1, 15), (15, 1))
        result = l.pool([first, second])
        self.assertEqual(result["disjoint"], result["uniquePlan"])
        self.assertEqual([p["choices"] for p in result["uniquePlan"]], [(1,), (2,)])
        self.assertEqual(
            result["values"],
            {
                "fullNet": F(58, 64),
                "pooledNet": F(42, 64),
                "loss": F(16, 64),
                "selectionLoss": F(12, 64),
                "terminalLoss": F(4, 64),
            },
        )
        with self.assertRaises(ArithmeticError):
            l.pool([first, ((15, 17), *second[1:])])

    def test_stop_tie(self):
        first = ((16, 16), (15, 1), (1, 15), (10, 6), (6, 10))
        stop = ((16, 16),) + ((8, 8),) * 4
        result = l.pool([first, stop])
        self.assertIsNotNone(result["disjoint"])
        self.assertIsNone(result["uniquePlan"])
