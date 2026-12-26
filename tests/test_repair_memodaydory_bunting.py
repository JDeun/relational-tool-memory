import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_bunting as b


class UnknownDevice(unittest.TestCase):
    def test_calibration_multiplicity(self):
        # Perfect reports from two independent tools can occur in either order.
        d = Q(1, 4), Q(1), Q(1)
        law = b.training([d], 2)
        self.assertEqual(law[(0, 3)], [Q(3, 8)])
        self.assertEqual(law[(0, 0)], [Q(9, 16)])
        self.assertEqual(law[(3, 3)], [Q(1, 16)])

    def test_pay_once(self):
        masses = [(Q(1, 2), Q(0), Q(0), Q(1, 2))]
        options = b.values([Q(1)], masses)
        self.assertEqual(options[0], (Q(3, 4), 0, Q(3, 4)))
        self.assertEqual(options[3], (1, Q(1, 2), 1 - b.FEE / 2))

    def test_single_knot(self):
        pairs = [[(3, 0), (0, 1)]]
        best, value, interval, count = b.sweep(pairs)
        self.assertEqual(best, (3, 1))
        self.assertEqual(value, Q(3, 4))
        self.assertEqual(interval, (Q(3, 4), Q(3, 4)))
        self.assertEqual(count, 3)
        mixture = b.balance(pairs, best, value, interval[0])
        self.assertEqual(mixture, [(Q(3, 4), (0,)), (Q(1, 4), (1,))])

    def test_flat_interior(self):
        # At 1/4 one row flips, at 3/4 the other flips.
        pairs = [[(1, 0), (0, 3)], [(3, 0), (0, 1)]]
        best, value, interval, count = b.sweep(pairs)
        self.assertEqual(interval, (Q(1, 4), Q(3, 4)))
        self.assertEqual(count, 4)
        self.assertEqual(value, 1)
        self.assertEqual(b.balance(pairs, best, value, Q(1, 2)), [(1, (1, 0))])

    def test_redundant_intersection(self):
        pairs = [[(4, 0), (0, 4), (1, 1), (1, 1)]]
        _, value, _, count = b.sweep(pairs)
        self.assertEqual(value, 2)
        self.assertEqual(count, 5)

    def test_uninformative_reports(self):
        # Under unknown prevalence 1/4 or 3/4, a balanced coin has
        # overall hit rate 3/4 and loses 1/8 to the informed decision.
        d = Q(1, 4), Q(1, 2), Q(1, 2)
        result = b.solve([d], 2)
        self.assertEqual(result["oracle_net"], (Q(7, 8), Q(7, 8)))
        self.assertEqual(result["minimax_regret"], Q(1, 8))
        for case in ("same", "shift"):
            row = result["policies"]["mixed"][case]
            self.assertEqual(row["hit"], Q(3, 4))
            self.assertEqual(row["requests"], 0)
