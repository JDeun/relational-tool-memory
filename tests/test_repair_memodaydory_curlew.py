import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_curlew as c


class Regret(unittest.TestCase):
    def test_reports_given_one_latent(self):
        # With perfect reliability, five A reports imply the A channel.
        row = c.row(Q(1, 3), Q(1), Q(1), 5)
        self.assertEqual(row[0], (Q(1, 3), 0, Q(1, 3)))
        self.assertEqual(row[1], (Q(1, 6), 0, Q(1, 6)))
        self.assertEqual(row[3][1], Q(1, 6))
        self.assertEqual(row[3][2], Q(1, 3) - c.FEE / 6)

    def test_orientation(self):
        cloud = [(0, 10), (3, 6), (4, 8), (6, 7), (6, 6), (9, 0), (7, 0)]
        self.assertEqual(c.frontier(cloud), [(0, 10), (6, 7), (9, 0)])

    def test_asymmetric_crossing(self):
        data, best, rule, support, dual = c.optimize([[(10, 0), (0, 6)]])
        self.assertEqual(best, (10, 6))
        self.assertEqual(rule, (0,))
        self.assertEqual(support, [(Q(3, 8), (1,)), (Q(5, 8), (0,))])
        self.assertEqual(dual, Q(15, 4))
        self.assertEqual(data["least_favorable_shift_interval"], (Q(5, 8),) * 2)

    def test_flat_maximum_and_lexical_tie(self):
        pairs = [[(1, 1), (1, 1)], [(3, 4), (0, 1)]]
        data, best, rule, support, dual = c.optimize(pairs)
        self.assertEqual(best, (4, 5))
        self.assertEqual(rule, (0, 0))
        self.assertEqual(support, [(1, (0, 0))])
        self.assertEqual(dual, 0)
        self.assertEqual(data["rules"], 4)
        self.assertEqual(data["least_favorable_shift_interval"], (0, 1))

    def test_collinear_single_optimum(self):
        pairs = [[(2, 0), (0, 2)], [(2, 0), (0, 2)]]
        data, _, rule, _, dual = c.optimize(pairs)
        self.assertEqual(rule, (0, 1))
        self.assertEqual(data["distinct_points"], 3)
        self.assertEqual(dual, 2)

    def test_exact_integerization(self):
        same = [[(0, 0, Q(2, 3)), (0, 0, Q(1, 7))]]
        shift = [[(0, 0, Q(1, 2)), (0, 0, Q(3, 4))]]
        scale, pairs = c.integer_pairs(same, shift)
        self.assertEqual(scale, 84)
        self.assertEqual(pairs, [[(56, 42), (12, 63)]])

    def test_action_accounting(self):
        a = Q(1), Q(0), Q(1)
        b = Q(1, 2), Q(0), Q(1, 2)
        tables = [[(a, b)], [(b, a)]]
        scale, pairs = c.integer_pairs(*tables)
        _, best, _, support, dual = c.optimize(pairs)
        out = c.evaluate_rule(tables, [Q(x, scale) for x in best], support)
        self.assertEqual(out["worst"], Q(dual, scale))
        self.assertEqual(out["same"]["net"], Q(3, 4))
