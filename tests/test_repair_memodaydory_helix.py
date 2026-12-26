import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_helix as h


class HelixTest(unittest.TestCase):
    def test_shared_polarity(self):
        same, new = h.paths(Q(0), 0)
        self.assertEqual(same, (Q(1, 2), 0, 0, Q(1, 2)))
        self.assertEqual(new, (Q(1, 4),) * 4)

    def test_known_polarity(self):
        for sigma in (-1, 1):
            same, new = h.paths(Q(1, 8), sigma)
            self.assertEqual(same, new)

    def test_full_price(self):
        row = h.describe(h.Plan(128, 128, 128, 125, 0, 0, 1, 0), 1)
        self.assertEqual(row["verification"], 2)
        self.assertEqual(row["checks"], 1)
        self.assertEqual(row["net"], Q(125, 128))
        self.assertEqual(row["before_verification_cost"], Q(127, 128))

    def test_adaptation(self):
        def plan(value):
            return h.Plan(0, 0, 0, value, 0, 0, 0, 0)

        choices = [list(map(plan, row)) for row in ((3, 8, 4), (10, 3, 5))]
        result = h.optimize(plan(11), choices)
        self.assertEqual([x.net for x in result], [11, 13, 11, 9, 13, 18])

    def test_opt_out(self):
        names = h.d.labels("F")
        basis = [tuple(int(i == j) for i in range(5)) for j in range(5)]
        forms = [tuple(h.d.scores("F", name, m)[-1] for m in basis) for name in names]
        leaves = [(1, 0, 0, 0, 0)] * 4
        result = h.decide("F", names, forms, h.total(leaves), leaves, leaves)
        self.assertEqual([p.net for p in result], [256, 252, 248, 248, 256, 256])
        self.assertEqual(result[-1].zero, 4)
