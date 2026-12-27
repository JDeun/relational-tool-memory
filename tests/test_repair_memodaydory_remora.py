import unittest
from fractions import Fraction as Q
from itertools import permutations

import rtm_repair_memodaydory_remora as m


class SmallChecks(unittest.TestCase):
    def test_layouts(self):
        layouts = [m.layout(j) for j in range(24)]
        self.assertEqual(set(layouts), set(permutations(range(4))))
        for j, row in enumerate(layouts):
            self.assertEqual(
                tuple(i for i, x in enumerate(row) if x in (0, 1)), m.PAIRS[j % 6]
            )

    def test_products(self):
        rows = [(1, -1, -1, 1)] * 4 + [(-1, -1, -1, 1)]
        x = m.features(rows, -1, -1)
        self.assertEqual(x, (-20, 20, 12, 12, -12, -20, 20, 20, 2))

    def test_ridge(self):
        x = (20, -20, 0, 0, 0, 0, 0, 0, 0)
        system = m.equations([(x, 1)])
        self.assertEqual(m.solve(system, (0,)), (Q(1, 2),))
        self.assertEqual(m.solve(system, (0, 1)), (Q(1, 3), Q(-1, 3)))
        choice, scores, models, _ = m.select(system, [(x, 1)])
        self.assertEqual(choice, 0)
        self.assertEqual(scores, [1] * 6)
        self.assertEqual(m.predict(models["selected"], x), 1)

    def test_paired(self):
        models = {"selected": ((0, 1),), "other": ((1, 1),)}
        rows = [((1, -1), 1), ((1, -1), -1), ((-1, 1), -1)]
        self.assertEqual(m.score(models, rows)["other"], (1, 2, 1))
        self.assertEqual(
            m.loo([2, -1, -1], 3),
            {"min": -2, "max": 1, "positive": 2, "zero": 0, "denominator": 6},
        )
