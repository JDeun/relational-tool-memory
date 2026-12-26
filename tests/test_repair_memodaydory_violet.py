import unittest
from fractions import Fraction as Q
from itertools import product

import rtm_repair_memodaydory_violet as v


class TestViolet(unittest.TestCase):
    def test_initial_hazards(self):
        den = 16 * 15 * v.UNIT
        for independent in (False, True):
            rows = [
                v.masses(1, (x, y), (1, 1, x, y), independent)
                for x, y in product((0, 1), repeat=2)
            ]
            self.assertEqual(Q(rows[-1][-1], den), Q(19, 80))
            self.assertEqual(
                [Q(sum(col), den) for col in zip(*rows, strict=True)],
                [Q(3, 40), Q(5, 48), 1],
            )

    def test_request_after_role_agreement(self):
        # Both role measurements positive, first wire measurement unrestricted.
        def joint(assume):
            m = sum(v.masses(2, (1, y), (2, 1, 2, y), assume)[0] for y in (0, 1))
            return Q(m, 16 * 15**2 * v.UNIT)

        self.assertEqual(joint(False), Q(3, 200))
        self.assertEqual(joint(True), Q(51, 2000))

    def test_known_role(self):
        self.assertEqual(v.decision((0, 0, 1, 1)), [2, [-1, 1]])
        self.assertEqual(v.decision((1, 1, 1, 1)), [0, [-1]])

    def test_early_or(self):
        grid = [[[0, [int(i > 0)]] for _ in range(3)] for i in range(3)]
        rows = [
            v.solve(grid, (x, y), "early", 3)[0] for x, y in product((0, 1), repeat=2)
        ]
        self.assertEqual(
            [Q(sum(col), 16 * 15**2 * v.UNIT) for col in zip(*rows, strict=True)],
            [Q(1, 2), Q(3, 80), Q(3, 80)],
        )

    def test_exhausted(self):
        data = v.evaluate(1)
        for row in data["scenarios"]:
            self.assertEqual(row["cost"], "0")
            self.assertEqual(row["trees"]["00"], [-1, None, None])
