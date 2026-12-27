import unittest
from fractions import Fraction as Q
from itertools import product
from math import prod

import rtm_repair_memodaydory_spadefish as m


class SmallChecks(unittest.TestCase):
    def test_rates(self):
        x, y = m.rates(Q(1, 10), Q(1, 3))
        self.assertEqual(y, Q(9, 50))
        self.assertEqual(x, y + Q(16, 75))
        up, down, skip = m.law("discordant", y, y)
        self.assertEqual(up, down)
        self.assertEqual(up + down + skip, 1)

    def test_integer_threshold(self):
        for rule, p, a, b in (
            ("x", Q(7, 32), Q(1, 2), Q(25, 32)),
            ("discordant", Q(1, 2), Q(3, 4), Q(7, 8)),
        ):
            for i, j in ((0, 0), (3, 0), (2, 3), (7, 0), (13, 4)):
                ratio = sum((q / p) ** i * ((1 - q) / (1 - p)) ** j for q in (a, b)) / 2
                self.assertEqual(m.crosses(rule, i, j), ratio >= 20)

    def test_skip_still_costs(self):
        rows = m.passage("discordant", (Q(), Q(), Q(1)), (4, 12))
        self.assertEqual(rows, {4: (0, 4), 12: (0, 12)})

    def test_short_paths(self):
        law = (Q(2, 3), Q(1, 3), Q())
        hit = cost = Q()
        for seq in product((0, 1), repeat=5):
            prob = prod(law[s] for s in seq)
            a = b = Q(1)
            for i, s in enumerate(seq, 1):
                a *= Q(16, 25) if s else Q(16, 7)
                b *= Q(7, 25) if s else Q(25, 7)
                if a + b >= 40:
                    hit += prob
                    break
            cost += prob * 2 * i
        self.assertEqual(m.passage("x", law, (10,))[10], (hit, cost))
