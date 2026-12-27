import unittest
from fractions import Fraction as Q
from itertools import product
from math import prod

import rtm_repair_memodaydory_pochard_policy as p


def direct(parts, q, law, action):
    rows = [[Q(0), Q(0)], [Q(0), Q(0)]]
    for bits in product((0, 1), repeat=5):
        a, b, off, on, r = bits
        y = (off, on)[(a, b)[r]]
        w = prod(v if z else 1 - v for z, v in zip(bits, (*parts, q), strict=True))
        report = (0, law[r], Q(1 + 6 * a, 8), Q(1 + 6 * b, 8))[action]
        rows[0][y] += w * (1 - report)
        rows[1][y] += w * report
    return rows


class Public(unittest.TestCase):
    def test_joint(self):
        parts = (Q(5, 7), Q(1, 11), Q(1, 8), Q(5, 6))
        q = Q(2, 5)
        for law in [(Q(13, 16), Q(2, 16)), (Q(1, 16), Q(9, 16))]:
            nets = []
            for k in range(4):
                rows = direct(parts, q, law, k)
                for bit, row in enumerate(rows):
                    if not sum(row):
                        continue
                    changed, post = p.observe(parts, q, law, k, bit)
                    self.assertAlmostEqual(
                        p.weighted(p.outcomes(changed), post), float(row[1] / sum(row))
                    )
                net = sum(map(max, rows)) - Q(int(k != 0), 64)
                self.assertAlmostEqual(p.value(parts, q, law, k), float(net))
                nets.append(net)
            self.assertEqual(
                p.choose(parts, q, law), max(range(4), key=nets.__getitem__)
            )

    def test_direction(self):
        law = p.channel([[0, 1]] * 15 + [[0, 0]] + [[1, 1]] + [[1, 0]] * 15)
        self.assertEqual(law, (15 / 16, 1 / 16))
        self.assertEqual(p.posterior(0.5, 1, law), 1 / 16)
        self.assertEqual(p.choose((0, 1, 0, 1), 0.5, law), 1)
        self.assertEqual(p.choose((0, 1, 0, 1), 0.5, (0.5, 0.5)), 0)
        self.assertEqual(p.choose((0, 1, 1, 1), 0.5, law), 0)
        self.assertEqual(p.choose((0, 1, 1, 1), 0.5, law, "alwaysCmd"), 2)
        self.assertEqual(p.choose((0.5, 0.5, 0, 1), 0, law), 2)
        self.assertEqual(p.choose((0.5, 0.5, 0, 1), 1, law), 3)

    def test_bad(self):
        with self.assertRaises(ValueError):
            p.channel([[0, 1]] * 32)
        with self.assertRaises(ValueError):
            p.posterior(0, 1, (0, 1))
        with self.assertRaises(ValueError):
            p.choose((0, 1, 1, 0), float("nan"), (0.1, 0.9))
        self.assertEqual(p.drift([(0, 0)] * 10 + [(0, 1)] * 6), 0.375)
