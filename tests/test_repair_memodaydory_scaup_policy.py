import unittest
from fractions import Fraction as Q
from itertools import product
from math import prod

import rtm_repair_memodaydory_scaup_policy as p


def enumerate_joint(parts, role, action):
    """Enumerate all latent bits, then independent physical sensor noise."""
    table = [[Q(0), Q(0)], [Q(0), Q(0)]]
    error = (Q(0), Q(1, 16), Q(1, 8), Q(1, 8))[action]
    for bits in product((0, 1), repeat=5):
        a, b, off, on, s = bits
        prob = prod(
            z if flag else 1 - z for z, flag in zip((*parts, role), bits, strict=True)
        )
        actual = (off, on)[(a, b)[s]]
        latent = (0, s, a, b)[action]
        for noise, mass in enumerate((1 - error, error)):
            table[latent ^ noise][actual] += prob * mass
    return table


class ScaupTest(unittest.TestCase):
    def test_exact_small_examples(self):
        for parts, q in (
            ((Q(2, 7), Q(3, 5), Q(1, 9), Q(10, 11)), Q(4, 7)),
            ((Q(4, 5), Q(1, 8), Q(7, 8), Q(1, 23)), Q(2, 3)),
            ((Q(1), Q(0), Q(1), Q(0)), Q(2, 9)),
        ):
            net = []
            for act in range(4):
                table = enumerate_joint(parts, q, act)
                self.assertEqual(sum(map(sum, table)), 1)
                for bit, row in enumerate(table):
                    if not sum(row):
                        continue
                    args = p.update(parts, q, act, bit)
                    expected = float(row[1] / sum(row))
                    self.assertAlmostEqual(p.mean(*args), expected)
                    self.assertAlmostEqual(p.fold(*args), expected)
                value = sum(map(max, table)) - Q(int(act != 0), 64)
                self.assertAlmostEqual(p._score(parts, q, act), float(value))
                net.append(value)
            for kind, allowed in (
                ("alwaysCmd", (2, 3)),
                ("alwaysBest", (1, 2, 3)),
                ("internal", range(4)),
            ):
                self.assertEqual(
                    p.select(parts, q, kind), max(allowed, key=net.__getitem__)
                )

    def test_boundaries(self):
        parts = (0.1, 0.9, 1, 1)
        self.assertEqual(p.update(parts, 0.25, 0, None), (parts, 0.25))
        self.assertEqual(p.select(parts, 0.25), 0)
        self.assertEqual(p.select(parts, 0.25, "alwaysCmd"), 2)
        self.assertEqual(p.select(parts, 0.25, "alwaysBest"), 1)
        self.assertEqual(p.select(parts, 0.25, "alwaysS"), 1)
        self.assertEqual(p.select(parts, 0.25, "stop"), 0)
        self.assertEqual(p.posterior(0.5, 1, 0.25), 0.75)
        with self.assertRaises(ValueError):
            p.posterior(0, 1, 0)
        with self.assertRaises(ValueError):
            p.select(parts, float("nan"))

    def test_cost_at_tolerance(self):
        # Source is known. Checking A has expected accuracy 7/8 here.
        for epsilon, expected in ((5e-13, 0), (2e-12, 2)):
            self.assertEqual(p.select((9 / 64 + epsilon, 0.5, 0, 1), 0), expected)
