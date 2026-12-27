"""Tiny decision tables with known optimal depths."""

import unittest
from itertools import permutations, product

import rtm_repair_memodaydory_pitta as p


class PittaTests(unittest.TestCase):
    def test_tie_and_inactive_channel(self):
        self.assertEqual(p.full_decision(7, 7), (1, 14, 7))
        self.assertEqual(p.likelihood((1, -1, 1), (1, 1, 0)), 25 * 7 * 16)

    def test_constant(self):
        rows = (((-1,), 1, 2), ((1,), 1, 7))
        fixed, adaptive, _ = p.read_histograms(rows, [(0,)])
        self.assertEqual(fixed[(0,)], (9, 0))
        self.assertEqual(adaptive, (9, 0))

    def test_low_mass_counterexample_forces_read(self):
        rows = (((-1,), -1, 1), ((1,), 1, 99))
        _, adaptive, _ = p.read_histograms(rows, [(0,)])
        self.assertEqual(adaptive, (0, 100))

    def test_weighted_or(self):
        rows = tuple(
            ((a, b), max(a, b), 4 if a == 1 else 1)
            for a, b in product(p.SIGNS, repeat=2)
        )
        fixed, adaptive, _ = p.read_histograms(rows, permutations(range(2)))
        self.assertEqual(fixed[(0, 1)], (0, 8, 2))
        self.assertEqual(fixed[(1, 0)], (0, 5, 5))
        self.assertEqual(adaptive, (0, 8, 2))

    def test_selector(self):
        rows = tuple(
            ((a, b, c), b if a == 1 else c, 1) for a, b, c in product(p.SIGNS, repeat=3)
        )
        fixed, adaptive, _ = p.read_histograms(rows, permutations(range(3)))
        self.assertEqual(adaptive, (0, 0, 8, 0))
        self.assertEqual(min(map(p.cost, fixed.values())), 20)
