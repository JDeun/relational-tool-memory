"""Hand checks for fresh-event continuation and total prices."""

import unittest
from collections import Counter
from fractions import Fraction as Q

import rtm_repair_memodaydory_dollarbird as d


class TestDollarbird(unittest.TestCase):
    def test_uninformative_stops(self):
        weights = (1,) * len(d.g.STATES)
        self.assertEqual(d.future(weights, 1), d.Future(384, 192, 0))

    def test_new_calibration_and_sunk_cost(self):
        # Equal mass on two opposite permutations and relations makes kind 0 useful.
        weights = tuple(int(z[0] == r and z[2] == 0) for r, z in d.g.STATES)
        self.assertEqual(d.future(weights, 0), d.Future(2, 1, 0))
        self.assertEqual(d.future(weights, 1), d.Future(64, 50, 64))
        totals = Counter()
        d.accumulate(totals, d.future(weights, 1), 2)
        row = d.metrics(totals, 64)
        self.assertEqual((row["original"], row["extra"], row["checks"]), (2, 1, 3))
        self.assertEqual(row["net"], Q(47, 64))

    def test_equal_accuracy_can_cost_more(self):
        a = d.metrics(Counter(mass=1, hits=1, original=1), 1)
        b = d.metrics(Counter(mass=1, hits=1, original=2), 1)
        comparison = d.difference(b, a)
        self.assertTrue(comparison["accuracy_tie"])
        self.assertFalse(comparison["cost_tie"])
        self.assertEqual(comparison["delta"]["net"], -Q(1, 64))
