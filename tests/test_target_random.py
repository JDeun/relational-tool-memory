"""Compare the integer tail to explicit assignments on synthetic costs."""

import unittest
from itertools import combinations, product
from math import comb

import numpy as np
from rtm_target_random import exact


def brute(high, low, mask):
    observed = sum(int(x) for x in np.where(mask, low, high).flat)
    choices = [list(combinations(range(len(row)), int(row.sum()))) for row in mask]
    count = total = 0
    for picks in product(*choices):
        cost = sum(
            int(low[i, j] if j in selected else high[i, j])
            for i, selected in enumerate(picks)
            for j in range(high.shape[1])
        )
        total += 1
        count += int(cost <= observed)
    return count, total


class TargetRandomTest(unittest.TestCase):
    def test_exact_against_small_enumeration(self):
        rng = np.random.default_rng(5993)
        for n in (1, 3, 6, 8):
            high, low = rng.integers(-3, 5, size=(2, 2, n))
            mask = rng.random((2, n)) < np.array([[0.2], [0.7]])
            self.assertEqual(exact(high, low, mask), brute(high, low, mask))

    def test_ties_and_independent_cohort_sizes(self):
        high = np.full((2, 4), 12)
        low = np.array([[2, 2, 9, 12], [1, 1, 1, 8]])
        mask = np.array([[True, False, False, False], [False, True, True, False]])
        self.assertEqual(exact(high, low, mask), (2 * 3, 4 * 6))
        mask[0] = True
        mask[1] = False
        self.assertEqual(exact(high, low, mask), (1, 1))

    def test_large_counts(self):
        cost = np.arange(48).reshape(2, 24)
        mask = cost % 2 == 0
        hits, total = exact(cost, cost, mask)
        self.assertEqual((hits, total), (comb(24, 12) ** 2,) * 2)
        self.assertIs(type(hits), int)
        self.assertIs(type(total), int)

    def test_unsigned_and_subunit_relative_gap(self):
        top = 2**64 - 1
        high = np.array([[top, top - 1], [top - 1, top]], dtype=np.uint64)
        low = np.array([[0, 0], [top, top]], dtype=np.uint64)
        mask = np.array([[True, False], [False, True]])
        self.assertEqual(exact(high, low, mask), (1, 4))

    def test_invalid_arrays(self):
        cost = np.zeros((2, 3), dtype=int)
        mask = cost.astype(bool)
        for args in (
            (cost, cost, cost),
            (cost.astype(float), cost, mask),
            (cost, cost[:1], mask),
            (cost[0], cost[0], mask[0]),
            (cost, cost, mask.T),
        ):
            with self.assertRaises(ValueError):
                exact(*args)
