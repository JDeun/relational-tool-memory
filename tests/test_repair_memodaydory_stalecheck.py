"""Synthetic checks of common report swaps and per-correct runtime."""

import unittest
from collections import Counter
from itertools import product
from math import comb

import numpy as np
from rtm_repair_memodaydory_stalecheck import compare_counts, enumerate_swaps


def _literal(a, b, y):
    groups = [Counter() for _ in range(len(y) + 1)]
    for bits in product((False, True), repeat=len(y)):
        scores = []
        for path in (a, b):
            swapped = path.copy()
            for i, bit in enumerate(bits):
                if bit:
                    swapped[i] = path[i, :, ::-1]
            scores.append(int(np.count_nonzero(swapped == y)))
        groups[sum(bits)][tuple(scores)] += 1
    return groups


class StaleCheck(unittest.TestCase):
    def test_each_mask_with_both_paths_and_every_question(self):
        rng = np.random.default_rng(402)
        for n in range(1, 9):
            for q in (1, 4, 9):
                arrays = [rng.random((n, q, 2)) < 0.5 for _ in range(3)]
                for x in arrays:
                    x.setflags(write=False)
                with self.subTest(n=n, q=q):
                    got = enumerate_swaps(*arrays, 22, 21)
                    self.assertEqual(got, _literal(*arrays))
                    self.assertTrue(all(isinstance(row, Counter) for row in got))
                    for k, counts in enumerate(got):
                        self.assertEqual(sum(counts.values()), comb(n, k))

    def test_invariant_pairs_and_multiplicities(self):
        y = np.tile([[True, False], [False, False]], (8, 1, 1))
        a = y.copy()
        b = y[..., ::-1]
        got = enumerate_swaps(a, b, y, 1, 1)
        for k in range(9):
            self.assertEqual(got[k], Counter({(32 - 2 * k, 16 + 2 * k): comb(8, k)}))

    def test_ties_zero_hits_and_joint(self):
        counts = Counter(
            {(0, 0): 1, (3, 0): 2, (0, 2): 4, (2, 2): 8, (3, 2): 16, (1, 2): 32}
        )
        self.assertEqual(
            compare_counts(counts, 1, 1),
            {"wins": 18, "ties": 9, "costPass": 24, "joint": 16},
        )
        self.assertEqual(compare_counts(counts, 1, 2)["costPass"], 56)

    def test_exact_cost_boundary_no_overflow(self):
        big = 2**100
        counts = Counter({(2, 1): 7})
        exact = compare_counts(counts, 42 * big, 20 * big)
        self.assertEqual(exact, {"wins": 7, "ties": 0, "costPass": 7, "joint": 7})
        late = compare_counts(counts, 42 * big + 1, 20 * big)
        self.assertEqual(late, {"wins": 7, "ties": 0, "costPass": 0, "joint": 0})

    def test_invalid_inputs(self):
        y = np.ones((2, 1, 2), bool)
        for value in (0, -1, 1.0, True, np.int64(1)):
            for times in ((value, 1), (1, value)):
                with self.assertRaises(ValueError):
                    enumerate_swaps(y, y, y, *times)
                with self.assertRaises(ValueError):
                    compare_counts(Counter(), *times)
        for shape in ((0, 1, 2), (9, 1, 2), (1, 0, 2), (1, 1, 3), (2, 2)):
            x = np.ones(shape, bool)
            with self.assertRaises(ValueError):
                enumerate_swaps(x, x, x, 1, 1)
        for j in range(3):
            for bad in (y[:1], y.astype(np.int8), y.tolist()):
                items = [y, y, y]
                items[j] = bad
                with self.assertRaises(ValueError):
                    enumerate_swaps(*items, 1, 1)
