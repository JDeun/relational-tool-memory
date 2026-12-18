"""Exhaustive independent enumeration of three-check nonanticipating policies."""

import itertools
import unittest

import numpy as np
import rtm_carry_delivery_stopping_bound as bound


def policies(x, q, loc, mode, depth=0, prefix=0):
    ids = np.arange(prefix, len(q), 2 ** (depth + 1))
    slots = [range(depth + 1), [depth], [loc[depth, prefix]]][mode]
    results = [sum(q[i] * x[depth][k, i] for i in ids) for k in slots]
    if depth + 1 < len(x):
        left = policies(x, q, loc, mode, depth + 1, prefix)
        right = policies(x, q, loc, mode, depth + 1, prefix + 2 ** (depth + 1))
        results.extend(a + b for a, b in itertools.product(left, right))
    return results


class StopBoundTests(unittest.TestCase):
    def test_exhaustive(self):
        rng = np.random.default_rng(193201)
        ids = np.arange(8)
        for _ in range(8):
            q = rng.dirichlet(np.ones(8))
            x = [rng.normal(size=(d + 1, 8)) for d in range(3)]
            loc = np.stack(
                [
                    rng.integers(d + 1, size=2 ** (d + 1))[ids % 2 ** (d + 1)]
                    for d in range(3)
                ]
            )
            rank = np.stack([np.where(ids % 2, 0, 1 + (ids // 2) % 2), np.ones(8, int)])
            result = bound.solve(x, q, rank, loc)
            for mode, index in enumerate((2, 0, 1)):
                best = sum(max(policies(x, q, loc, mode, 0, b)) for b in (0, 1))
                self.assertAlmostEqual(result[index], best)
            self.assertAlmostEqual(
                result[4], sum(q[i] * x[t][loc[t, i], i] for i, t in enumerate(rank[0]))
            )
            self.assertAlmostEqual(result[5], q @ x[1][1])
            fixed = 0
            for d in range(3):
                for b in range(2 ** (d + 1)):
                    index = ids[(rank[0] == d) & (ids % 2 ** (d + 1) == b)]
                    fixed += max(x[d][:, index] @ q[index])
            self.assertAlmostEqual(result[3], fixed)

    def test_one_lookup_required(self):
        x = [np.full((1, 4), -2.0), np.full((2, 4), -1.0)]
        result = bound.solve(
            x, np.full(4, 0.25), np.zeros((2, 4), int), np.zeros((2, 4), int)
        )
        np.testing.assert_array_equal(result, [-1, -1, -1, -2, -2, -2])

    def test_no_future(self):
        with self.assertRaises(AssertionError):
            bound.solve(
                [np.zeros((1, 4)), np.zeros((2, 4))],
                np.full(4, 0.25),
                np.array([[0, 0, 1, 1], [0, 0, 0, 0]]),
                np.zeros((2, 4), int),
            )
