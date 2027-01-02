"""Independent exact tree enumeration on invented integer-weight worlds."""

import unittest
from fractions import Fraction
from itertools import product

import numpy as np
from failure_plan import plan, value


def trees(available):
    yield from range(3)
    for first in available:
        rest = tuple(k for k in available if k != first)
        children = list(trees(rest))
        for low, high in product(children, repeat=2):
            yield first, low, high


def oracle(weights, n, prices, seen):
    available = tuple(k for k, obs in enumerate(seen) if obs == -1)
    worlds = []
    for cause, x, y in product(range(3), range(2), range(2)):
        if seen[0] in (-1, x) and seen[1] in (-1, y):
            w = int(weights[cause, x, y])
            worlds.append((w, cause, (x, y)))
    mass = sum(w for w, _, _ in worlds)
    if not mass:
        return 0, Fraction(0)
    best = None
    for tree in trees(available):
        action = 3 + tree[0] if isinstance(tree, tuple) else tree
        total = 0
        for w, cause, outcomes in worlds:
            node = tree
            while isinstance(node, tuple):
                probe = node[0]
                total -= w * int(prices[probe])
                node = node[1 + outcomes[probe]]
            if node == cause:
                total += w * int(n)
        key = (total, -action)
        best = key if best is None else max(key, best)
    return -best[1], Fraction(best[0], mass)


class FailurePlanTest(unittest.TestCase):
    def test_exact_trees_and_conditionals(self):
        self.assertEqual(len(list(trees((0, 1)))), 291)
        p = np.array(
            [
                [[8, 0, 0, 0], [0, 6, 0, 0], [0, 0, 2, 3]],
                [[6, 0, 0, 0], [0, 0, 5, 0], [0, 3, 0, 2]],
                [[8, 2, 4, 2], [1, 7, 1, 3], [0, 1, 3, 0]],
                [[3, 0, 0, 3], [0, 3, 3, 0], [0, 0, 0, 0]],
                [[0, 0, 0, 1], [0, 0, 0, 3], [0, 0, 0, 3]],
            ]
        ).reshape(-1, 3, 2, 2)
        n = np.array([10, 9, 5, 20, 3])
        costs = np.array([[1, 2], [3, 1], [5, 8], [2, 2], [1, 1]])
        states = list(product((-1, 0, 1), repeat=2))
        expected = [
            [
                oracle(row, count, price, obs)
                for row, count, price in zip(p, n, costs, strict=True)
            ]
            for obs in states
        ]
        np.testing.assert_allclose(
            value(p, n, costs), [float(u) for _, u in expected[0]], atol=1e-12
        )
        np.testing.assert_array_equal(plan(p, n, costs), [3, 4, 0, 3, 1])
        # Mixed observation masks in a single batch, including unreachable pairs.
        seen = np.repeat(states, len(p), axis=0)
        actual = plan(
            np.tile(p, (len(states), 1, 1, 1)),
            np.tile(n, len(states)),
            np.tile(costs, (len(states), 1)),
            seen[:, 0],
            seen[:, 1],
        )
        np.testing.assert_array_equal(actual, [a for row in expected for a, _ in row])

    def test_adaptive_second_probe(self):
        p = np.zeros((2, 3, 2, 2))
        p[:, 0, 0, 0] = 0.4
        p[:, 1, 0, 1] = 0.4
        p[:, 2, 1, 1] = 0.2
        n = [10, 10]
        costs = [[1, 3], [1, 3]]
        np.testing.assert_array_equal(plan(p, n, costs, x=[0, 1]), [4, 2])
        np.testing.assert_array_equal(plan(p, n, costs, y=[1, 0]), [3, 0])

    def test_ties_and_no_information(self):
        p = np.ones((2, 3, 2, 2), dtype=np.float32)
        p[0, 2] = 0
        p[1, 0] = 0
        np.testing.assert_array_equal(plan(p, [6, 6], [[0, 0], [0, 0]]), [0, 1])
        np.testing.assert_allclose(value(p, [6, 6], [[0, 0], [0, 0]]), [3, 3])
        np.testing.assert_array_equal(plan(p, [0, 0], [[0, 0], [0, 0]]), [0, 0])

    def test_invalid(self):
        p = np.ones((1, 3, 2, 2))
        for bad in (p[0], p * 0, -p, p * np.nan):
            with self.assertRaises(ValueError):
                plan(bad, [1], [[0, 1]])
        with self.assertRaises(ValueError):
            plan(p, [1], [[0, -1]])
        with self.assertRaises(ValueError):
            plan(p, [1], [[0, 1]], x=[2])


if __name__ == "__main__":
    unittest.main()
