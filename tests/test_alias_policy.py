"""Independent finite enumeration of assignments and probe branches."""

import math
import unittest
from itertools import permutations

import numpy as np
from alias_policy import assess, choose, plan, update


def exhaustive(row, targets, codes):
    n = len(codes)
    pairs = list(permutations(range(n), 2))
    worlds = list(permutations(range(n)))

    def branch(indices):
        total = math.fsum(row[i] for i in indices)
        if not total:
            return None, 0.0
        payoffs = []
        for a, b in pairs:
            values = []
            for i in indices:
                x, y = worlds[i][a] == targets[0], worlds[i][b] == targets[1]
                values.append(row[i] * (int(x) + int(y) + int(x and y)))
            payoffs.append(math.fsum(values))
        first = next(
            i
            for i, p in enumerate(payoffs)
            if p / total >= max(payoffs) / total - 1e-10
        )
        return pairs[first], payoffs[first]

    pair, value = branch(range(len(worlds)))
    gross = [value]
    for alias in range(n):
        total = 0.0
        for code in range(n):
            compatible = [
                i for i, truth in enumerate(worlds) if codes[truth[alias]] == code
            ]
            total += branch(compatible)[1]
        gross.append(total)
    return pair, np.array(gross)


class TestAliasPolicy(unittest.TestCase):
    def test_exhaustive(self):
        rng = np.random.default_rng(482801001)
        for n in (4, 5):
            m = 7
            p = rng.random((m, math.factorial(n)))
            p[0] = 1.0
            p[1, 1:] = 0.0
            p[2, ::2] = 0.0
            p /= p.sum(axis=1, keepdims=True)
            tasks = np.array([rng.permutation(n)[:2] for _ in p])
            codes = rng.integers(0, n, size=(m, n))
            codes[0] = np.arange(n)
            codes[2] = 0
            costs = np.linspace(0, 1, m)
            best, gross = zip(
                *(exhaustive(*x) for x in zip(p, tasks, codes, strict=True)),
                strict=True,
            )
            np.testing.assert_array_equal(choose(p, tasks), best)
            np.testing.assert_allclose(
                assess(p, tasks, codes), gross, atol=1e-13, rtol=0
            )
            actions = []
            for v, fee in zip(gross, costs, strict=True):
                net = [v[0], *(v[1:] - fee)]
                actions.append(
                    next(i - 1 for i, x in enumerate(net) if x >= max(net) - 1e-10)
                )
            np.testing.assert_array_equal(plan(p, tasks, codes, costs), actions)
            # Even the most informative probe cannot improve on skipping
            # by more than the excess of its gross value over the skip.
            gains = np.array([max(v) - v[0] for v in gross])
            for fee in (gains, gains + 1e-6):
                np.testing.assert_array_equal(
                    plan(p, tasks, codes, fee), np.full(m, -1)
                )

    def test_selective_conditioning(self):
        p = np.full((3, 24), 1 / 24.0)
        codes = np.array([[0, 2, 2, 3], [0, 1, 1, 1], [0, 1, 2, 3]])
        observed = update(p, codes, [2, -1, 0], [2, -1, 0])
        for i, truth in enumerate(permutations(range(4))):
            self.assertAlmostEqual(observed[0, i], 1 / 12 if truth[2] in (1, 2) else 0)
            self.assertAlmostEqual(observed[2, i], 1 / 6 if truth[0] == 0 else 0)
        np.testing.assert_array_equal(observed[1], p[1])
        np.testing.assert_array_equal(p, np.full((3, 24), 1 / 24))
        np.testing.assert_allclose(observed.sum(axis=1), 1.0)

    def test_ties(self):
        p = np.array([[0.5, 0.5], [0.5 - 1e-12, 0.5 + 1e-12], [0.5 - 1e-8, 0.5 + 1e-8]])
        tasks = np.repeat([[0, 1]], 3, axis=0)
        np.testing.assert_array_equal(choose(p, tasks), [[0, 1], [0, 1], [1, 0]])
        np.testing.assert_array_equal(plan(p, tasks, tasks, [0, 1.5, 2.0]), [0, -1, -1])
        np.testing.assert_array_equal(
            plan(p, tasks, np.zeros_like(tasks), [0, 0, 0]), [-1, -1, -1]
        )

    def test_rare_response_tolerance(self):
        # On the branch where alias zero has role 0 the two assignments
        # differ by <1e-10 unnormalized, but the conditional winner is clear.
        p = np.array([[1e-12, 3e-12, 1 - 4e-12, 0.0, 0.0, 0.0]])
        codes = np.array([[0, 1, 1]])
        goals = np.array([[1, 2]])
        after = update(p, codes, [0], [0])
        np.testing.assert_array_equal(choose(after, goals), [[2, 1]])
        expected = exhaustive(p[0], goals[0], codes[0])[1]
        np.testing.assert_allclose(
            assess(p, goals, codes)[0], expected, rtol=0, atol=1e-14
        )

    def test_invalid(self):
        with self.assertRaises(ValueError):
            choose([[1.0, 0.0]], [[1, 1]])
        with self.assertRaises(ValueError):
            update([[1.0, 0.0]], [[0, 1]], [0], [1])
        with self.assertRaises(ValueError):
            update([[1.0, 0.0]], [[0, 1]], [-1], [0])
        with self.assertRaises(ValueError):
            choose([[1.0, -0.1]], [[0, 1]])

    def test_true_maximum_and_tolerant_choice_are_distinct(self):
        p = np.array([[0.5 - 1e-11, 0.5 + 1e-11]])
        tasks = np.array([[0, 1]])
        codes = np.array([[0, 0]])
        left = assess(p, tasks, codes)
        right = assess(p[:, ::-1], tasks, codes)
        self.assertGreater(np.abs(left - right).max(), 1e-11)
        self.assertLess(np.abs(left - right).max(), 1e-10)
        np.testing.assert_array_equal(
            assess(p, tasks, codes, exact=True),
            assess(p[:, ::-1], tasks, codes, exact=True),
        )
