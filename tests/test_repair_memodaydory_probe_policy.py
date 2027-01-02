"""Independent policy checks on synthetic binary matrices only."""

import unittest
from itertools import product
from unittest.mock import Mock

import numpy as np
import rtm_repair_memodaydory_probe_policy as policy


def matrix():
    return np.array(list(product((0, 1), repeat=5)), dtype=np.int8)


def tally(p, y, w, observations=()):
    counts = [0] * 6
    for bits, targets, mass in zip(p, y, w, strict=True):
        if all(bits[i] == reply for i, reply in observations):
            counts[0] += int(mass)
            for k, target in enumerate(targets):
                if target:
                    counts[k + 1] += int(mass)
    return counts


def plans(p, y, w):
    # Evaluate all ordered splits with ordinary integer counts. Minimize
    # tuples so equal objectives are resolved by the smallest probe ID.
    costs, balance = {}, {}
    for first in range(5):
        for second in (None, *range(5)):
            if second == first:
                continue
            for x in range(2):
                start = ((first, x),)
                paths = (
                    [start]
                    if second is None
                    else [start + ((second, z),) for z in range(2)]
                )
                leaves = [tally(p, y, w, path) for path in paths]
                costs[first, x, second] = sum(
                    min(v, row[0] - v) for row in leaves for v in row[1:]
                )
                if second is not None:
                    balance[first, x, second] = abs(leaves[0][0] - leaves[1][0])

    def loss(tree):
        a, b, c = tree
        return costs[a, 0, b] + costs[a, 1, c]

    def complete(first, objective):
        return (
            first,
            *(
                min((objective[first, x, j], j) for j in range(5) if j != first)[1]
                for x in range(2)
            ),
        )

    all_trees = [t for t in product(range(5), repeat=3) if t[0] not in t[1:]]
    adaptive = min((loss(t), t) for t in all_trees)[1]
    fixed = min((loss(t), t) for t in all_trees if t[1] == t[2])[1]
    greedy = min((costs[i, 0, None] + costs[i, 1, None], i) for i in range(5))[1]

    def imbalance(i):
        return abs(int(w[p[:, i] == 0].sum()) - int(w[p[:, i] == 1].sum()))

    balanced = min(range(5), key=imbalance)
    return [
        adaptive,
        fixed,
        complete(greedy, costs),
        complete(balanced, balance),
        adaptive,
    ]


class ProbePolicy(unittest.TestCase):
    def test_conditional_split_beats_fixed_and_greedy(self):
        p = matrix()
        answer = np.where(p[:, 3], p[:, 4], p[:, 1])
        y = np.repeat(answer[:, None], 5, axis=1)
        w = np.ones(32, np.int64)
        trees, leaves, prior = policy.learn(p, y, w)
        np.testing.assert_array_equal(trees, plans(p, y, w))
        self.assertEqual(trees[0].tolist(), [3, 1, 4])
        self.assertEqual(trees[2, 0], 1)
        self.assertEqual(trees[3].tolist(), [0, 1, 1])
        np.testing.assert_array_equal(leaves[0], leaves[4])
        errors = np.minimum(leaves[..., 1:], leaves[..., :1] - leaves[..., 1:]).sum(
            (1, 2, 3)
        )
        self.assertEqual(errors.tolist(), [0, 40, 40, 40, 0])
        for state, correct in zip(p, answer, strict=True):
            observe = Mock(side_effect=state.__getitem__)

            traces, tallies, choices = policy.diagnose(
                trees, leaves, prior, 1 - state, observe
            )
            self.assertEqual(traces[0, :, 0].tolist(), [3, 4 if state[3] else 1])
            visited = [call.args[0] for call in observe.call_args_list]
            self.assertEqual(visited, traces[:, :, 0].ravel().tolist())
            self.assertEqual(traces.shape, (5, 2, 2))
            for j, path in enumerate(traces):
                self.assertNotEqual(path[0, 0], path[1, 0])
                self.assertEqual(path[:, 1].tolist(), state[path[:, 0]].tolist())
                self.assertEqual(tallies[j].tolist(), tally(p, y, w, path))
            np.testing.assert_array_equal(traces[0], traces[4])
            np.testing.assert_array_equal(choices[0], [correct] * 5)

    def test_ties_and_all_controls(self):
        p, w = matrix(), np.ones(32, np.int64)
        trees, leaves, prior = policy.learn(p, p.copy(), w)
        self.assertEqual(
            policy.ARMS,
            (
                "adaptive",
                "fixed",
                "greedy",
                "balanced",
                "direct",
                "history",
                "old",
                "zero",
                "abstain",
            ),
        )
        np.testing.assert_array_equal(trees, [[0, 1, 1]] * 5)
        old = [0, 1, 1, 0, 1]

        def observe(index):
            return {0: True, 1: np.bool_(False)}[index]

        traces, counts, bits = policy.diagnose(trees, leaves, prior, old, observe)
        self.assertEqual(traces.dtype, np.int8)
        self.assertEqual(counts.dtype, np.int64)
        self.assertEqual(bits.dtype, np.int8)
        np.testing.assert_array_equal(traces, [[[0, 1], [1, 0]]] * 5)
        np.testing.assert_array_equal(
            counts,
            [[8, 8, 0, 4, 4, 4]] * 5
            + [
                [32, 16, 16, 16, 16, 16],
                [1, *old],
                [1, 0, 0, 0, 0, 0],
                [2, 1, 1, 1, 1, 1],
            ],
        )
        np.testing.assert_array_equal(
            bits, [[1, 0, -1, -1, -1]] * 5 + [[-1] * 5, old, [0] * 5, [-1] * 5]
        )

    def test_weighted_plans_and_all_leaves(self):
        rng = np.random.default_rng(294)
        for _ in range(3):
            p = rng.permutation(matrix())
            y = rng.integers(0, 2, p.shape, dtype=np.int8)
            w = rng.integers(1, 31, 32, dtype=np.int64)
            trees, leaves, prior = policy.learn(p, y, w)
            np.testing.assert_array_equal(trees, plans(p, y, w))
            np.testing.assert_array_equal(prior, tally(p, y, w))
            for j, (a, b, c) in enumerate(trees):
                np.testing.assert_array_equal(leaves[j].sum((0, 1)), prior)
                for x, z in product(range(2), repeat=2):
                    expected = tally(p, y, w, [(a, x), (c if x else b, z)])
                    self.assertEqual(leaves[j, x, z].tolist(), expected)
                    votes = [
                        0 if 2 * v < expected[0] else 1 if 2 * v > expected[0] else -1
                        for v in expected[1:]
                    ]
                    self.assertEqual(policy.decide(leaves[j, x, z]).tolist(), votes)

    def test_history_deletion_correction_and_restoration(self):
        rng = np.random.default_rng(2941)
        p = rng.permutation(matrix())
        y = rng.integers(0, 2, p.shape, dtype=np.int8)
        history = p[[7, 4, 7, 12, 3, 18, 18]]
        self.assertEqual(policy.signature([1, 1, 0, 0, 1]), 19)
        weights = policy.frequency(p, history)
        self.assertEqual(weights.sum(), len(history) + 32)
        self.assertEqual(weights[7], 3)
        original = policy.learn(p, y, weights)
        corrected = history.copy()
        corrected[0] ^= 1
        for removed, added, current in (
            (history[0], None, history[1:]),
            (None, corrected[0], corrected),
            (corrected[0], history[0], history),
        ):
            for row, change in ((removed, -1), (added, 1)):
                if row is not None:
                    weights[(p == row).all(axis=1)] += change
            fresh = policy.frequency(p, current)
            np.testing.assert_array_equal(weights, fresh)
            incremental = policy.learn(p, y, weights)
            rebuilt = policy.learn(p, y, fresh)
            for x, other in zip(incremental, rebuilt, strict=True):
                np.testing.assert_array_equal(x, other)
        for x, saved in zip(incremental, original, strict=True):
            np.testing.assert_array_equal(x, saved)

    def test_rejections(self):
        p = matrix()
        with self.assertRaises(ValueError):
            policy.frequency(np.zeros_like(p), p)
        with self.assertRaises(ValueError):
            policy.signature([0, 1, 2, 1, 0])
        for bad in (np.zeros(32, int), np.ones(32), np.full(32, 4097)):
            with self.assertRaises(ValueError):
                policy.learn(p, p, bad)
        for row in ([0] * 6, [1, 2, 0, 0, 1, 1], [1, 0, 0, -1, 0, 0]):
            with self.assertRaises(ValueError):
                policy.decide(np.array(row))
        trees, leaves, prior = policy.learn(p, p, np.ones(32, int))
        for replies in ([2], [0, -1], [1.0]):
            observe = Mock(side_effect=replies)
            with self.assertRaises(ValueError):
                policy.diagnose(trees, leaves, prior, p[0], observe)
            self.assertEqual(observe.call_count, len(replies))
        trees[0, 1] = trees[0, 0]
        with self.assertRaises(ValueError):
            policy.diagnose(trees, leaves, prior, p[0], lambda _: 0)
