"""Tiny priced binary tests with synthetic labels and exact integer weights."""

import unittest

import numpy as np
from rtm_repair_memodaydory_commit_exact import solve, tree_count

HOLD = (-1, (-1, -1, -1, -1))


def _replay(tree, probes, labels, weights):
    weighted_loss = units = 0
    for probe, label, w in zip(probes, labels, weights, strict=True):
        node = tree
        used = set()
        cost = 0
        while node[0] != -1:
            j, zero, one = node
            if j in used:
                raise AssertionError("Repeated probe")
            used.add(j)
            cost += 2 if j in (1, 4) else 1
            node = one if probe[j] else zero
        if cost > 3:
            raise AssertionError("Path exceeded budget")
        units += w * cost
        for guess, truth in zip(node[1], label, strict=True):
            weighted_loss += w * (4 if guess == -1 else 16 * (guess != truth))
    return weighted_loss + units, units


class ExactCommitTest(unittest.TestCase):
    def test_structural_counts(self):
        # A cheap root has 11 choices for each child; an expensive root 4.
        self.assertEqual(tree_count("adaptive"), 1 + 3 * 11**2 + 2 * 4**2)
        self.assertEqual(tree_count("fixed"), 1 + 5 + 18 + 6)
        self.assertEqual(tree_count("none"), 1)
        with self.assertRaises(ValueError):
            tree_count("greedy")

    def test_branch_specific_choice_and_fixed_empty_leaves(self):
        p = [(0, 0, 0, 0, 0), (0, 0, 1, 0, 0), (1, 0, 0, 0, 0), (1, 0, 0, 1, 0)]
        y = [(0, 0, 0, 0), (0, 1, 0, 0), (1, 0, 0, 0), (1, 1, 0, 0)]
        w = [1] * 4
        a, b, c, d = [(-1, row) for row in y]
        adaptive = (0, (2, a, b), (3, c, d))
        fixed = (0, (2, (3, a, HOLD), (3, b, HOLD)), (2, (3, c, d), (3, HOLD, HOLD)))
        for method, tree, loss in (("adaptive", adaptive, 8), ("fixed", fixed, 12)):
            result = solve(p, y, w, method)
            self.assertEqual(result, (tree, loss, loss))
            self.assertEqual(result[1:], _replay(tree, p, y, w))
            self.assertEqual(solve(p[::-1], y[::-1], w, method), result)

    def test_terminal_tie_and_weighted_wrong(self):
        p = [[0] * 5] * 2
        y = [(0, 1, 1, 0), (1, 0, 1, 0)]
        for mode in ("none", "fixed", "adaptive"):
            self.assertEqual(solve(p, y, [3, 1], mode), ((-1, (-1, -1, 1, 0)), 32, 0))
            self.assertEqual(solve(p, y, [4, 1], mode), ((-1, y[0]), 32, 0))

    def test_unit_and_tree_tie_breaks(self):
        p = [(0, 0, 0, 0, 0), (1, 1, 1, 0, 0)]
        y = [(0, 0, 0, 0), (1, 0, 0, 0)]
        for method in ("adaptive", "fixed"):
            # Sixteen units of error tie the cheapest exact test. Prefer stop.
            self.assertEqual(solve(p, y, [15, 1], method), ((-1, y[0]), 16, 0))
            best = (0, (-1, y[0]), (-1, y[1]))
            self.assertEqual(solve(p, y, [14, 1], method), (best, 15, 15))

    def test_budget_excludes_two_expensive_probes(self):
        p = [(0, a, 0, 0, b) for a in (0, 1) for b in (0, 1)]
        y = [(a, b, 0, 0) for _, a, _, _, b in p]
        best = (1, (-1, (0, -1, 0, 0)), (-1, (1, -1, 0, 0)))
        for method in ("adaptive", "fixed"):
            self.assertEqual(solve(p, y, [1] * 4, method), (best, 24, 8))

    def test_numpy_and_unbounded_python_integers(self):
        p = np.zeros((2, 5), bool)
        y = np.array([[1] * 4, [0] * 4], dtype=np.int8)
        w = np.full(2, 2**62, dtype=np.int64)
        self.assertEqual(solve(p, y, w, "adaptive"), (HOLD, 2**67, 0))

    def test_invalid_inputs(self):
        p, y, w = [[0] * 5], [[0] * 4], [1]
        for args in (
            ([], [], []),
            (p, y, w * 2),
            (p, y * 2, w),
            (y, y, w),
            (p, p, w),
            (p, [[2] * 4], w),
            ([[0.5] * 5], y, w),
            (p, y, [0]),
            (p, y, [-1]),
            (p, y, [True]),
            (p, y, [2.0]),
        ):
            with self.assertRaises(ValueError):
                solve(*args, "fixed")


if __name__ == "__main__":
    unittest.main()
