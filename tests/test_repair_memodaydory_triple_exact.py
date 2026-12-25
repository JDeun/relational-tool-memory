"""Tiny invented binary probes independent of any file format or tool."""

import unittest
from itertools import product

from rtm_repair_memodaydory_triple_exact import values


def _two_steps(probes, targets):
    # A dummy constant column means no query. Enumerate every depth-two
    # transcript, even trees that repeat a probe or never split.
    augmented = [tuple(row) + (0,) for row in probes]
    scores = {"adaptive": (0, 0, 0), "fixed": (0, 0, 0)}
    for a, b, c in product(range(len(augmented[0])), repeat=3):
        leaves = {}
        for row, answer in zip(augmented, targets, strict=True):
            first = row[a]
            second = row[(b, c)[first]]
            leaves.setdefault((first, second), []).append(answer)
        resolved = identified = 0
        for labels in leaves.values():
            identified += int(len(labels) == 1)
            for column in zip(*labels, strict=True):
                if len(set(column)) == 1:
                    resolved += len(labels)
        result = (resolved, identified, len(leaves))
        scores["adaptive"] = max(scores["adaptive"], result)
        if b == c:
            scores["fixed"] = max(scores["fixed"], result)
    return scores


class TripleExactTest(unittest.TestCase):
    def test_branching_and_depth_limits(self):
        p = [(0, 0, 0), (0, 1, 0), (1, 0, 0), (1, 0, 1)]
        y = [(0, 0), (0, 1), (1, 0), (1, 1)]
        self.assertEqual(values(p, y, 0), {"adaptive": (0, 0, 1), "fixed": (0, 0, 1)})
        self.assertEqual(values(p, y, 1), {"adaptive": (4, 0, 2), "fixed": (4, 0, 2)})
        self.assertEqual(values(p, y, 2), {"adaptive": (8, 4, 4), "fixed": (6, 2, 3)})
        self.assertEqual(values(p, y, 4), {"adaptive": (8, 4, 4), "fixed": (8, 4, 4)})

    def test_full_two_step_enumeration(self):
        p = [(0, 0, 1), (0, 0, 0), (0, 1, 0), (1, 0, 0), (1, 1, 1)]
        for bits in product((False, True), repeat=5):
            targets = [(b, i % 2, True) for i, b in enumerate(bits)]
            expected = _two_steps(p, targets)
            self.assertEqual(values(p, targets, 2), expected)
            self.assertEqual(values(p[::-1], targets[::-1], 2), expected)

    def test_lexicographic_ties(self):
        # Constant targets make all probes equal on the first objective.
        y = [[1]] * 4
        for mode in ("adaptive", "fixed"):
            self.assertEqual(values([[0], [0], [1], [1]], y, 1)[mode], (4, 0, 2))
            self.assertEqual(
                values([[0, 0], [0, 0], [1, 0], [1, 1]], y, 1)[mode], (4, 1, 2)
            )

    def test_duplicate_and_empty_probes(self):
        for mode in ("adaptive", "fixed"):
            self.assertEqual(values([[]], [[1, 0, 0]], 4)[mode], (3, 1, 1))
            self.assertEqual(values([[], []], [[1, 0], [1, 1]], 4)[mode], (2, 0, 1))
            self.assertEqual(
                values([[1], [1], [0]], [[1, 0], [1, 1], [0, 1]], 3)[mode], (4, 1, 2)
            )
            self.assertEqual(values([[0, 0]] * 3, [[1]] * 3, 4)[mode], (3, 0, 1))

    def test_invalid_inputs(self):
        for budget in (True, 1.0, -1, 5, None):
            with self.assertRaises(ValueError):
                values([[0]], [[1]], budget)
        for p, y in (
            ([], []),
            ([[0]], []),
            ([[0]], [[]]),
            ([[0]], [[2]]),
            ([[0], [1, 0]], [[1], [1]]),
            ([[1], [0]], [[1], [1, 0]]),
            ([[0.5]], [[1]]),
            ([[-1]], [[0]]),
            ([[0]] * 12, [[1]] * 12),
            ([[0] * 11], [[1]]),
            (None, [[1]]),
        ):
            with self.assertRaises(ValueError):
                values(p, y, 2)


if __name__ == "__main__":
    unittest.main()
