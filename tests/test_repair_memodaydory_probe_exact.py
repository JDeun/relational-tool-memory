"""Hand-built traces and exhaustive prediction-vector checks."""

import unittest
from itertools import product

from rtm_repair_memodaydory_probe_exact import plans, summarize


def _fixture():
    probes = [
        (0, 0, 1, 1, 0),
        (0, 1, 1, 0, 0),
        (1, 1, 0, 0, 0),
        (1, 1, 1, 1, 0),
        (0, 0, 1, 1, 0),
    ]
    targets = [
        (1, 0, 0, 0, 1),
        (0, 0, 0, 0, 1),
        (1, 1, 0, 0, 1),
        (1, 0, 1, 0, 0),
        (0, 1, 0, 1, 0),
    ]
    return probes, targets, [3, 5, 2, 0, 3]


def _brute(probes, targets, mass, tree):
    first, *next_index = tree
    loss = 0
    for a, b in product(range(2), repeat=2):
        indices = [
            i for i, p in enumerate(probes) if p[first] == a and p[next_index[a]] == b
        ]
        # Exhaust all 32 joint predictions independently in each leaf.
        loss += min(
            sum(mass[i] for i in indices for j in range(5) if targets[i][j] != guess[j])
            for guess in product((0, 1), repeat=5)
        )
    return loss


class TestExactProbes(unittest.TestCase):
    def test_all_trees_and_row_permutation(self):
        inputs = _fixture()
        answer = plans(*inputs)
        self.assertEqual(len(answer), 80)
        self.assertEqual(answer, plans(*(rows[::-1] for rows in inputs)))
        for first in range(5):
            others = set(range(5)) - {first}
            for left, right in product(others, repeat=2):
                tree = (first, left, right)
                self.assertIs(type(answer[tree]), int)
                self.assertEqual(answer[tree], _brute(*inputs, tree))
        self.assertEqual(answer[0, 1, 1], 12)

    def test_branching_helps(self):
        probes = [[0, 0, 0, 0, 0], [0, 1, 0, 0, 0], [1, 0, 0, 0, 0], [1, 0, 1, 0, 0]]
        values = plans(probes, [[0] * 5, [1] * 5, [0] * 5, [1] * 5], [2, 3, 4, 5])
        self.assertEqual(values[0, 1, 2], 0)
        self.assertEqual(values[0, 1, 1], 20)
        self.assertEqual(values[0, 2, 2], 10)
        self.assertEqual(values[0, 2, 1], 30)

    def test_leaf_summaries(self):
        inputs = _fixture()
        self.assertEqual(summarize(*inputs, ()), (13, (5, 5, 0, 3, 10)))
        self.assertEqual(summarize(*inputs, ((0, 0),)), (11, (3, 3, 0, 3, 8)))
        for obs in (((0, 0), (1, 0)), ((1, False), (0, False))):
            self.assertEqual(summarize(*inputs, obs), (6, (3, 3, 0, 3, 3)))
        for obs in (((4, 1),), ((0, 1), (2, 1))):
            self.assertEqual(summarize(*inputs, obs), (0, (0, 0, 0, 0, 0)))

    def test_one_row_and_tie_at_max_mass(self):
        probes = [[False] * 5]
        labels = [[True] * 5]
        self.assertEqual(set(plans(probes, labels, [4096]).values()), {0})
        self.assertEqual(
            set(plans(probes * 2, labels + [[False] * 5], [4096] * 2).values()), {20480}
        )

    def test_reject_invalid_observations(self):
        for obs in (
            ((0, 0), (0, 1)),
            ((1, 1), (1, 1)),
            ((1, 1), (2, 1), (3, 0)),
            ((-1, 1),),
            ((5, 1),),
            ((2, -1),),
            ((0, 2),),
            ((1,),),
            ((True, 0),),
            (1, 1),
        ):
            with self.assertRaises(ValueError):
                summarize(*_fixture(), obs)

    def test_reject_invalid_traces(self):
        p, y, w = _fixture()
        invalid = [
            ([], [], []),
            (p, y, w[:-1]),
            (p[:-1], y, w),
            (p, y[:-1], w),
            (p, y, [0] * 5),
            (p, y, [4097] * 5),
            (p, y, [-1] * 5),
            (p, y, [1.0] * 5),
            ([[0] * 4] * 5, y, w),
            (p, [[1] * 6] * 5, w),
            ([[2] * 5] * 5, y, w),
            (p, [[-1] * 5] * 5, w),
        ]
        for inputs in invalid:
            with self.assertRaises(ValueError):
                plans(*inputs)
            with self.assertRaises(ValueError):
                summarize(*inputs, ())


if __name__ == "__main__":
    unittest.main()
