"""Small binary matrices with repeated labels and branch-specific tests."""

import unittest
from itertools import product

from rtm_repair_memodaydory_cover_reference import depths


def _enumerate(probes, labels):
    """Check every depth-zero, one or two tree on three invented probes."""
    if len(set(labels)) == 1:
        return 0, 0

    def separated(transcripts):
        return all(
            labels[i] == labels[j] or transcripts[i] != transcripts[j]
            for i in range(len(probes))
            for j in range(i)
        )

    if not separated(probes):
        return None, None
    for column in zip(*probes, strict=True):
        if separated(column):
            return 1, 1
    adaptive = fixed = 3
    for a, left, right in product(range(3), repeat=3):
        transcripts = [(row[a], row[right if row[a] else left]) for row in probes]
        if separated(transcripts):
            adaptive = 2
            if left == right:
                fixed = 2
    return adaptive, fixed


class CoverDepthTest(unittest.TestCase):
    def test_unique_and_repeated_labels(self):
        probes = [(0, 0, 0), (0, 1, 0), (1, 0, 0), (1, 0, 1)]
        labels = list(product((0, 1), repeat=2))
        self.assertEqual(depths(probes, labels), (2, 3))
        self.assertEqual(depths(probes, [[0], [0], [1], [1]]), (1, 1))
        self.assertEqual(depths(probes, [[0], [1], [0], [1]]), (2, 2))
        self.assertEqual(depths(probes, [[True]] * 4), (0, 0))

    def test_indistinguishable_rows(self):
        probes = [[1, 0], [1, 0], [0, 1]]
        self.assertEqual(depths(probes, [[0], [1], [1]]), (None, None))
        self.assertEqual(depths(probes, [[0], [0], [1]]), (1, 1))
        self.assertEqual(depths([[0]], [[1] * 17]), (0, 0))

    def test_unbalanced_partitions(self):
        # Each probe isolates just one hypothesis. The information lower
        # bound of three cannot always be reached for five distinct labels.
        probes = [[int(i == j) for j in range(4)] for i in range(5)]
        self.assertEqual(depths(probes, probes), (4, 4))

    def test_all_binary_output_assignments(self):
        for probes in (
            [(0, 0, 0), (0, 1, 0), (1, 0, 0), (1, 0, 1), (1, 1, 1)],
            [(1, 1, 0), (1, 1, 0), (0, 0, 1), (1, 0, 0), (0, 0, 0)],
        ):
            for values in product((0, 1), repeat=len(probes)):
                labels = [(x,) for x in values]
                expected = _enumerate(probes, labels)
                self.assertEqual(depths(probes, labels), expected)
                self.assertEqual(depths(probes[::-1], labels[::-1]), expected)

    def test_reject_invalid(self):
        for p, y in (
            ([], []),
            ([[]], [[1]]),
            ([[0]], [[]]),
            ([[0]], [[1], [1]]),
            ([[0], [1, 0]], [[1], [1]]),
            ([[0], [1]], [[1], []]),
            (None, [[0]]),
            ([[True]], [[2]]),
            ([[-1]], [[0]]),
            ([[0.5]], [[1]]),
            ([[0] * 11], [[1]]),
            ([[0]] * 177, [[1]] * 177),
        ):
            with self.assertRaises(ValueError):
                depths(p, y)


if __name__ == "__main__":
    unittest.main()
