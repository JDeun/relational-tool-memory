"""Construct synthetic probe tables directly from candidate starts."""

import unittest
from itertools import product

from research.evaluations.rtm_overlap_bound import _limits, _partitions, _prior, verify


def _catalog():
    return {
        tag: [
            {
                "hits": [int(start == i) for start in starts for i in range(7)],
                "labels": [int(1 <= start <= 4) for start in starts],
            }
            for starts in product(range(8), repeat=2)
        ]
        for tag in ("train", "A", "B")
    }


class OverlapBoundTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = verify(_catalog())

    def test_uniform(self):
        self.assertEqual(
            self.result["uniform"],
            {
                "mass": 64,
                "joint_hist": [16] * 4,
                "none": 16,
                "one": 20,
                "fixed": 25,
                "adaptive": 25,
                "per_old": {"uniform": [16, 20, 25, 25]},
            },
        )

    def test_splits_and_accounting(self):
        members = set()
        for tag, expected in (("train", 32), ("A", 16), ("B", 16)):
            section = self.result[tag]
            table = section["per_old"]
            self.assertEqual(len(table), expected)
            self.assertTrue(members.isdisjoint(table))
            members.update(table)
            self.assertEqual(sum(section["joint_hist"]), 512 * expected)
            self.assertEqual(section["mass"], 512 * expected)
            for values in table.values():
                self.assertEqual(sorted(values), values)
                self.assertLessEqual(values[-1], 512)
            for i, metric in enumerate(("none", "one", "fixed", "adaptive")):
                self.assertEqual(section[metric], sum(row[i] for row in table.values()))
        self.assertEqual(members, set(map(str, range(64))))
        self.assertIn("2", self.result["A"]["per_old"])
        self.assertIn("12", self.result["B"]["per_old"])

    def test_bidirectional(self):
        for tag in ("train", "A", "B"):
            members = set(map(int, self.result[tag]["per_old"]))
            self.assertEqual(members, {8 * (i % 8) + i // 8 for i in members})

    def test_collisions_and_wraparound(self):
        self.assertEqual(_prior("train", 63), [1] * 63 + [449])
        moved = _prior("A", 6 * 8 + 7)
        self.assertEqual(moved[8 + 7], 129)
        self.assertEqual(moved[6 * 8 + 7], 257)
        self.assertEqual(moved[63], 65)

    def test_shift_weights(self):
        mass = _prior("B", 12)
        self.assertEqual(
            [mass[i] for i in (12, 60, 15, 20, 13, 21, 63)],
            [33, 145, 145, 33, 33, 17, 49],
        )

    def test_adaptive_advantage(self):
        # Probe 2 splits the worlds in half. Each possible reply needs a
        # different continuation, including one with a smaller index.
        labels = [0, 1, 2, 3]
        outcomes = [
            ([int(i == 0), 0, int(i >= 2), int(i == 3)] + [0] * 10, i) for i in labels
        ]
        self.assertEqual(_limits(_partitions(outcomes), labels, [1] * 4), [1, 2, 3, 4])

    def test_invalid_catalog(self):
        for name, key, idx, value in (
            ("A", "hits", 4, 1),
            ("B", "labels", 1, 1),
            ("train", "labels", 0, False),
        ):
            catalog = _catalog()
            catalog[name][0][key][idx] = value
            with self.assertRaises(ValueError):
                verify(catalog)
