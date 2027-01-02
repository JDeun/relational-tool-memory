"""Synthetic independent recount checks. No corpora or model files are read."""

import random
import unittest

from rtm_hop_recount import CONDITIONS, check_counts, reference


class Recount(unittest.TestCase):
    def test_permutation_and_first_occurrence(self):
        record = {
            "question": "q",
            "tools": {
                "x": {"name": "Zinc"},
                "y": {"name": "aloe"},
                "z": {"name": "beach"},
            },
        }
        edges = {"q": (("x", "y"), ("y", "z"))}
        batch = [(record, f) for f in ("A", "A", "B")]
        targets, subsets = reference(batch, edges, 1)
        self.assertEqual(subsets, {"all": {0, 1, 2}, "primary": {0, 2}})
        rng = random.Random(508104002)
        expected = []
        for _ in range(3):
            for opts, key in [(["y", "z"], "y"), (["z", "x"], "z")]:
                rng.shuffle(opts)
                expected.append((opts.index(key), 2))
        self.assertEqual(targets, expected)

    def test_counts_and_tamper(self):
        subsets = {"all": {0, 1, 2}, "primary": {0, 2}}
        targets = [(0, 2)] * 6
        choices = {v: {"demo": [0, 1, 0, 0, 1, 0]} for v in CONDITIONS}
        counts = {
            "all": {
                v: {"demo": {"first": 2, "second": 2, "both": 1}} for v in CONDITIONS
            },
            "primary": {
                v: {"demo": {"first": 1, "second": 1, "both": 0}} for v in CONDITIONS
            },
        }
        self.assertEqual(check_counts(choices, counts, targets, subsets), 30)
        counts["primary"]["reordered"]["demo"]["both"] = 1
        with self.assertRaises(ValueError):
            check_counts(choices, counts, targets, subsets)
        counts["primary"]["reordered"]["demo"]["both"] = 0
        choices["bad"]["demo"][1] = 2
        with self.assertRaises(ValueError):
            check_counts(choices, counts, targets, subsets)
