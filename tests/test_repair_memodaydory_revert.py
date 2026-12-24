"""Synthetic bounds for switching complete groups of answers back to the base."""

import unittest
from itertools import product

import numpy as np
from rtm_repair_memodaydory_revert import bound


class RevertBound(unittest.TestCase):
    def test_nested_conflicts_and_strict_threshold(self):
        # The first two contexts cancel at different grouping levels. The
        # third has eight base-only successes. All other answers are wrong.
        difference = np.zeros(64, int)
        difference[:8] = [1, -1, 1, -1, 1, 1, -1, -1]
        difference[8:16] = [1] * 4 + [-1] * 4
        difference[16:24] = 1
        base, path = difference > 0, difference < 0
        self.assertEqual(
            bound(base, path, 16),
            {
                "upper": [24, 22, 20, 16],
                "gain": [16, 14, 12, 8],
                "minReplies": [9, 10, 12, None],
            },
        )
        self.assertEqual(bound(base, path, 8)["minReplies"], [1, 2, 4, 8])
        self.assertEqual(bound(base, path, 7)["minReplies"], [0] * 4)

    def test_context_choices_by_exhaustive_search(self):
        rng = np.random.default_rng(811)
        base = rng.random(64) < 0.6
        path = rng.random(64) < 0.45
        outcomes = []
        for choices in product((False, True), repeat=8):
            switched = np.repeat(choices, 8)
            hits = int(np.where(switched, base, path).sum())
            outcomes.append((hits, int(switched.sum())))
        upper = max(hits for hits, _ in outcomes)
        for threshold in range(65):
            result = bound(base, path, threshold)
            self.assertEqual(result["upper"][3], upper)
            self.assertEqual(result["gain"][3], upper - int(path.sum()))
            self.assertEqual(
                result["minReplies"][3],
                min(
                    (cost for hits, cost in outcomes if hits > threshold), default=None
                ),
            )
            self.assertEqual(result["upper"][0], int((base | path).sum()))
            self.assertEqual(result["upper"], sorted(result["upper"], reverse=True))

    def test_perfect_empty_and_identical(self):
        yes, no = np.ones(64, bool), np.zeros(64, bool)
        self.assertEqual(bound(yes, no, np.int64(63))["minReplies"], [64] * 4)
        self.assertEqual(bound(yes, no, 64)["minReplies"], [None] * 4)
        self.assertEqual(bound(no, yes, 63)["minReplies"], [0] * 4)
        self.assertEqual(bound(no, no, 0)["minReplies"], [None] * 4)
        self.assertEqual(bound(yes, yes, 64)["gain"], [0] * 4)

    def test_bad_layout_or_threshold(self):
        ok = np.zeros(64, bool)
        for bad in (ok[:-1], ok.reshape(8, 8), ok[:, None], ok.astype(np.int8)):
            for left, right in ((ok, bad), (bad, ok)):
                with self.assertRaises(ValueError):
                    bound(left, right, 20)
        for threshold in (-1, 65, 12.5, True):
            with self.assertRaises(ValueError):
                bound(ok, ok, threshold)
