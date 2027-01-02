"""Synthetic CPU timing and paired-score tests without experiment assignments."""

import json
import unittest
from unittest.mock import patch

import numpy as np

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    import rtm_repair_memodaydory_compactcost as cost
    import rtm_repair_memodaydory_pairscore as pairscore


@unittest.skipIf(torch is None, "requires torch")
class CompactCost(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(1031)
        constant = rng.permutation(np.arange(8) % 2)
        flip = rng.integers(2, size=(8, 2))
        layout = rng.permutation(32).reshape(8, 4)
        order = np.stack([rng.permutation(7) for _ in range(8)])
        self.enterContext(
            patch.object(pairscore, "design", return_value=(constant, flip, layout))
        )
        self.enterContext(patch.object(pairscore, "schedule", return_value=order))

        # Build each synthetic margin directly in measured batch order.
        self.layout = layout
        margins = np.empty((8, 4, 2), np.float32)
        for batch, pair in np.ndindex(8, 4):
            ctx, offset = divmod(layout[batch, pair], 4)
            if offset >= 2:
                margins[batch, pair] = 1 if constant[ctx] == 0 else -1
            else:
                margins[batch, pair] = -1
                margins[batch, pair, flip[ctx, 0]] = 1
        self.previous = {
            "scores": np.tile(margins, (7, 1, 1, 1)),
            "order": order,
            "ns": np.full((7, 8), 3_000_000_000, np.int64),
            "peak": np.full((7, 8), 1024, np.int64),
            "baseline": np.full((7, 8), 768, np.int64),
        }
        self.raw = {
            "scores": np.tile(margins, (2, 4, 1, 1, 1)),
            "ns": np.full((2, 4, 8), 2_000_000_000, np.int64),
        }
        self.raw["ns"][1] //= 2

    def report(self):
        result = cost.metrics(self.raw, self.previous)
        # Keep strict JSON round-tripping part of the contract for null costs.
        return json.loads(json.dumps(result, allow_nan=False))

    def test_same_sign_and_all_faster(self):
        self.raw["scores"][1] *= 1.0001
        result = self.report()
        for key, expected in (
            ("hits", 64),
            ("accuracy", 1),
            ("byType", 32),
            ("priorHits", 64),
            ("corrected", 0),
            ("harmed", 0),
            ("correctedVsPrior", 0),
            ("harmedVsPrior", 0),
            ("ratio", 2),
            ("wins", 8),
            ("p", 2 / 256),
            ("holm", 8 / 256),
        ):
            with self.subTest(key=key):
                np.testing.assert_array_equal(result[key], expected)
        np.testing.assert_array_equal(result["perCorrect"], [[0.25] * 4, [0.125] * 4])

    def test_flips_relative_to_both_references(self):
        # One conflict repaired; two invariant answers broken. An independent
        # earlier capture got the other side of the conflict wrong.
        conflict, invariant = (np.argwhere(self.layout == j)[0] for j in (0, 2))
        b, p = conflict
        self.previous["scores"][3, b, p, 1] *= -1
        self.raw["scores"][0, 3, b, p, 0] *= -1
        b, p = invariant
        self.raw["scores"][1, 3, b, p] *= -1
        result = self.report()
        self.assertEqual(result["corrected"], [0, 0, 0, 1])
        self.assertEqual(result["harmed"], [0, 0, 0, 2])
        self.assertEqual(result["correctedByType"][3], [1, 0])
        self.assertEqual(result["harmedByType"][3], [0, 2])
        self.assertEqual(result["priorHits"], [64, 64, 64, 63])
        for row, split in enumerate(([31, 32], [32, 30])):
            self.assertEqual(result["byType"][row][3], split)
            self.assertEqual(result["hits"][row][3], sum(split))
            self.assertEqual(result["accuracy"][row][3], sum(split) / 64)
            self.assertEqual(result["correctedVsPrior"][row][3], 1)
            self.assertEqual(result["harmedVsPrior"][row][3], row + 1)

    def test_no_correct_answer(self):
        self.raw["scores"][1, 0] *= -1
        result = self.report()
        self.assertEqual(result["hits"][1][0], 0)
        self.assertIsNone(result["perCorrect"][1][0])
        self.assertEqual(result["harmed"][0], 64)
        self.assertEqual(result["perCorrect"][0][0], 0.25)

    def test_ties_and_sign_permutations(self):
        self.raw["ns"][1] = self.raw["ns"][0]
        result = self.report()
        for key in ("ratio", "p", "holm"):
            np.testing.assert_array_equal(result[key], 1)
        np.testing.assert_array_equal(result["wins"], 0)
        np.testing.assert_array_equal(result["ties"], 8)
        self.assertEqual(cost.sign_flip([-1] * 8), 2 / 256)
        self.assertEqual(cost.sign_flip([0] * 8), 1)
        self.assertEqual(cost.sign_flip([1, -1] * 4), 1)
        self.assertEqual(cost.sign_flip([1] * 7 + [-7]), 1)
        self.assertEqual(cost.sign_flip([1, 2, 3, 0, 0, 0, 0, 0]), 2 / 8)
        # The two-sided tail includes all ties at |sum| = 6.
        self.assertEqual(cost.sign_flip([1] * 7 + [-1]), 18 / 256)
        np.testing.assert_allclose(
            cost.holm([1, 0.1, 2 / 256, 0.1]), [1, 0.3, 8 / 256, 0.3]
        )

    def test_invalid_captures(self):
        for key, value in (("scores", np.nan), ("ns", 0), ("ns", -1)):
            arr = self.raw[key].copy()
            arr.flat[0] = value
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                cost.metrics(self.raw | {key: arr}, self.previous)
        for bad in ([0] * 7, [1.5] * 8):
            with self.assertRaises(ValueError):
                cost.sign_flip(bad)
        for bad in ([0.5] * 3, [-0.1] * 4, [1.1] * 4, [np.nan] * 4):
            with self.assertRaises(ValueError):
                cost.holm(bad)

    def test_load_change_sensitivity(self):
        # At the transition, one unusual pair should affect the sum-weighted
        # comparison but not the paired median. Always drop both observations.
        ns = np.full((2, 4, 8), 200, np.int64)
        ns[1] = 100
        ns[0, :, 3] = 800
        ns[1, :, 3] = 1200
        changes = cost.timing_sensitivity(ns)
        np.testing.assert_allclose(changes["timeSavedByBlockPct"], [[50, -30, 50]] * 4)
        np.testing.assert_allclose(changes["medianPairedTimeSavedPct"], [50] * 4)
        np.testing.assert_allclose(changes["worstPairedTimeSavedPct"], [-50] * 4)
        gaps = np.asarray(changes["timeSavedWithoutBatchPct"])
        np.testing.assert_allclose(gaps[:, 3], 50)
        np.testing.assert_allclose(np.delete(gaps, 3, axis=1), 10)
        with self.assertRaises(ValueError):
            cost.timing_sensitivity(ns[:, :, :7])

    def test_per_correct_excluding_each_batch(self):
        ns = np.full((2, 4, 8), 1_000_000_000, np.int64)
        ns[1, 3, 0] = 5_000_000_000
        hits = np.ones((2, 4, 8), np.int64)
        hits[1, 3, 1:] = 0
        data = cost.removal_cost(ns, hits)["perCorrectExcludingBatch"]
        self.assertEqual(data[1][3], [None] + [11.0] * 7)
        self.assertEqual(data[0][3], [1.0] * 8)
        json.dumps(data, allow_nan=False)
        hits[0, 0, 0] = 9
        with self.assertRaises(ValueError):
            cost.removal_cost(ns, hits)

    def test_replay_restoration_and_nonmeasured_controls(self):
        from rtm_repair_memodaydory_compactreplay import compare

        saved = np.zeros((5, 7, 3, 3, 2, 4, 2, 32), dtype=bool)
        proposed = saved.copy()
        proposed[1, 3, 0, 1, 1, 1, 0, 5] = True
        with self.assertRaises(AssertionError):
            compare(saved, proposed)
        proposed[1, 3, 0, 1, 1, 3, 0, 5] = True
        report = compare(saved, proposed)
        self.assertEqual(report["changes"][1][3], 2)
        self.assertEqual(report["affectedHistories"][1][3], 1)
        proposed[1, 4] = True
        with self.assertRaises(AssertionError):
            compare(saved, proposed)
        with self.assertRaises(ValueError):
            compare(saved, proposed[:, :-1])
