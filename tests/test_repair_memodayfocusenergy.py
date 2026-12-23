"""Synthetic long-interval GPU energy and fidelity tests for R9302."""

import unittest

import numpy as np
from rtm_repair_memodayfocusenergy_score import grade

eq = np.testing.assert_array_equal
ARMS = [6, 8, 7, 0, 0]


class FocusEnergy(unittest.TestCase):
    def setUp(self):
        scores = np.arange(3 * 10 * 2 * 64 * 4, dtype=float).reshape(3, 10, 2, 64, 4)
        scores = ((scores % 17) - 8) / 16
        scores[0, 6, 0, 0, 0] = -1e-4
        scores[0, 8, 0, 0, 0] = 0
        self.policy = {"scores": scores, "pred": (scores > 0).astype(np.int8)}
        self.prior = {"hits": np.arange(360, 390, dtype=np.int64).reshape(3, 10)}
        measured = np.stack([scores[0, ARMS]] * 4).astype(np.float32)
        rng = np.random.default_rng(930101)
        self.raw = {
            "repeats": np.array([65536, 65536, 4096, 4096, 4096], np.int64),
            "order": np.stack([rng.permutation(5) for _ in range(4)]),
            "wall": np.full((4, 5), 2_000_000_000, np.int64),
            "scores": measured,
            "pred": measured > 0,
        }
        # Each entry is energy per correct decision in units of 1/4096 mJ.
        # The original block (column 2) overlaps both groups intentionally.
        self.units = np.array(
            [
                [2, 7, 3, 19, 17],
                [3, 5, 14, 23, 18],
                [5, 6, 25, 22, 20],
                [4, 4, 8, 20, 21],
            ]
        )

    def evaluate(self):
        hits = self.prior["hits"][0, ARMS]
        delta = self.units * hits * (self.raw["repeats"] // 4096)
        counter = np.empty((4, 5, 2), np.int64)
        start = 2**38
        for i, order in enumerate(self.raw["order"]):
            for j in order:
                end = start + delta[i, j]
                counter[i, j] = start, end
                start = end + 91
        self.raw["counter"] = counter
        return grade(self.policy, self.prior, self.raw)

    def check_invalid(self, arm):
        result = self.evaluate()
        eq(result["valid"], np.arange(5) != arm)
        for key in ("batchMj", "energyMj", "span"):
            eq(result[key][arm], 0)
        self.assertEqual(bool(result["consistent"]), arm == 2)

    def test_two_seconds_and_score_tolerance_are_inclusive(self):
        self.raw["scores"][1, 0, 0, 0, 0] = 0
        result = self.evaluate()
        self.assertEqual(result["valid"].dtype, np.bool_)
        eq(result["valid"], np.ones(5, bool))
        self.assertTrue(result["consistent"])
        for key in ("batchMj", "energyMj", "span"):
            self.assertEqual(result[key].dtype, np.float64)
        energy = self.units / 4096
        eq(result["energyMj"], energy.mean(0))
        eq(result["batchMj"], energy.mean(0) * self.prior["hits"][0, ARMS])
        eq(result["span"], np.column_stack((energy.min(0), energy.max(0))))

    def test_one_short_interval_invalidates_an_entire_reader(self):
        self.raw["wall"][3, 4] -= 1
        self.check_invalid(4)

    def test_one_stalled_interval_is_not_averaged_away(self):
        self.units[2, 0] = 0
        self.check_invalid(0)

    def test_invalid_original_block_does_not_affect_four_way_comparison(self):
        self.units[1, 2] = 0
        self.check_invalid(2)

    def test_changed_decision_below_error_tolerance(self):
        self.raw["scores"][2, 1, 0, 0, 0] = 1e-6
        self.raw["pred"][2, 1, 0, 0, 0] = True
        self.check_invalid(1)

    def test_score_error_above_tolerance_with_unchanged_decision(self):
        self.raw["scores"][1, 0, 0, 0, 0] = -0.000201
        self.check_invalid(0)

    def test_each_direct_maximum_must_be_strictly_below_each_internal_minimum(self):
        baseline = self.units.copy()
        for direct in (0, 1):
            for internal in (3, 4):
                with self.subTest(direct=direct, internal=internal):
                    # One point of contact is enough even if means differ.
                    self.units = baseline.copy()
                    self.units[1, direct] = 12
                    self.units[0, internal] = 12
                    result = self.evaluate()
                    self.assertTrue(result["valid"].all())
                    self.assertFalse(result["consistent"])
