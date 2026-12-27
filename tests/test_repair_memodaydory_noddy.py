"""Synthetic hand cases only, with no model, training or evaluation episodes."""

import unittest

import rtm_repair_memodaydory_noddy as n
import torch


class TestNoddy(unittest.TestCase):
    def test_partial_pairs(self):
        # Fixing either of two errors alone cannot restore the first pair.
        before = torch.tensor([False, False, True, True])
        after = ~before
        y = torch.ones_like(before)
        parity = torch.tensor([True, False, True, False])
        half = n.contrast(before, after, y, parity)
        self.assertEqual((half["fixed"], half["lost"]), (1, 1))
        self.assertEqual((half["pairs_before"], half["pairs_after"]), (1, 0))
        whole = n.contrast(before, after, y, y)
        self.assertEqual(whole["pairs_delta"], 0)
        self.assertEqual(whole["pairs_fixed"], 1)
        self.assertEqual(whole["best_delta"], 2)

    def test_separate_corrections(self):
        y = torch.ones(6, dtype=torch.bool)
        empty = torch.zeros_like(y)
        score = torch.tensor([-0.05, 0.2, -0.02, 0.01, 0.17, 0.4], dtype=torch.float64)
        initial = torch.tensor([False, True, True, False, False, True])
        corrected = torch.tensor([False, True, True, False, True, False])
        buy = torch.tensor([False, False, True, True, True, True])
        need = torch.tensor([False, False, True, True, False, False])
        row = n.diagnostics(initial, score, corrected, y, buy, need)
        self.assertEqual(row["inspection"]["delta"], 1)
        self.assertEqual(row["correction"]["delta"], -1)
        self.assertEqual(row["region"]["mixer"]["correction"]["fixed"], 1)
        self.assertEqual(row["region"]["skip"]["correction"]["lost"], 1)
        self.assertEqual(row["region"]["unchecked"]["correction"]["delta"], 0)
        self.assertEqual(
            [v["correction"]["n"] for v in row["margin"].values()], [2, 2, 2]
        )
        self.assertEqual(row["joint"]["unchecked"]["middle"]["inspection"]["n"], 1)
        with self.assertRaises(AssertionError):
            n.diagnostics(initial, score, corrected, y, empty, need)

    def test_separate_pass(self):
        good = {
            "mismatches": 0,
            "max_error": 1e-13,
            "rows": 2,
            "mixer": 1,
            "actual": 3,
            "scalar": 4,
        }
        self.assertTrue(n.passes(good))
        for k, v in (
            ("mismatches", 1),
            ("max_error", 1e-9),
            ("mixer", 2),
            ("actual", 4),
        ):
            self.assertFalse(n.passes({**good, k: v}))

    def test_weights(self):
        laws = [{"delta": int(i == 0), "max_error": 0} for i in range(8)]
        self.assertEqual(n.weighted(laws), {"delta": 27 / 64})
