"""Synthetic policy tables with actual in-memory repair calls."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_bridge_execute as replay


class TestRepairBridgeExecute(unittest.TestCase):
    def setUp(self):
        self.pair = np.array([2, 0, 1], dtype=np.int8)
        model, arm, item = np.indices((2, 9, 3))
        self.first = (arm + item) % 2 == 0
        self.buy = (model + arm + item) % 2 == 0

    def test_report_orientation_and_actual_outcomes(self):
        result = replay.execute(self.pair, self.first, self.buy)
        self.assertEqual(result["seen"].dtype, np.int8)
        self.assertEqual(result["initial"].dtype, np.bool_)
        self.assertEqual(result["success"].dtype, np.bool_)
        for fault, flipped in np.ndindex(2, 2):
            idx = (..., fault, flipped)
            self.assertTrue(np.array_equal(result["initial"][idx], self.first == fault))
            report = 1 if fault ^ flipped else -1
            np.testing.assert_array_equal(
                result["seen"][idx], np.where(self.buy, report, 0)
            )
            expected = np.where(self.buy, not flipped, self.first == fault)
            np.testing.assert_array_equal(result["success"][idx], expected)

    def test_dictionary_reconstructs_raw_receipts_even_when_flipped(self):
        result = replay.execute(self.pair, self.first, self.buy)
        text = result["text"]
        self.assertEqual(text.dtype.kind, "U")
        self.assertEqual(len(np.unique(text)), len(text))
        self.assertEqual(len(text), 4)
        for item, pair in enumerate(self.pair):
            message = replay.tools.run(int(pair), False, None)[1]
            for key, index in (("initial", "initialIndex"), ("success", "finalIndex")):
                ok = result[key][:, :, item]
                ids = result[index][:, :, item]
                self.assertTrue((ids >= 0).all())
                np.testing.assert_array_equal(text[ids], np.where(ok, "", message))
            indices = result["probeIndex"][:, :, item]
            bought = self.buy[:, :, item]
            self.assertTrue((indices[~bought] == -1).all())
            self.assertTrue((indices[bought] >= 0).all())
            self.assertTrue((text[indices[bought][:, 0, :]] == message).all())
            self.assertTrue((text[indices[bought][:, 1, :]] == "").all())

    def test_real_calls_only_for_purchased_probes(self):
        with patch.object(replay.tools, "run", wraps=replay.tools.run) as call:
            replay.execute(self.pair, self.first, self.buy)
        self.assertEqual(call.call_count, 4 * (2 * self.first.size + self.buy.sum()))
        self.buy[:] = False
        with patch.object(replay.tools, "run", wraps=replay.tools.run) as call:
            result = replay.execute(self.pair, self.first, self.buy)
        self.assertEqual(call.call_count, 8 * self.first.size)
        self.assertFalse(result["seen"].any())
        self.assertTrue((result["probeIndex"] == -1).all())
        np.testing.assert_array_equal(result["initialIndex"], result["finalIndex"])

    def test_invalid_inputs(self):
        for pair in (
            np.array([0, -1, 2]),
            np.array([0, 3, 2]),
            self.pair.astype(float),
        ):
            with self.assertRaises(ValueError):
                replay.execute(pair, self.first, self.buy)
        with self.assertRaises(ValueError):
            replay.execute(self.pair, self.first[:, :8], self.buy)
        with self.assertRaises(ValueError):
            replay.execute(self.pair, self.first, self.buy.astype(int))
