"""Counterfactual inspection reports with actual held repair operations."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_window_execute as replay


class TestRepairWindowExecute(unittest.TestCase):
    def setUp(self):
        self.pair = np.array([2, 0, 1])
        method, regime, case = np.indices((3, 2, 3))
        self.first = (regime + case) % 2 == 0
        self.buy = (method + regime + case) % 2 == 0

    def test_no_unpurchased_reports_or_extra_calls(self):
        for bought in (self.buy, np.zeros_like(self.buy), np.ones_like(self.buy)):
            with patch.object(replay.tools, "run", wraps=replay.tools.run) as calls:
                out = replay.execute(self.pair, self.first, bought)
            self.assertEqual(calls.call_count, 4 * (self.first.size + bought.sum()))
            self.assertTrue((out["probeIndex"][~bought] == -1).all())
            self.assertTrue((out["seen"][~bought] == 0).all())
            self.assertTrue((out["probeIndex"][bought] >= 0).all())
            self.assertTrue((out["finalIndex"] >= 0).all())

    def test_failed_probe_and_flipped_report_remain_distinct(self):
        out = replay.execute(self.pair, self.first, self.buy)
        self.assertEqual(out["seen"].dtype, np.int8)
        self.assertEqual(out["success"].dtype, np.bool_)
        self.assertEqual(out["text"].dtype.kind, "U")
        self.assertEqual(len(out["text"]), len(np.unique(out["text"])))
        for fault, flip in np.ndindex(2, 2):
            idx = (..., fault, flip)
            report = 1 if fault ^ flip else -1
            np.testing.assert_array_equal(
                out["seen"][idx], np.where(self.buy, report, 0)
            )
            expected = np.where(self.buy, not flip, self.first == fault)
            np.testing.assert_array_equal(out["success"][idx], expected)
            raw = out["text"][out["probeIndex"][idx][self.buy]]
            self.assertTrue(((raw == "") == bool(fault)).all())
            np.testing.assert_array_equal(
                out["text"][out["finalIndex"][idx]] == "", expected
            )

    def test_paid_decision_uses_receipt_instead_of_hidden_side(self):
        # An opposite receipt at the operation boundary must reverse the decision.
        original = replay.tools.run
        count = 0

        def opposite_probe(pair, fault, fix):
            nonlocal count
            count += 1
            if count % 2:
                self.assertIs(fix, True)
                return original(pair, not fault, fix)
            return original(pair, fault, fix)

        with patch.object(replay.tools, "run", side_effect=opposite_probe):
            out = replay.execute(self.pair, self.first, np.ones_like(self.buy))
        self.assertFalse(out["success"][..., 0].any())
        self.assertTrue(out["success"][..., 1].all())

    def test_invalid_input(self):
        with self.assertRaises(ValueError):
            replay.execute([-1, 0, 1], self.first, self.buy)
        with self.assertRaises(ValueError):
            replay.execute(self.pair, self.first[:2], self.buy)
        with self.assertRaises(ValueError):
            replay.execute(self.pair, self.first, self.buy.astype(int))
