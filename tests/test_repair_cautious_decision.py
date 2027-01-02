"""Synthetic joint and exchange criteria for R6782."""

import unittest
from unittest.mock import call, patch

import numpy as np
import rtm_repair_cautious_decision as decision


class CautiousDecision(unittest.TestCase):
    def setUp(self):
        fresh = np.zeros((2, 2, 5, 7, 4, 2, 4))
        fresh[..., 0] = 0.57
        fresh[:, :, 0, 1, :2, :, 0] = 0.60
        fresh[:, :, 0, 2:7, :2, :, 0] = 0.59
        fresh[:, :, 0, 1, :2, :, 1] = 0.01
        fresh[:, :, 0, 1, 2:, :, 1] = 0.25
        fresh[:, :, 2, 1, :2, :, 1] = 0.01
        table = np.zeros((2, 2, 5, 7, 4, 2, 2, 8, 8, 4))
        other = ~np.eye(8, dtype=bool)
        table[:, :, 0, 1, :2, ..., 2] = 0.001 * other
        table[:, :, 0, 1, :2, ..., 3] = 0.01 * other
        self.score = {
            "fresh": fresh,
            "correct": np.full((2, 3, 2, 2), 7),
            "ordinary": np.zeros((2, 5), dtype=int),
            "correct48": np.zeros((2, 2, 2), dtype=int),
            "table": table,
        }
        self.refresh_rewards()

    def refresh_rewards(self):
        t = self.score["table"]
        t[..., 0] = self.score["fresh"][..., 0, None, None, None]
        t[..., 1] = t[..., 0] - t[..., 2]

    def test_joint_thresholds_and_pinned_sources(self):
        pins = {6780: "score", 6781: "audit"}
        with (
            patch.object(decision, "PINS", pins),
            patch.object(decision.io, "load", side_effect=[{}, self.score]) as load,
        ):
            meta, result = decision.report()
        self.assertEqual(meta["run"], 6782)
        self.assertEqual(meta["gates"], ("cautious", "lexical", "ridge", "on", "off"))
        self.assertEqual(
            load.call_args_list,
            [
                call(decision.src.file(6781, "verify"), "audit"),
                call(decision.src.file(6780, "score"), "score"),
            ],
        )
        self.assertTrue(result["screen"])
        self.assertTrue(result["calibrationScreen"])
        self.assertTrue(result["textPass"].all())
        np.testing.assert_allclose(result["directLead"][:, :, :2], 0.01)
        np.testing.assert_allclose(result["swapWorst"][:, :, 0, 1, 0], 0.001)
        np.testing.assert_array_equal(result["predictions"], False)

    def test_exchange_extremes_survive_neither_seed_nor_model_averaging(self):
        # One matching out of 105 can violate a limit even under a good mean.
        paired = np.equal.outer(np.arange(8), np.arange(8) ^ 1)
        t = self.score["table"]
        t[0, 1, 0, 1, :2, ..., 3] = paired * 0.011
        t[1, 0, 0, 1, :2, ..., 2] = (~np.eye(8, dtype=bool) & ~paired) * 0.003
        self.refresh_rewards()
        out = decision.decide(**self.score)
        self.assertTrue(out["gateModelPass"].all())
        self.assertLess(out["swapMean"][0, 1, 0, 1, 3], 0.01)
        self.assertGreater(out["swapMean"][1, 0, 0, 1, 2], 0.001)
        np.testing.assert_array_equal(out["textPass"], [False, True])
        np.testing.assert_array_equal(out["swapCheck"][0, 1], [True, False])
        np.testing.assert_array_equal(out["swapCheck"][1, 0], [False, True])
        self.assertFalse(out["calibrationPass"].any())
        self.assertFalse(out["screen"])

    def test_same_gate_direct_and_empty_controls_and_new_predictions(self):
        f = self.score["fresh"]
        f[0, 0, 0, 5, 1, 1, 0] = 0.591
        f[1, 1, 0, 6, 0, 0, 0] = 0.591
        f[1, :, 2, 1, :2, :, 1] = 0.02
        self.refresh_rewards()
        out = decision.decide(**self.score)
        self.assertTrue(out["calibrationScreen"])
        self.assertAlmostEqual(out["directLead"][0, 0, 1, 1], 0.009)
        self.assertFalse(out["superiorityPass"].any())
        self.assertFalse(out["screen"])
        np.testing.assert_array_equal(out["predictions"], [True, False, True])
        self.score["correct"][1, 0, 0, 1] = 6
        self.assertFalse(decision.decide(**self.score)["predictions"][1])
        self.score["correct"][0, 0, 1, 0] = 6
        out = decision.decide(**self.score)
        np.testing.assert_array_equal(out["predictions"], [True, True, True])
        self.assertFalse(out["calibrationPass"].any())

    def test_loss_ordinary_counts_and_inconsistent_tables(self):
        self.score["fresh"][0, 1, 0, 1, 0, 1, 1] += 0.0001
        self.score["ordinary"][1, 0] = 1
        out = decision.decide(**self.score)
        np.testing.assert_array_equal(out["textPass"], [False, True])
        self.assertFalse(out["calibrationPass"].any())
        self.score["fresh"][0, 1, 0, 1, 0, 1, 0] += 0.001
        with self.assertRaises(AssertionError):
            decision.decide(**self.score)
        self.score["correct48"][1, 0, 0] = 9
        with self.assertRaises(ValueError):
            decision.decide(**self.score)
