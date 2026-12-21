"""Synthetic checks for the paired trust handoff screen."""

import unittest
from unittest.mock import call, patch

import numpy as np
import rtm_repair_handoff_decision as decision


class HandoffDecision(unittest.TestCase):
    def setUp(self):
        self.exact = np.zeros((2, 4, 4, 4, 6, 12, 96, 2), dtype=bool)
        self.restored = np.ones((2, 4), dtype=bool)

    def test_first_task_excluded_and_both_services_count(self):
        self.exact[:, :, :, 0] = True
        self.exact[0, 0, 0, 1, :, :, 0, 0] = True
        self.exact[0, 0, 1, 3, :, :, -1, :] = True
        self.exact[1, 1, 2, 1:] = True
        self.exact[1, 2, 3, 1:, :, :, :, 1] = True
        self.exact[1, 3, 3, 1:] = True
        result = decision.summarize(self.exact)
        self.assertEqual(result["level"].shape, (2, 4, 2, 6, 12))
        self.assertEqual(result["interval"].shape, (2, 2, 4, 2))
        np.testing.assert_array_equal(
            result["orderRate"][0, 0], [1 / 576, 2 / 576, 0, 0]
        )
        np.testing.assert_array_equal(result["rate"][0, 0], [3 / 1152, 0])
        np.testing.assert_array_equal(result["rate"][0, 1:], 0)
        np.testing.assert_array_equal(
            result["center"][1, :, 1], [-0.5, -0.25, -0.5, 0.25]
        )
        np.testing.assert_allclose(result["path"].mean((-1, -2)), result["center"])
        for bound in result["interval"]:
            np.testing.assert_array_equal(bound, result["center"])

    def test_pairing_across_orders_and_controls_within_library(self):
        # Half and carry have identical paired sums but different order effects.
        self.exact[:, 0, 0, 1:, :, :6] = True
        self.exact[:, 1, 1, 1:, :, :6] = True
        self.exact[:, 2, 2:, 1:, :3] = True
        out = decision.summarize(self.exact)
        band = out["interval"]
        np.testing.assert_array_equal(band[:, :, 0, 0], 0)
        np.testing.assert_array_equal(band[:, :, 1, 1], -0.5)
        np.testing.assert_array_equal(band[:, :, 1, 0], band[:, :, 3, 0])
        self.assertTrue((band[0, :, 1, 0] < 0.25).all())
        self.assertTrue((band[1, :, 1, 0] > 0.25).all())

    def test_primary_gain_lower_bound_guardrails_and_repair(self):
        center = np.array(
            [[[-0.005, 0.005], [0.002, -0.005], [-0.3, -0.2], [0.007, -0.01]]] * 2
        )
        interval = np.stack([center - 0.001, center + 0.002])
        result = decision.decide(center, interval, self.restored)
        self.assertTrue(result["passed"])
        np.testing.assert_array_equal(result["predictions"], [[True, True, False]] * 2)
        for panel, control, group in np.ndindex(2, 2, 2):
            reduced = center.copy()
            reduced[panel, control, group] -= 1e-7
            out = decision.decide(reduced, interval, self.restored)
            self.assertFalse(out["passed"])
            self.assertTrue(out["panel"][1 - panel])
            self.assertEqual(out["predictions"][panel, 2], control == 1 and group == 0)
        for panel, group in np.ndindex(2, 2):
            band = interval.copy()
            band[0, panel, 1 - group, group] = 0
            out = decision.decide(center, band, self.restored)
            self.assertFalse(out["positive"][panel, group])
            self.assertFalse(out["passed"])
        for panel, order in np.ndindex(2, 4):
            missing = self.restored.copy()
            missing[panel, order] = False
            self.assertFalse(decision.decide(center, interval, missing)["passed"])
        with self.assertRaises(ValueError):
            decision.decide(center, interval, self.restored[:, 0])
        with self.assertRaises(ValueError):
            decision.decide(center, interval[::-1], self.restored)

    def test_pinned_verification_and_invalid_matches(self):
        with self.assertRaises(ValueError):
            decision.summarize(self.exact[:, :, :2])
        with self.assertRaises(ValueError):
            decision.summarize(self.exact.astype(np.int8))
        pins = {6784: "actions", 6785: "score", 6786: "audit"}
        with (
            patch.object(decision, "PINS", pins),
            patch.object(
                decision.io,
                "load",
                side_effect=[{}, {"restored": self.restored}, {"exact": self.exact}],
            ) as load,
        ):
            meta, out = decision.report()
        self.assertEqual(meta["seed"], 678325)
        self.assertEqual(meta["replicates"], 10_000)
        self.assertFalse(out["passed"])
        np.testing.assert_array_equal(out["predictions"], [[False, False, True]] * 2)
        self.assertEqual(
            load.call_args_list,
            [
                call(decision.src.file(6786, "verify"), "audit"),
                call(decision.src.file(6784, "predict"), "actions"),
                call(decision.src.file(6785, "score"), "score"),
            ],
        )
