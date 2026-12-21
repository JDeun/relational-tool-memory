"""Synthetic tests for the paired forgetting-rate screen."""

import unittest
from unittest.mock import call, patch

import numpy as np
import rtm_repair_hazard_decision as decision


class HazardDecision(unittest.TestCase):
    def setUp(self):
        self.path = np.full((2, 2, 12, 5, 2, 2, 16, 5), 0.5)

    def test_period_selection_guards_and_equal_damage_weights(self):
        # Ignore the first three columns and the inapplicable fourth or fifth.
        p = self.path[0, 1]
        p[0, ..., :3] = 0
        p[0, :2, ..., 4] = 0
        p[0, 2:, ..., 3] = 0
        p[0, 0, 0, ..., 3] = 0.8
        p[0, 0, 1, ..., 3] = 0.4
        p[0, 1, ..., 3] = 0.7
        p[0, 2, ..., 4] = 0.8
        p[0, 3, ..., 4] = 0.3
        p[0, 4, ..., 4] = 0.9
        p[2, ..., 3] = 0.6
        p[5, ..., 4] = 0.4
        p[11] = 0.62
        with patch.object(decision, "REPS", 40):
            out = decision.summarize(self.path)
        self.assertEqual(out["rate"].shape, (2, 2, 12, 5, 5))
        self.assertEqual(out["interval"].shape, (2, 2, 2, 11, 5, 5))
        self.assertEqual(out["best"][0, 1], 11)
        self.assertEqual(out["best"][1, 0], 1)
        self.assertAlmostEqual(out["macro"][0, 1, 0], 0.66)
        self.assertAlmostEqual(out["advantage"][0, 1], 0.04)
        np.testing.assert_allclose(
            out["guard"][0, 1], [0, 0.1, 0.4, -0.1, 0.5], atol=1e-14
        )
        np.testing.assert_allclose(out["predictionEffect"][0, 1], [0.15, 0.35, 0.16])
        np.testing.assert_allclose(out["lead"][0, 1, 10, 1, 3], 0.08)
        for point, band in (
            ("lead", "interval"),
            ("guard", "guardInterval"),
            ("advantage", "advantageInterval"),
            ("predictionEffect", "predictionInterval"),
        ):
            for bound in out[band]:
                np.testing.assert_allclose(bound, out[point], atol=1e-14)

    def test_best_reselected_per_draw_after_scenario_averaging(self):
        x = np.tile([0.25, 0.75], 8)[:, None]
        # Two opposite path profiles tie at the observed maximum. Their
        # bootstrap maximum can only outperform the learned score.
        self.path[:, :, 1] = x
        self.path[:, :, 11] = 1 - x
        # h0 is always tied after averaging C and E, despite wide cell bands.
        self.path[:, :, 2, 2] = x
        self.path[:, :, 2, 4] = 1 - x
        # h64 has offsetting damage responses within the very same path.
        self.path[:, :, 5, :, 0] = x
        self.path[:, :, 5, :, 1] = 1 - x
        # The two populations must be sampled independently.
        self.path[:, :, 4, :, :, 0] = x
        self.path[:, :, 4, :, :, 1] = 1 - x
        out = decision.summarize(self.path)
        np.testing.assert_array_equal(out["advantage"], 0)
        self.assertTrue((out["advantageInterval"][0] < 0).all())
        np.testing.assert_array_equal(out["advantageInterval"][1], 0)
        np.testing.assert_array_equal(out["predictionInterval"][..., 1], 0)
        np.testing.assert_array_equal(out["interval"][..., 4, :, :], 0)
        self.assertTrue((out["interval"][1, ..., 3, :, :] > 0).all())
        np.testing.assert_array_equal(
            out["interval"][:, :, 0], out["interval"][:, :, 1]
        )
        np.testing.assert_array_equal(
            out["guardInterval"][..., 2:], out["interval"][..., 4, 2:, 4]
        )

    def test_all_thresholds_inclusive_except_positive_lower_bound(self):
        adv = np.full((2, 2), 0.003)
        band = np.stack([adv - 0.002, adv + 0.002])
        guard = np.full((2, 2, 5), -0.003)
        effects = np.broadcast_to([0.0, 0.1, -0.1], (2, 2, 3))
        out = decision.decide(adv, band, guard, effects)
        self.assertTrue(out["screen"])
        np.testing.assert_array_equal(out["predictions"], effects > 0)
        for panel, model in np.ndindex(2, 2):
            weak = adv.copy()
            weak[panel, model] -= 1e-7
            self.assertFalse(decision.decide(weak, band, guard, effects)["screen"])
            lower = band.copy()
            lower[0, panel, model] = 0
            self.assertFalse(decision.decide(adv, lower, guard, effects)["screen"])
            for j in range(5):
                broken = guard.copy()
                broken[panel, model, j] -= 1e-7
                fail = decision.decide(adv, band, broken, effects)
                self.assertFalse(fail["screen"])
                self.assertFalse(fail["modelPass"][panel, model])
                self.assertEqual(fail["modelPass"].sum(), 3)
        with self.assertRaises(ValueError):
            decision.decide(adv, band[::-1], guard, effects)

    def test_pinned_verification_and_full_restoration_required(self):
        pins = {6813: "action", 6814: "score", 6815: "audit"}
        audit = {"passed": np.asarray(True), "restored": np.ones((2, 2), bool)}
        self.path[:, :, 0] = 0.504
        with (
            patch.object(decision, "PINS", pins),
            patch.object(
                decision.io, "load", side_effect=[audit, {"path": self.path}]
            ) as load,
        ):
            meta, out = decision.report()
        self.assertTrue(out["screen"])
        self.assertEqual(meta["seed"], 681206)
        self.assertEqual(meta["replicates"], 10_000)
        self.assertEqual(
            load.call_args_list,
            [
                call(decision.src.file(6815, "verify"), "audit"),
                call(decision.src.file(6814, "score"), "score"),
            ],
        )
        for bad in (
            {},
            {**audit, "passed": False},
            {**audit, "restored": [True, False]},
            {**audit, "restored": np.ones(0, dtype=bool)},
        ):
            with (
                patch.object(decision, "PINS", pins),
                patch.object(decision.io, "load", return_value=bad) as load,
                self.assertRaises(ValueError),
            ):
                decision.report()
            load.assert_called_once()
        with self.assertRaises(ValueError):
            decision.summarize(self.path[..., :-1])
        with self.assertRaises(ValueError):
            decision.summarize(self.path * np.nan)
