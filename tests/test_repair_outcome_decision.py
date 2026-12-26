"""Synthetic time, pairing and adoption checks for R6811."""

import unittest
from unittest.mock import call, patch

import numpy as np
import rtm_repair_outcome_decision as decision


class OutcomeDecision(unittest.TestCase):
    def setUp(self):
        self.path = np.full((2, 2, 7, 4, 2, 2, 16, 3), 0.5)

    def test_periods_damage_averaging_and_registered_contrasts(self):
        # The extreme first C period must be excluded from both primary gains.
        self.path[0, 1, 0, 2, 0] = [0, 0.7, 0.6]
        self.path[0, 1, 0, 2, 1] = [0, 0.5, 0.6]
        self.path[0, 1, 3, 2] = [0.3, 0.4, 0.5]
        self.path[0, 1, 1, 0] = [0.6, 0.4, 0.8]
        self.path[0, 1, 0, 1] = [0.2, 0.6, 0.4]
        self.path[0, 1, 2, 1] = [0.2, 0.4, 0.3]
        self.path[0, 1, 3, 1] = [0.8, 0.1, 0.6]
        self.path[0, 1, 0, 3] = [0.1, 0.6, 0.5]
        self.path[0, 1, 5, 3] = [0.8, 0.6, 0.4]
        self.path[1, 0, 6] = 0.25
        with patch.object(decision, "REPS", 40):
            out = decision.summarize(self.path)
        self.assertEqual(out["lead"].shape, (2, 2, 6, 4, 5))
        self.assertEqual(out["interval"].shape, (2, 2, 2, 6, 4, 5))
        np.testing.assert_allclose(out["rate"][0, 1, 0, 2], [0, 0.6, 0.6, 0.4, 0.6])
        np.testing.assert_allclose(out["primary"][0, 1], [0.1, 0.15])
        np.testing.assert_allclose(out["guard"][0, 1], [-0.1, -0.1, 0.05])
        np.testing.assert_allclose(out["predictionEffect"][0, 1], [0.1, 0.05, 0.2])
        np.testing.assert_allclose(out["lead"][1, 0, 5], 0.25)
        for key, name in (
            ("lead", "interval"),
            ("primary", "primaryInterval"),
            ("guard", "guardInterval"),
            ("predictionEffect", "predictionInterval"),
        ):
            for bound in out[name]:
                np.testing.assert_allclose(bound, out[key], atol=1e-14)

    def test_common_paths_and_independent_populations(self):
        x = np.tile([0.25, 0.75], 8)
        self.path[:, :, 0, 2:4] = x[:, None]
        # Opposite damages and opposite period changes should cancel exactly.
        self.path[:, :, 4, 0, 0] = x[:, None]
        self.path[:, :, 4, 0, 1] = 1 - x[:, None]
        self.path[:, :, 3, 1, ..., 1] = x
        self.path[:, :, 3, 1, ..., 2] = 1 - x
        # The two populations need independently sampled path multiplicities.
        self.path[:, :, 1, 0, :, 0] = x[:, None]
        self.path[:, :, 1, 0, :, 1] = 1 - x[:, None]
        out = decision.summarize(self.path)
        np.testing.assert_array_equal(out["lead"], 0)
        np.testing.assert_array_equal(out["interval"][..., 3, 0, :], 0)
        np.testing.assert_array_equal(out["interval"][..., 2, 1, 4], 0)
        np.testing.assert_array_equal(out["predictionInterval"][..., 1], 0)
        np.testing.assert_array_equal(
            out["interval"][:, :, 0], out["interval"][:, :, 1]
        )
        self.assertTrue((out["guardInterval"][0, ..., 0] < 0).all())
        self.assertTrue((out["primaryInterval"][1] > 0).all())
        self.assertTrue((out["primaryInterval"][0] < 0).all())

    def test_every_threshold_binds_and_positive_lower_bound_is_strict(self):
        primary = np.broadcast_to([0.005, 0.01], (2, 2, 2)).copy()
        band = np.stack((primary - 0.001, primary + 0.001))
        guard = np.full((2, 2, 3), -0.005)
        effects = np.broadcast_to([0.005, -0.01, 0], (2, 2, 3))
        good = decision.decide(primary, band, guard, effects)
        self.assertTrue(good["screen"])
        np.testing.assert_array_equal(good["predictions"], effects > 0)
        for b, m, i in np.ndindex(2, 2, 2):
            score = primary.copy()
            score[b, m, i] -= 1e-6
            fail = decision.decide(score, band, guard, effects)
            self.assertFalse(fail["screen"])
            self.assertEqual(fail["modelPass"].sum(), 3)
            interval = band.copy()
            interval[0, b, m, i] = 0
            self.assertFalse(
                decision.decide(primary, interval, guard, effects)["screen"]
            )
        for b, m, i in np.ndindex(2, 2, 3):
            penalties = guard.copy()
            penalties[b, m, i] -= 1e-6
            fail = decision.decide(primary, band, penalties, effects)
            self.assertFalse(fail["screen"])
            self.assertFalse(fail["modelPass"][b, m])
        with self.assertRaises(ValueError):
            decision.decide(primary, band[::-1], guard, effects)

    def test_pinned_audit_precedes_grading_and_reject_incomplete_paths(self):
        pins = {6808: "frozen", 6809: "score", 6810: "verified"}
        with (
            patch.object(decision, "PINS", pins),
            patch.object(
                decision.io, "load", side_effect=[{}, {"path": self.path}]
            ) as load,
        ):
            meta, out = decision.report()
        self.assertEqual(meta["seed"], 680606)
        self.assertEqual(meta["replicates"], 10_000)
        self.assertFalse(out["screen"])
        self.assertEqual(
            load.call_args_list,
            [
                call(decision.src.file(6810, "verify"), "verified"),
                call(decision.src.file(6809, "score"), "score"),
            ],
        )
        with self.assertRaises(ValueError):
            decision.summarize(self.path[..., :-1])
        with self.assertRaises(ValueError):
            decision.summarize(self.path * np.nan)
