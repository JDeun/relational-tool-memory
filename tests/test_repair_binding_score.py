"""Synthetic held-out request alignment and exhaustive tool resampling."""

import unittest
from itertools import product
from unittest.mock import call, patch

import numpy as np
import rtm_repair_binding_en as en
import rtm_repair_binding_ko as ko
import rtm_repair_binding_score as audit


class BindingScore(unittest.TestCase):
    def setUp(self):
        text = np.array([f"synthetic {i}" for i in range(48)]).reshape(6, 2, 2, 2)
        self.enterContext(patch.object(en, "EN", text[:, 0]))
        self.enterContext(patch.object(ko, "KO", text[:, 1]))
        perm = np.random.default_rng(687901).permutation(48)
        self.pairs = np.argsort(perm).reshape(text.shape)
        self.prompt = np.empty((48, 2, 2), object)
        for index in np.ndindex(text.shape):
            title = audit.FAMILIES[index[0]] + " update. " + text[index]
            for role, order in np.ndindex(2, 2):
                self.prompt[self.pairs[index], role, order] = (
                    f"A. {order}\nB. {1 - order}\nRecord one. Record two.\n{title}\nQ{role}\nAnswer:"
                )
        self.scores = np.zeros((2, 6, 48))
        self.scores[:, 0, self.pairs] = [1, -1]

    def grade(self):
        return audit.grade(
            self.scores, self.pairs, -self.scores[:, 0], self.scores[:, 0].copy()
        )

    def test_alignment_requires_all_displays_and_fixed_permutation(self):
        np.testing.assert_array_equal(audit.align(self.prompt), self.pairs)
        for change in ("repeat", "one", "all", "shuffle"):
            items = self.prompt.copy()
            if change == "repeat":
                items[0] = items[1]
            elif change == "one":
                items[0, 1, 1] = items[1, 1, 1]
            elif change == "all":
                items[0] = str(items[0, 0, 0]).replace("synthetic", "unknown")
            else:
                items[[0, 1]] = items[[1, 0]]
            with self.assertRaises(ValueError):
                audit.align(items)

    def test_pair_orientation_is_separate_from_request_accuracy(self):
        self.scores[:, 1, self.pairs] = [3, 1]
        self.scores[:, 2, self.pairs] = [1, 3]
        self.scores[:, 3, self.pairs] = [1, 1]
        self.scores[:, 4, self.pairs] = [4e-13, -4e-13]
        self.scores[:, 5, self.pairs] = [-1, 1]
        out = self.grade()
        np.testing.assert_array_equal(out["rate"][0], [1, 0.5, 0.5, 0.5, 0.5, 0])
        np.testing.assert_array_equal(out["pairRate"][0], [1, 1, 0, 0.5, 0.5, 0])
        np.testing.assert_array_equal(out["interval"], np.full((2, 2), 0.5))
        np.testing.assert_array_equal(out["wrongRate"], [0, 0])
        np.testing.assert_array_equal(out["restoredRate"], [1, 1])
        self.assertTrue(out["screen"])

    def test_all_ordered_bootstraps_reselect_controls_inside_each_draw(self):
        self.scores[0, 1, self.pairs[:3]] = [1, -1]
        self.scores[0, 1, self.pairs[3:]] = [-1, 1]
        self.scores[0, 2] = -self.scores[0, 1]
        self.scores[0, 3:] = -self.scores[0, :1]
        out = self.grade()
        # For each ordered draw, control 1 is right exactly on tools 0-2,
        # and control 2 is right on the other three. The full-dataset tie
        # must not choose a single comparator for the confidence interval.
        gaps = []
        for group in product(range(6), repeat=6):
            wins = sum(x < 3 for x in group)
            gaps.append(min(wins, 6 - wins) / 6)
        self.assertEqual(len(gaps), 46656)
        np.testing.assert_allclose(
            out["interval"][:, 0], np.quantile(gaps, [0.025, 0.975])
        )
        np.testing.assert_array_equal(out["gap"], [0.5, 0.5])
        np.testing.assert_array_equal(out["modelPass"], [False, True])
        self.assertFalse(out["screen"])

    def test_threshold_and_model_specific_control(self):
        self.scores[0, 0, self.pairs[..., 1]] = 1
        self.scores[0, 1:] = -self.scores[1, :1]
        self.scores[1, 5] = self.scores[1, 0]
        out = self.grade()
        self.assertTrue(out["interval"][0, 0] > 0)
        self.assertEqual(out["rate"][0, 0], 0.5)
        self.assertEqual(out["best"][1], 5)
        np.testing.assert_array_equal(out["modelPass"], [False, False])

    def test_report_uses_only_last_48_after_validating_lock(self):
        prompt = np.concatenate((np.full_like(self.prompt, "training"), self.prompt))
        policy = {
            "score": self.scores,
            "wrongScore": -self.scores[:, 0],
            "restoredScore": self.scores[:, 0].copy(),
        }
        pins = {6879: "data", 6882: "different"}
        with (
            patch.object(audit, "PINS", pins),
            patch.object(
                audit.io, "load", side_effect=[policy, {"prompt": prompt}]
            ) as load,
        ):
            with self.assertRaises(ValueError):
                audit.report()
            load.assert_not_called()
            pins[6882] = audit.LOCK
            meta, out = audit.report()
        self.assertEqual(meta["draws"], 46656)
        self.assertEqual(
            load.call_args_list,
            [
                call(audit.src.file(6882, "policy"), audit.LOCK),
                call(audit.src.file(6879, "data"), "data"),
            ],
        )
        np.testing.assert_array_equal(out["pairs"], self.pairs)

    def test_reject_bad_indices_predictions_and_replay(self):
        with self.assertRaises(ValueError):
            audit.grade(self.scores, self.pairs, self.scores[:, 0], -self.scores[:, 0])
        with self.assertRaises(ValueError):
            audit.grade(
                self.scores, self.pairs * 0, self.scores[:, 0], self.scores[:, 0]
            )
        self.scores[1, 3, 0] = np.nan
        with self.assertRaises(ValueError):
            self.grade()
