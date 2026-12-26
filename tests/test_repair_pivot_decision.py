"""Synthetic checks for the R6796 paired trajectory screen."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_pivot_decision as decision


class PivotDecision(unittest.TestCase):
    def test_thresholds_and_each_cell(self):
        lead = np.zeros((2, 2, 2, len(decision.COMPARISONS)))
        lead[..., :5] = [0.03, 0.01, 0.01, 0.005, 0.005]
        lead[0, ..., 7] = 0.03
        passed = decision.decide(lead)
        self.assertTrue(passed["screen"])
        np.testing.assert_array_equal(passed["predictions"], [True, False, True])
        for model, cond, group, i in np.ndindex(2, 2, 2, 5):
            broken = lead.copy()
            broken[model, cond, group, i] -= 1e-6
            out = decision.decide(broken)
            self.assertFalse(out["screen"])
            self.assertFalse(out["modelPass"][model])
            self.assertTrue(out["modelPass"][1 - model])
        lead[:, 0, 0, 2] = 0.009
        lead[:, :, 0, 3:5] = -0.002
        lead[:, :, 1, 3:5] = 0.012
        out = decision.decide(lead)
        self.assertTrue(out["pooledPass"].all())
        np.testing.assert_array_equal(out["predictions"], True)

    def test_reselect_best_per_sample_and_keep_conditions_paired(self):
        p = np.full((2, 13, 2, 2, 16), 0.5)
        x = np.tile([0.25, 0.75], 8)
        p[:, 9] = x
        p[:, 10] = 1 - x
        p[:, 1, 0] = x
        p[:, 1, 1] = 1 - x
        out = decision.summarize(p)
        np.testing.assert_array_equal(out["lead"], 0)
        # The same paths affect both conditions. Opposite responses cancel.
        np.testing.assert_array_equal(out["meanInterval"][:, :, 0], 0)
        self.assertTrue((out["interval"][0, ..., 0] < 0).all())
        self.assertTrue((out["interval"][1, ..., 0] > 0).all())
        # Each draw favors the better direct reader in that draw, even though
        # both direct controls have exactly the same overall score.
        self.assertTrue((out["interval"][0, ..., 2] < 0).all())
        np.testing.assert_array_equal(out["interval"][1, ..., 2], 0)
        np.testing.assert_array_equal(out["interval"][:, 0], out["interval"][:, 1])

    def test_pinned_score_and_independent_population_draws(self):
        p = np.full((2, 13, 2, 2, 16), 0.5)
        p[:, 0, :, 0] = np.tile([0.25, 0.75], 8)
        p[:, 0, :, 1] = 1 - p[:, 0, :, 0]
        p[:, 12] = p[:, 0]
        p[:, 9:12] = 0
        score = {"path": p, "rate": p.mean(-1)}
        pins = {k: str(k) for k in range(6792, 6796)}
        with (
            patch.object(decision, "PINS", pins),
            patch.object(decision.io, "load", return_value=score) as load,
        ):
            meta, out = decision.report()
        load.assert_called_once_with(decision.score.DEST, "6795")
        self.assertEqual(meta["seed"], 679101)
        self.assertEqual(meta["replicates"], 10_000)
        self.assertTrue((out["meanInterval"][0, :, 0] < 0).all())
        np.testing.assert_array_equal(out["interval"][..., 2], 0)
        self.assertFalse(out["screen"])
        with self.assertRaises(ValueError):
            decision.summarize(p[..., :-1])
        with self.assertRaises(ValueError):
            decision.summarize(p * np.nan)
