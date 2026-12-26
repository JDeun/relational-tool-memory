"""Synthetic tests of paired bootstrap, calibrated comparisons and predictions."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_centered_decision as decision


class CenteredDecision(unittest.TestCase):
    def setUp(self):
        self.sign = np.zeros((2, 15, 48, 2, 2, 16), dtype=np.int8)
        self.lead = np.zeros((2, 2, 2, len(decision.COMPARISONS)))
        self.lead[..., :5] = [0.03, 0.03, 0.01, 0.005, 0.005]

    def test_exact_boundaries_and_single_cell_failures(self):
        result = decision.decide(self.lead, self.sign)
        self.assertTrue(result["screen"])
        np.testing.assert_array_equal(result["predictions"], [True, False, True])
        for model, cond, pop, j in np.ndindex(2, 2, 2, 5):
            reduced = self.lead.copy()
            reduced[model, cond, pop, j] -= 1e-6
            result = decision.decide(reduced, self.sign)
            self.assertFalse(result["screen"])
            self.assertTrue(result["modelPass"][1 - model])
            self.assertFalse(result["modelPass"][model])
        self.lead[:, 0, :, 3:5] = -0.01
        self.lead[:, 1, :, 3:5] = 0.02
        self.assertTrue(decision.decide(self.lead, self.sign)["screen"])

    def test_disagreement_includes_tie_transitions(self):
        self.sign[0, 14, 0:2, 1, 0, :15] = -1
        self.sign[1, 14, 0, 1, 1, 0] = 1
        self.lead[:, 0, 1, 2] = 0.009
        self.lead[1, ..., 3] = 0
        result = decision.decide(self.lead, self.sign)
        self.assertEqual(result["conditionalCount"][0, 1, 0], 30)
        np.testing.assert_allclose(result["disagreement"], [30 / 3072, 1 / 3072])
        np.testing.assert_array_equal(result["predictions"], True)
        self.sign[0, 14, 0, 1, 0, 15] = 1
        self.lead[0, ..., 3] = -0.002
        result = decision.decide(self.lead, self.sign)
        np.testing.assert_array_equal(result["predictions"], [False, True, False])

    def test_reselect_each_draw_and_keep_dependent_paths_together(self):
        path = np.full((2, 15, 2, 2, 16), 0.5)
        x = np.tile([0.25, 0.75], 8)
        path[:, 11] = x
        path[:, 12] = 1 - x
        path[:, 5, 0] = x
        path[:, 5, 1] = 1 - x
        path[:, 6, :, 0] = x
        path[:, 6, :, 1] = 1 - x
        result = decision.summarize(path)
        np.testing.assert_array_equal(result["lead"], 0)
        np.testing.assert_array_equal(result["meanInterval"][:, :, 0], 0)
        self.assertTrue((result["meanInterval"][0, :, 1] < 0).all())
        self.assertTrue((result["interval"][0, ..., 2] < 0).all())
        np.testing.assert_array_equal(result["interval"][1, ..., 2], 0)
        np.testing.assert_array_equal(
            result["interval"][:, 0], result["interval"][:, 1]
        )

    def test_conditional_reader_in_primary_direct_set(self):
        path = np.full((2, 15, 2, 2, 16), 0.45)
        path[:, 0] = 0.60
        path[:, 14] = 0.61
        pins = {n: str(n) for n in range(6800, 6804)}
        record = {"path": path, "rate": path.mean(-1), "sign": self.sign}
        with (
            patch.object(decision, "PINS", pins),
            patch.object(decision.io, "load", return_value=record) as load,
        ):
            meta, result = decision.report()
        load.assert_called_once_with(decision.score.DEST, "6803")
        self.assertEqual(meta["seed"], 679803)
        self.assertEqual(meta["replicates"], 10_000)
        np.testing.assert_allclose(result["lead"][..., 2], -0.01)
        self.assertFalse(result["screen"])
        with self.assertRaises(ValueError):
            decision.summarize(path[..., :15])
        with self.assertRaises(ValueError):
            decision.decide(self.lead, self.sign[:, 0])
