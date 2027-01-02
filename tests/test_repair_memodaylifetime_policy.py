"""Synthetic reversal checks in sequential arrival order."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaylifetime_policy as lock


class LifetimePolicyTest(unittest.TestCase):
    def test_predictions_ignore_timed_choices_and_targets(self):
        rng = np.random.default_rng(17)
        rows = {
            n: {"scores": rng.integers(-5, 6, size=(6, 64, 4, 2, 2)).astype(np.float32)}
            for n in (8862, 8863)
        }
        with (
            patch.object(lock.data, "PINS", {8862: "a", 8863: "b"}),
            patch.object(lock.data, "read", side_effect=rows.__getitem__),
            patch.object(
                lock.data, "labels", side_effect=AssertionError("Leaked outcome")
            ),
        ):
            meta, result = lock.report()
        self.assertEqual(meta["run"], 8864)
        self.assertEqual(meta["sources"], ["a", "b"])
        self.assertEqual(
            meta["arms"], ("direct", "rebuild", "reuse", "explicit", "off", "fused")
        )
        self.assertEqual(set(result), {"margins", "pred"})
        expected = np.empty((2, 6, 64, 4), dtype=np.float64)
        for model, arm, p, arrival in np.ndindex(expected.shape):
            (yes, no), (no_rev, yes_rev) = rows[8862 + model]["scores"][
                arm, p, arrival
            ].tolist()
            expected[model, arm, p, arrival] = yes + yes_rev - no - no_rev
        np.testing.assert_array_equal(result["margins"], expected, strict=True)
        np.testing.assert_array_equal(
            result["pred"], (expected > 0).astype(np.int64), strict=True
        )

    def test_ties_and_float64_subtraction(self):
        values = np.empty((6, 64, 4, 2, 2), dtype=np.float32)
        values[:] = [[2**25, 0], [2**25, 1]]
        values[:, :, 1] = [[2**25, 1], [2**25, 0]]
        values[:, :, 2] = [[11, 7], [11, 7]]
        values[:, :, 3] = [[0, 2], [0, 6]]
        out = lock.policy(values)
        expected = np.tile([1.0, -1.0, 0.0, 4.0], (6, 64, 1))
        np.testing.assert_array_equal(out["margins"], expected, strict=True)
        np.testing.assert_array_equal(out["pred"], expected > 0)

    def test_invalid_captures(self):
        panel = np.zeros((6, 64, 4, 2, 2))
        for invalid in (panel[:5], panel[:, :, :3], panel.astype(np.int64)):
            with self.assertRaises(ValueError):
                lock.policy(invalid)
        panel.flat[-1] = np.nan
        with self.assertRaises(ValueError):
            lock.policy(panel)
