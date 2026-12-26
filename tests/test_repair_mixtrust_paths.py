"""Synthetic validation of R6771 paired comparisons and R6772 joint adoption."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_mixtrust_paths as paths
from rtm_repair_mixtrust_decision import decide


class MixTrustPaths(unittest.TestCase):
    def setUp(self):
        self.exact = np.zeros((2, 5, 5, 6, 12, 96, 2), dtype=bool)

    def test_all_steps_services_and_comparators(self):
        self.exact[0, 0, 1, ..., 0, 1] = True
        self.exact[0, 0, 4, ..., -1, :] = True
        self.exact[0, 0, 2] = True
        self.exact[1, 4, 1] = True
        out = paths.summarize(self.exact)
        self.assertEqual(out["level"].shape, (2, 5, 6, 6, 12))
        self.assertEqual(out["path"].shape, (2, 4, 6, 6, 12))
        self.assertEqual(out["interval"].shape, (2, 2, 4, 6))
        expected = self.exact.mean(axis=(-1, -2, -3, -4))
        np.testing.assert_array_equal(out["rate"][..., 1:], expected)
        np.testing.assert_array_equal(
            out["rate"][..., 0], expected[..., [1, 4]].mean(-1)
        )
        np.testing.assert_array_equal(out["center"][0, :, 0], 3 / 384)
        np.testing.assert_array_equal(out["center"][1, :, 0], [0, 0, 0, -0.5])
        np.testing.assert_allclose(out["path"].mean((-1, -2)), out["center"])
        for bound in out["interval"]:
            np.testing.assert_array_equal(bound, out["center"])

    def test_paired_paths_inside_each_library(self):
        self.exact[:, 0, 1, :, :6] = True
        self.exact[:, 1, 4, :, :6] = True
        self.exact[:, 2, 1, :, :6] = True
        self.exact[:, 0, 0, :3] = True
        result = paths.summarize(self.exact)
        band = result["interval"]
        # Primary cancels even though each scenario separately varies by path.
        np.testing.assert_array_equal(band[:, :, 0, 0], 0)
        np.testing.assert_array_equal(band[:, :, 0, 2], -band[::-1, :, 0, 5])
        np.testing.assert_array_equal(band[:, :, 1, 2], 0)
        np.testing.assert_array_equal(band[:, :, :, 1], 0.5)
        self.assertTrue((band[0, :, 0, 2] < 0.5).all())
        self.assertTrue((band[1, :, 0, 2] > 0.5).all())

    def test_thresholds_and_restoration_per_panel(self):
        center = np.full((2, 4, 6), -0.4)
        center[:, 0, :] = -0.01
        center[:, 0, 0] = 0.005
        band = np.stack([center - 0.001, center + 0.001])
        restored = np.ones(2, dtype=bool)
        out = decide(center, band, restored)
        self.assertTrue(out["passed"])
        np.testing.assert_array_equal(out["predictions"], [True, False])
        for panel, index in np.ndindex(2, 6):
            worse = center.copy()
            worse[panel, 0, index] -= 1e-7
            outcome = decide(worse, band, restored)
            self.assertFalse(outcome["passed"])
            self.assertTrue(outcome["panel"][1 - panel])
        for panel in range(2):
            low = band.copy()
            low[0, panel, 0, 0] = 0
            self.assertFalse(decide(center, low, restored)["passed"])
            missing = restored.copy()
            missing[panel] = False
            self.assertFalse(decide(center, band, missing)["passed"])
        with self.assertRaises(ValueError):
            decide(center, band, True)
        with self.assertRaises(ValueError):
            decide(center, band[::-1], restored)

    def test_audit_precedes_score(self):
        with self.assertRaises(ValueError):
            paths.summarize(self.exact.astype(np.int8))
        with self.assertRaises(ValueError):
            paths.summarize(self.exact[:1])
        with (
            patch.object(paths, "PINS", {6770: "audit"}),
            patch.object(paths.io, "load", side_effect=FileNotFoundError) as load,
            self.assertRaises(FileNotFoundError),
        ):
            paths.report()
        load.assert_called_once_with(paths.src.file(6770, "verify"), "audit")
