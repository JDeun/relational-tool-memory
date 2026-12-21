"""Synthetic checks of transition windows, paired bootstrap and adoption gates."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_partial_paths as paths
from rtm_repair_partial_decision import decide


class PartialPaths(unittest.TestCase):
    def setUp(self):
        self.exact = np.zeros((6, 5, 6, 12, 96, 2), bool)
        self.events = np.array([16, 35, 54, 73]) + np.indices((6, 12, 4)).sum(0) % 4

    def test_event_boundaries_and_denominators(self):
        # Each window includes its first and last observations, never the next one.
        for f, p, event in np.ndindex(6, 12, 4):
            start = self.events[f, p, event]
            self.exact[event, 4, f, p, [start, start + 15, start + 16], 0] = True
            self.exact[event, 4, f, p, start, 1] = True
        self.exact[5, 2, ..., 0] = True
        result = paths.summarize(self.exact, self.events)
        rate = result["rate"]
        self.assertEqual(result["level"].shape, (6, 10, 6, 12))
        # Every fourth path moves from jitter 3 to 0. In those cases start+16
        # belongs to the next event only, so its contribution is 1/(4*32).
        expected = np.eye(4) * (3 / 32) + np.eye(4, k=1) / 128
        np.testing.assert_array_equal(rate[:4, 6:], expected)
        np.testing.assert_array_equal(rate[:4, 0], expected.mean(1))
        np.testing.assert_array_equal(rate[:4, 5], 4 / 192)
        self.assertEqual(rate[5, 3], 0.5)
        self.assertEqual(result["center"][4, 3], -0.5)
        # Full streams have constant counts. Event timing varies within a family.
        for bound in result["interval"]:
            np.testing.assert_array_equal(bound[:, 1:6], result["center"][:, 1:6])
        self.assertLess(result["interval"][0, 0, 7], result["center"][0, 7])

    def test_shared_stratified_draws(self):
        # Same effect in two settings, its negative in a third. Between-library
        # variation alone cannot widen the interval for the stable setting.
        self.exact[0, 4, :, :5] = True
        self.exact[0, 1, :, :5] = True
        self.exact[1, 2, :, :5] = True
        self.exact[0, 0, :3] = True
        self.exact[1, 0, 3:] = True
        out = paths.summarize(self.exact, self.events)
        band = out["interval"]
        self.assertEqual(band.shape, (2, 5, 10))
        np.testing.assert_array_equal(band[:, 0, 1], 0)
        np.testing.assert_array_equal(band[:, 0, 0], band[:, 0, 2])
        np.testing.assert_array_equal(band[:, 0, 0], -band[::-1, 0, 3])
        self.assertLess(band[0, 0, 0], 5 / 12)
        self.assertGreater(band[1, 0, 0], 5 / 12)
        np.testing.assert_allclose(out["path"].mean((-1, -2)), out["center"])
        np.testing.assert_allclose(out["rate"][0] - out["rate"][1:], out["center"])

    def test_exact_screen_and_restore(self):
        center = np.full((5, 10), -0.4)
        center[:2, 0] = 0.01
        center[:2, 1:4] = -0.01
        interval = np.stack([center - 0.005, center + 0.005])
        result = decide(center, interval, True)
        self.assertTrue(result["passed"])
        np.testing.assert_array_equal(result["predictions"], [True, False, True])
        self.assertFalse(decide(center, interval, False)["passed"])
        for method, endpoint in np.ndindex(2, 4):
            worse = center.copy()
            worse[method, endpoint] -= 1e-6
            self.assertFalse(decide(worse, interval, True)["passed"])
        interval[0, 1, 0] = 0
        self.assertFalse(decide(center, interval, True)["passed"])
        with self.assertRaises(ValueError):
            decide(center, interval, np.array([True]))
        with self.assertRaises(ValueError):
            decide(center, interval[::-1], True)

    def test_invalid_data_and_required_audit(self):
        with self.assertRaises(ValueError):
            paths.counts(self.exact.astype(int), self.events)
        self.events[0, 0, 2] = 53
        with self.assertRaises(ValueError):
            paths.counts(self.exact, self.events)
        with (
            patch.object(paths, "PINS", {6763: "test"}),
            patch.object(paths.io, "load", side_effect=FileNotFoundError) as load,
            self.assertRaises(FileNotFoundError),
        ):
            paths.report()
        load.assert_called_once_with(paths.src.file(6763, "verify"), "test")
