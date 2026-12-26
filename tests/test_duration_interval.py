import unittest

import numpy as np
from rtm_carry_online_budget_duration_interval import NAMES, project

from research.runtime.rtm_duration_interval import DurationInterval


class TestInterval(unittest.TestCase):
    def test_grid(self):
        points = np.linspace(0.0, 1.0, 17)
        first, a, b = np.indices((17, 17, 17)).reshape(3, -1) / 16
        band = DurationInterval(first, np.stack([b, a]))
        candidate = np.broadcast_to(points[:, None], (17, len(first)))

        # Independent computation by enumerating the two Bernoulli endpoints.
        def risk(z, t):
            return t * (1 - z) ** 2 + (1 - t) * z**2

        gains = np.minimum(*[risk(first, u) - risk(candidate, u) for u in (a, b)])
        np.testing.assert_array_equal(band.minimum_gain(candidate), gains)
        np.testing.assert_array_equal(band.minimum_gain(band.minimax), gains.max(0))
        kept = band.project(candidate)
        np.testing.assert_array_equal(kept == candidate, gains >= 0)
        np.testing.assert_array_equal(band.project(kept), kept)
        np.testing.assert_array_equal(band.project(first), first)
        self.assertTrue((band.minimum_gain(kept) >= 0).all())

    def test_controls(self):
        p = np.array([0.3, 0.7, 0.4])
        pair = np.array([[0.4, 0.4, 0.5], [0.6, 0.6, 0.1]])
        band = DurationInterval(p, pair)
        raw = np.broadcast_to([0.9, 0.2, 0.5], (3, 15, 3)).copy()
        raw[:, 11] = p
        new = project(band, raw, raw[0, 0])
        self.assertEqual(new.shape, (3, len(NAMES) + 1, 3))
        for j in [0, 1, 2, 3, 4, 5, 7, 16, 17, 19]:
            np.testing.assert_allclose(new[0, j], [0.5, 0.5, 0.4])
        for j in [6, 8, 9, 10, 11, 12, 13]:
            np.testing.assert_array_equal(new[:, j], raw[:, j])
        np.testing.assert_array_equal(new[:, 14], raw[:, 0])
        np.testing.assert_array_equal(new[:, 18], raw[:, 0])
        np.testing.assert_array_equal(new[0, 15], band.minimax)

    def test_invalid(self):
        p = np.ones(3)
        band = DurationInterval(p, np.ones((2, 3)))
        for x in (p * 2, p * np.nan, p[:1]):
            with self.assertRaises(ValueError):
                band.project(x)
        with self.assertRaises(ValueError):
            DurationInterval(p, np.zeros((3, 2)))
