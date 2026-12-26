import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_reinforcement as f


class TestAmplification(unittest.TestCase):
    def test_no_test_fold(self):
        a = np.ones((4, 2, 3, 24, 2))
        a[3, ..., 1] = 1.5
        old = f.fold(a, 2)
        a[2] = np.nan
        np.testing.assert_array_equal(old, f.fold(a, 2))
        with self.assertRaises(ValueError):
            f.fold(a, 0)

    def test_bounds(self):
        a = np.zeros((4, 2, 3, 24, 2))
        np.testing.assert_array_equal(f.fold(a, 2), 1.0)
        a[..., 12:, 1] = 4
        c = f.fold(a, 3)
        np.testing.assert_array_equal(c[..., 1, :12], 1.0)
        np.testing.assert_array_equal(c[..., 1, 12:], 2.0)
        np.testing.assert_array_equal(c[..., 4:, :], 1.0)

    def test_distance(self):
        p = np.linspace(0, 1, 17)
        for y in (0.0, 1.0):
            d = 3 * (0.5 - p)
            gain, diff, clip = f.gains(p, y - p, d)
            self.assertTrue(clip.any())
            np.testing.assert_allclose(
                gain, (y - p) ** 2 - (y - np.clip(p + d, 0, 1)) ** 2, atol=1e-15
            )
            np.testing.assert_allclose(
                diff, (y - p - d) ** 2 - (y - np.clip(p + d, 0, 1)) ** 2, atol=1e-15
            )

    def test_weighted_panel(self):
        x = {
            "index": np.array([[0, 128], [0, 0], [0, 0]]),
            "lag": np.array([0, 8]),
            "log": np.array([-1, 1]),
            "pred": np.full((2, 5, 3, 3, 2), 0.75),
            "first": np.full(2, 0.5),
            "mass": np.full((5, 2, 2, 3), 1 / 3),
            "weight": np.array([0.25, 0.75]),
        }
        labels = {"y": np.ones((256, 64)), "windows": np.ones((6, 256, 64), bool)}
        stats = f.moments(x, labels)
        np.testing.assert_allclose(stats.sum(-2)[0, 0], [0.25**2 / 2, 0.25 * 0.5 / 2])
        totals, diag = f.estimate(x, labels, np.ones((2, 3, 8, 24)))
        np.testing.assert_allclose(totals[:, :, :, 0], 0.25 * 0.1875)
        np.testing.assert_allclose(totals[:, :, :, 4], 0.75 * 0.1875)
        np.testing.assert_allclose(diag[:, :, 2], 2)
