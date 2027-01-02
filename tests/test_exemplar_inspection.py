"""Check inspection economics, response independence and fixed calibration."""

import unittest

import numpy as np
import rtm_exemplar_inspection as check


class Inspection(unittest.TestCase):
    def test_two_opposite_assignments(self):
        z = np.full((2, 24, 4, 2, 6), -1000.0)
        z[..., 0] = z[..., -1] = 0.0
        for q in (0.0, 0.25, 0.5):
            _, _, m, g = check.plan.information(z, q)
            np.testing.assert_allclose(g, 3 * (0.5 - q) ** 2)
            np.testing.assert_allclose(m, 0.5)
        z[0, 0, 0, 0, 1] = 0.4
        with self.assertRaises(AssertionError):
            check.plan.information(z, 0)

    def test_uniform_prior(self):
        z = np.zeros((2, 24, 4, 2, 6))
        for q in (0.0, 0.25, 0.5):
            _, _, _, g = check.plan.information(z, q)
            np.testing.assert_allclose(g, (1 - 2 * q) ** 2 / 12, atol=1e-15)
            np.testing.assert_array_equal(g > 0.04, q == 0.0)

    def test_hold_ordinary_scores_and_masks_fixed(self):
        rng = np.random.default_rng(5940)
        z = rng.normal(size=(2, 9, 24, 4, 2, 6))
        z[:, :, :, :, 1] = z[:, :, :, :, 0]
        x = {
            "score": z,
            "choice": np.ones((2, 9, 2)),
            "coef": rng.normal(size=(2, 9, 6)),
            "rms": np.ones((2, 9, 6)),
            "features": rng.normal(size=(2, 40, 4, 2, 6, 11)),
        }
        a = check.plan.prepare(x)
        x["choice"][:, 3] *= 4
        x["coef"][:, :, :5] += 2
        b = check.plan.prepare(x)
        for k in a:
            np.testing.assert_array_equal(a[k], b[k])
        y = np.tile([True, False, True, False], (24, 1))
        out = check.score(a, y, y)
        np.testing.assert_array_equal(out["selected"][:, :, 2], 0)
        self.assertEqual(out["armCost"].shape, (2, 7, 2, 3))
        np.testing.assert_allclose(
            out["cost"][:, :, 1, 2] - out["cost"][:, :, 0, 2], 0.04 / 3
        )
        with self.assertRaises(ValueError):
            check.score(a, y, ~y)
