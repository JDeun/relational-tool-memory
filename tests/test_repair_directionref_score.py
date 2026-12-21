import unittest

import numpy as np
import rtm_repair_directionref_score as s


class ReferenceCosts(unittest.TestCase):
    def test_cancellation(self):
        src = s.src
        h = src.beliefs(src.OBS, src.C)
        p = {
            "obs": src.OBS,
            "h": h,
            "c": src.C,
            "rho": src.RHO,
            "grid": np.unique(h),
            "calls": src.CALLS,
        }
        out = s.summary(p)
        np.testing.assert_allclose(out["brier"][:, -1, 0], 0.25 - 0.81**2 / 7)
        np.testing.assert_allclose(out["pathRate"][-1, :, -1], 0.5)
        np.testing.assert_allclose(out["risk"][-1, :, 4], 0.25)
        np.testing.assert_allclose(
            out["risk"][-1, :, 0], 0.29 + 0.81**2 / 7 * (1 - 2 * src.RHO)
        )
        self.assertGreater(out["cutoff"], 0.7)
        self.assertLess(out["cutoff"], 0.75)

    def test_direct(self):
        x = np.full((3, 5, 6, 2, 21, 64), 0.5)
        x[:, :, 0, :, 7] = 0.52
        x[:, :, 0, 0, 13] = 0.54
        x[:, :, 2, 1, 7] = 0.56
        out = s.compare(x, np.arange(128).reshape(64, 2) % 8, np.ones(2, bool))
        np.testing.assert_array_equal(out["unique"], [False, True])
        np.testing.assert_allclose(out["gain"], [0.02, -0.04])
