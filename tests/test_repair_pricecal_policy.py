import unittest

import numpy as np
import rtm_repair_pricecal_policy as p
from rtm_repair_pricecal_check import calibrate


class Calibration(unittest.TestCase):
    def test_bins(self):
        obs = p.calibrate(0.32 * (1 - p.old.cal.GRID))
        for a, b in zip(obs, calibrate(), strict=True):
            np.testing.assert_allclose(a, b, atol=1e-14, rtol=0)
        with self.assertRaises(ValueError):
            p.calibrate(np.zeros(5))

    def test_zero(self):
        q = np.random.default_rng(7219).uniform(size=(4, 16))
        m = np.tile(
            p.old.H[:, :, None, None] * np.array([1, -1])[None, None, :, None],
            (1, 1, 1, 16),
        )
        f = p.paths(q, m, 0.32 * (1 - p.old.cal.GRID))
        np.testing.assert_array_equal(f["mass"][0, :, 0], 1)
        np.testing.assert_array_equal(f["mass"][0, :, 1:], 0)
        self.assertEqual(f["estimate"][0, 0], 0.5)
        old = p.old.states(q, m, np.full((2, 17), 0.5))
        check = p.stop.choose(q, np.full(17, 0.5), m, old)
        for k in ("calls", "state"):
            np.testing.assert_array_equal(f[k][0, 0], check[k][0, ..., 1, :])
