import unittest

import numpy as np
import rtm_repair_glassfit_score as s


class Conditions(unittest.TestCase):
    def test_prediction_and_calibration(self):
        rate = np.full((2, 2, 27, 64), 0.55)
        brier = np.full((*rate.shape, 2), 0.2)
        pair = np.arange(128).reshape(64, 2) % 8
        rate[:, :, 15] += 0.025
        out = s.screen(rate, brier, pair)
        self.assertFalse(out["transport"])
        brier[:, 1, 15] -= 0.03
        self.assertTrue(s.screen(rate, brier, pair)["transport"])
        rate[:, 0, 15] = 0.54
        self.assertFalse(s.screen(rate, brier, pair)["transport"])

    def test_read_error(self):
        p = {"grid": np.array([0.0]), "pred": np.zeros((2, 2, 3, 1024, 2))}
        base = {"bits": np.zeros((2, 15, 1, 2, 2, 2, 64, 2, 2))}
        hit, brier = s.accuracy(p, base, np.ones((2, 1)))
        np.testing.assert_allclose(hit, 0.0)
        np.testing.assert_allclose(brier, 0.25)
