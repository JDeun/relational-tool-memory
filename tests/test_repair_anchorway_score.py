import unittest

import numpy as np
import rtm_repair_anchorway_score as scoring


class AnchorRates(unittest.TestCase):
    def test_orientation_mixture(self):
        # Known cause means are opposites. Each action chooses the observed
        # sign on the cache path, flips the sign on the source path.
        signs = np.ones((8, 2, 2, 2), dtype=int)
        signs[:, 0, 1, 1] = -1
        signs[:, 1, 0, 1] = -1
        choice = np.zeros((2, 13, 3, 2, 2, 2, 64, 2), dtype=np.int8)
        choice[:, :, 2] = np.array([-1, 1])[:, None, None] * np.array([-1, 1])
        choice[:, :, 0] = -choice[:, :, 2]
        rate, trial = scoring.integrate(
            choice,
            np.zeros(64, dtype=int),
            {"mu": np.array([[1.0, 1.0], [-1.0, -1.0]])},
            signs,
        )
        np.testing.assert_allclose(rate[:, :, 0], 0.5)
        for i, k in enumerate((0, 1, 4)):
            np.testing.assert_allclose(trial[i, :, 1], (3 / 7) ** k)
            np.testing.assert_allclose(rate[:, :, i], 0.5 + (1 - (3 / 7) ** k) * 2 / 7)

    def test_delete_control(self):
        pair = np.arange(128).reshape(64, 2) % 8
        rates = np.full((2, 13, 3, 2, 64), 0.6)
        rates[:, 0, 2, :, :] = 0.65
        rates[0, 8, 2, :, :] = 0.69
        out = scoring.screen(rates, pair, np.ones(2, bool))
        np.testing.assert_array_equal(out["unique"], [False, True])
