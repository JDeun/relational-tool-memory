"""Verify resource accounting and regime assignment with synthetic interventions."""

import unittest

import numpy as np
import rtm_blind_score as s


class BlindBudget(unittest.TestCase):
    def test_fixed_outcomes(self):
        mass = np.stack(
            [s.prev.weights(a, b, False) for a, b in s.plan.feed.obs.WORLDS]
        )
        status = np.full((2, 10, 2, 4, 192, 4, 4), 3, dtype=np.int8)
        rates = s.reduce(status, np.stack([mass, mass[list(s.SWAP)]]))
        np.testing.assert_allclose(rates[:, 7, ..., 0], 80 / 384)
        np.testing.assert_allclose(rates[:, 5, ..., 0], 48 / 384)
        np.testing.assert_allclose(rates[:, 6, ..., 0], 32 / 384)
        np.testing.assert_allclose(rates[:, 0, ..., 3], 1)
        z = s.summarize(rates, np.ones((2, 3, 64)), np.ones((2, 48, 2, 2, 4)))
        np.testing.assert_allclose(z["cost"][:, 0], 0.65 + 0.0725)
        np.testing.assert_allclose(z["cost"][:, 7], 0.65 * (1 - 80 / 384) + 0.0725)
        self.assertFalse(z["keep"].any() or z["unique"].any())

    def test_distinct_signals(self):
        # Success if and only if nominal memory prediction and observation agree.
        status = np.ones((2, 10, 2, 4, 48, 2, 2, 4, 4), dtype=np.int8)
        for bit in (0, 1):
            status[:, :, bit, :, :, bit] = 0
        mass = np.stack([s.prev.weights(x, 0.0, False) for x in (0.0, 0.5, 1.0, 0.25)])
        rates = s.reduce(
            status.reshape(2, 10, 2, 4, 192, 4, 4), np.stack([mass, mass[list(s.SWAP)]])
        )
        np.testing.assert_allclose(rates[:, 0, 0, 0, :, 1, 0], 1.0)
        np.testing.assert_allclose(rates[:, 0, 0, 0, :, 0, 0], 0.0)
        np.testing.assert_allclose(rates[:, 0, 1, 0, :, :, 0], 0.5)
        np.testing.assert_allclose(rates[:, 0, 0, 2, :, 0, 0], 1.0)
