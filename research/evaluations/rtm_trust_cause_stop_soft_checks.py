"""Check the loss of one random action, with no blending of forecasts."""

import unittest

import numpy as np
import rtm_trust_cause_stop_soft as soft


class Soft(unittest.TestCase):
    def test_uniform_and_fixed(self):
        gain = np.random.default_rng(1745).normal(size=(12, 256, 8))
        mass = soft.early.MASS
        a = np.zeros_like(gain)
        for t in range(8):
            a.fill(0)
            a[:, :, t] = 1
            np.testing.assert_allclose(soft.expected(gain, a), gain[:, :, t] @ mass)
        a.fill(0.125)
        np.testing.assert_allclose(soft.expected(gain, a), gain.mean(-1) @ mass)
        a.fill(0.1)
        with self.assertRaises(AssertionError):
            soft.expected(gain, a)

    def test_randomized_loss(self):
        pred = np.zeros((1, 256, 8))
        pred[:, :, 4:] = 1
        y = 1
        loss = soft.expected((pred - y) ** 2, np.full_like(pred, 0.125))
        self.assertAlmostEqual(loss.item(), 0.5)
        self.assertGreater(loss.item(), (pred.mean() - y) ** 2)
