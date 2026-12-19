import unittest

import numpy as np
import rtm_carry_online_budget_repair_routed_outcomes as trial
import torch


class TestRoutedOutcomes(unittest.TestCase):
    def test_rotation_equivariance_and_order(self):
        rng = np.random.default_rng(12)
        one = np.full((1, 1, 4), 0.4)
        ix = np.where(np.ones_like(one))
        obs = (
            ix,
            np.zeros(4, int),
            np.ones(4, int),
            np.zeros((4, 43)),
            np.full(4, 0.1),
            None,
        )
        signal = rng.random((3, 2, 2))
        raw = 0.25 + 0.25 * rng.random((3, 2, 1, 1, 4))

        class Gate(torch.nn.Module):
            def forward(self, x, p, d):
                return p + torch.sigmoid(x[:, 43]) * d

        a = trial.prediction(Gate(), one, obs, signal, raw)
        shifted = trial.prediction(
            Gate(), one, obs, np.roll(signal, -1, 0), np.roll(raw, -1, 0)
        )
        np.testing.assert_array_equal(shifted, np.roll(a, -1, 0))
        for j in range(3):
            for m, n in ((0, 0), (2, 1)):
                np.testing.assert_allclose(
                    a[j, m], a[j, 1] + raw[j, n] - raw[:, n].mean(0)
                )
        self.assertGreater(np.ptp(a[:, 1]), 0)
