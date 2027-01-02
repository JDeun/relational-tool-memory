import unittest

import numpy as np
import torch
from rtm_carry_online_budget_factored_score import MODES, FactoredTrust, forecast


def unchanged(ctx, x):
    return x


class TestScore(unittest.TestCase):
    def test_paths(self):
        shared = np.zeros((4, 43))
        shared[:, 1] = 1
        shared[:, 8] = 0.4
        obs = (None, None, None, shared, None, np.full(4, 0.5))
        raw = np.full((3, 10, 4), 0.4)
        raw[0, 0] = 0.46
        prev = np.full((3, 15, 4), 0.4)
        prev[:, 0] = 0.65
        updates = np.stack([np.full(4, 0.2), np.full(4, 0.3)])
        layers = {}
        for mode in MODES:
            a, b, t = {"full": (1, 0, 1), "noOrder": (1, 0, 0)}.get(mode, (0, 0, 0))
            layers[mode] = [FactoredTrust(np.tile([0.0, a, b, t], (288, 1)))] * 3
        u = torch.full((4,), 0.1, dtype=torch.float64)
        data = forecast(layers, [unchanged] * 4, obs, raw, (u, 2 * u), updates, prev)
        np.testing.assert_allclose(data[:, 0, 0], [0.54, 0.48, 0.48])
        np.testing.assert_allclose(data[:, 3], 0.5)
        np.testing.assert_allclose(data[:, 17], 0.5)
        np.testing.assert_allclose(data[:, 20], 0.65)
        np.testing.assert_allclose(data[:, 6], 0.4)
        np.testing.assert_allclose(data[:, 18], 0.2)
        np.testing.assert_allclose(data[:, 19], 0.3)
        np.testing.assert_array_equal(data[:, 8:14], prev[:, 8:14])
