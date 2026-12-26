import unittest

import numpy as np
import rtm_carry_online_budget_raw_observation as a
import torch


class TestRaw(unittest.TestCase):
    def test_mass(self):
        rng = np.random.default_rng(5311)
        p = rng.random((5, 4, 3))
        m = rng.integers(0, 3, p.shape)
        x = rng.random((3, 7, 5, 4))
        for rate in (0, 0.01, 0.1, 1):
            avg, err = a.paths(x, p, m, rate)
            self.assertLess(err, 1e-14)
            y = np.zeros_like(avg)
            for j, w in enumerate((1 - rate, rate / 2, rate / 2)):
                for h, b in np.ndindex(p.shape[:2]):
                    z = (m[h, b, j] + j) % 3
                    v = p[h, b, j]
                    y[:, h, b] += w * ((1 - v) * x[j, :, h, b] + v * x[z, :, h, b])
            np.testing.assert_allclose(avg, y, atol=1e-14, rtol=0)

    def test_raw_controls(self):
        rng = np.random.default_rng(34)
        x = rng.random((19, 43))
        x[:, 1:4] = [0, 0, 1]
        x[:, 5] = 0
        obs = (None, None, None, x, None, rng.random(19))
        raw = rng.random((3, 4, 19))
        raw[:, 2] = raw[0, 2]
        model = a.ObservationOrder(torch.zeros(36, 37, dtype=torch.float64))
        model.coefficient[4, 0] = 0.3
        pred = a.forecast(obs, raw, raw[:, 0], [model] * 4)
        np.testing.assert_array_equal(pred[:, 0], pred[:, 2])
        np.testing.assert_allclose(pred[:, 3], np.broadcast_to(obs[5], (3, 19)))
        np.testing.assert_allclose(
            pred[:, 4], np.roll(pred[:, 0], -1, 0), rtol=0, atol=1e-14
        )
        np.testing.assert_allclose(
            pred[:, -1], np.roll(pred[:, 0], 1, 0), rtol=0, atol=1e-14
        )
        with self.assertRaises(ValueError):
            a.probability(raw + 1)
        raw[1, 2] += 0.1
        with self.assertRaises(AssertionError):
            a.forecast(obs, raw.clip(0, 1), raw[:, 0], [model] * 4)
