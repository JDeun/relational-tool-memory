"""Synthetic R8177 tests of paired online feedback and late-phase pooling."""

import unittest

import numpy as np
from rtm_repair_memolinkfeedback_metrics import metrics
from test_repair_memolinkexpand_metrics import TABLE


def fixture():
    i = np.arange(8192)
    state, code, nxt = i % 4, i // 4 % 8, 1 + i % 3
    direction = np.arange(32) % 2
    bounds = np.tile([64, 128, 192], (32, 1))
    current = np.repeat(TABLE[code, state, None], 6, axis=1)
    future = np.repeat(TABLE[code, None, 1:], 6, axis=1)
    future[:, 1] ^= 1
    current[:4096, 2] ^= 1
    current[4096:, 3] ^= 1
    current[:, 4] ^= 1
    probe = np.tile([2, 3, 0], (8192, 6, 1))
    probe[:, :, 2] = [5, 6, 0, 1, 4, 5]
    h = {
        "current": current,
        "future": future,
        "probe": probe,
        "risk": np.full((8192, 6, 2), 0.5),
        "loss": np.tile([1.0, 1.5, 1.75, 1.875, 1.25, 0.5], (8192, 1)),
    }
    return state, code, nxt, direction, bounds, h


class FeedbackMetricsTest(unittest.TestCase):
    def test_reselection_and_loss_sign(self):
        z = metrics(*fixture())
        np.testing.assert_array_equal(z["counts"][:2], [[8192, 8192], [8192, 0]])
        np.testing.assert_array_equal(z["rate"], [1, 0.5, 0.75, 0.75, 0.5, 1])
        np.testing.assert_array_equal(z["delta"], [0.5, 0.25, 0])
        np.testing.assert_array_equal(z["lossDelta"], [0.5, 0.25, -0.5])
        np.testing.assert_array_equal(z["usage"].argmax(1), [5, 6, 0, 1, 4, 5])
        draw = np.random.default_rng(817604).integers(32, size=(4096, 32))
        left = (draw < 16).mean(axis=1)
        ci = np.percentile(np.minimum(left, 1 - left) / 2, [2.5, 97.5])
        np.testing.assert_array_equal(z["interval"][1], ci)
        np.testing.assert_array_equal(z["interval"][2], 0)
        self.assertTrue(z["improved"])

    def test_phase_boundaries_use_g_and_weight_cases_equally(self):
        args = fixture()
        direction, bounds, h = args[-3:]
        direction[:] = 1
        direction[:2] = 0
        bounds[1] = [65, 128, 191]
        g = h["risk"][:, :, 1].reshape(32, 256, 6)
        g[0] = 0
        g[1] = 1
        g[2:, :, 5] = 0
        g[2:, [31, 63, 95, 127, 159, 191, 223, 255], 5] = 1
        z = metrics(*args)
        np.testing.assert_array_equal(z["lateN"][0], [65, 64, 64, 65])
        np.testing.assert_allclose(z["lateMean"][0, :, 0], [33 / 65, 0.5, 0.5, 33 / 65])
        np.testing.assert_array_equal(z["lateMean"][1, :, 5], 1 / 32)
        direction[:] = 0
        z = metrics(*args)
        np.testing.assert_array_equal(z["lateN"][1], 0)
        np.testing.assert_array_equal(z["lateMean"][1], 0)

    def test_both_primary_gaps_and_confidence(self):
        for arm in (1, 2):
            args = fixture()
            h = args[-1]
            h["future"][:, arm] = h["future"][:, 0]
            h["current"][:, arm] = h["current"][:, 0]
            rows = h["current"][:, arm].reshape(32, 256)
            rows[:, 0] ^= 1
            self.assertFalse(metrics(*args)["improved"])
            rows[0, 1] ^= 1
            self.assertTrue(metrics(*args)["improved"])
            rows[:] = h["current"][:, 0].reshape(32, 256)
            rows[0] ^= 1
            z = metrics(*args)
            self.assertGreater(z["delta"][arm - 1], 0.002)
            self.assertEqual(z["interval"][arm - 1, 0], 0)
            self.assertFalse(z["improved"])

    def test_invalid_boundaries_and_probe(self):
        args = fixture()
        args[-2][0] = [90, 90, 200]
        with self.assertRaisesRegex(ValueError, "bounds"):
            metrics(*args)
        args[-2][0] = [64, 128, 192]
        args[-1]["probe"][0, 1, 2] = 2
        with self.assertRaisesRegex(ValueError, "probes"):
            metrics(*args)
