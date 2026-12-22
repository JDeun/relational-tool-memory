"""Synthetic paired streams and phase summaries for R8162."""

import unittest

import numpy as np
from rtm_repair_memolinkstream_metrics import metrics
from test_repair_memolinkexpand_metrics import TABLE


def fixture():
    i = np.arange(8192)
    state = np.stack((i % 4, (i // 4) % 4))
    code = np.stack(((i // 4) % 8, i % 8))
    nxt = np.stack((1 + i % 3, 3 - i % 3))
    current = np.repeat(TABLE[code, state][..., None], 5, axis=2)
    future = np.repeat(TABLE[code, 1:][:, :, None, :], 5, axis=2)
    risk = np.full_like(current, 0.25, dtype=np.float64)
    risk[:, :, 3:] = (0.5, 0.75)
    risk[0, :, 0] = (i % 256 // 32) / 8
    loss = np.ones_like(risk)
    # The cumulative policy loses all future decisions in the switching world.
    future[0, :, 1] ^= 1
    loss[0, :, 1] += 0.25
    # Different fixed methods compete on accuracy and on log loss. Their best
    # choices depend on how many streams from each half are drawn.
    current[0, :4096, 2] ^= 1
    current[0, 4096:, 3] ^= 1
    current[0, :, 4] ^= 1
    loss[0, :, 2] += 1
    loss[0, :4096, 3] += 0.5
    loss[0, 4096:, 4] += 0.5
    return (
        state,
        code,
        nxt,
        {"current": current, "future": future, "risk": risk, "loss": loss},
    )


class StreamMetrics(unittest.TestCase):
    def test_stream_reselection_for_each_metric(self):
        z = metrics(*fixture())
        np.testing.assert_array_equal(
            z["counts"][0],
            [[8192, 8192], [8192, 0], [4096, 8192], [4096, 8192], [0, 8192]],
        )
        np.testing.assert_array_equal(z["delta"], [[0.5, 0.25], [0.25, 0.25]])
        np.testing.assert_array_equal(z["rate"][1], 1)
        np.testing.assert_array_equal(z["meanLoss"][0], [1, 1.25, 2, 1.25, 1.25])
        draw = np.random.default_rng(816104).integers(32, size=(4096, 32))
        left = (draw < 16).mean(axis=1)
        bounds = np.percentile(0.5 * np.minimum(left, 1 - left), [2.5, 97.5])
        np.testing.assert_array_equal(z["interval"][:, 1], np.tile(bounds, (2, 1)))
        np.testing.assert_array_equal(z["interval"][:, 0], [[0.5, 0.5], [0.25, 0.25]])
        self.assertTrue(z["improved"])

    def test_contiguous_phases_and_last_half(self):
        args = fixture()
        h = args[-1]
        phase = np.arange(8192) % 256 // 64
        h["current"][0, phase == 2, 0] ^= 1
        h["loss"][0, :, 0] += phase
        z = metrics(*args)
        np.testing.assert_array_equal(z["phaseRate"][0, :, 0], [1, 1, 0.5, 1])
        np.testing.assert_array_equal(z["phaseRisk"][0, :, 0], np.arange(1, 16, 4) / 16)
        np.testing.assert_array_equal(z["lateRisk"][0, :, 0], np.arange(1, 8, 2) / 8)
        np.testing.assert_array_equal(z["phaseLoss"][0, :, 0], [1, 2, 3, 4])
        np.testing.assert_array_equal(z["phaseRate"].mean(axis=1), z["rate"])
        np.testing.assert_array_equal(z["phaseLoss"].mean(axis=1), z["meanLoss"])

    def test_stationary_guard_and_future_selection(self):
        args = fixture()
        future = args[-1]["future"]
        future[1, :32, 0] ^= 1
        z = metrics(*args)
        self.assertEqual(z["stableDelta"], -32 / 16384)
        self.assertTrue(z["improved"])
        future[1, 32, 0] ^= 1
        self.assertFalse(metrics(*args)["improved"])
        args[2][:] = 1
        future[1, :, 0, 2] ^= 1
        self.assertEqual(metrics(*args)["stableDelta"], -33 / 16384)

    def test_accuracy_loss_and_uncertainty_gates(self):
        args = fixture()
        h = args[-1]
        h["future"][0, :, 1] = h["future"][0, :, 0]
        h["future"][0, ::256, 1] ^= 1
        self.assertFalse(metrics(*args)["improved"])
        h["future"][0, 1, 1] ^= 1
        self.assertTrue(metrics(*args)["improved"])
        h["loss"][0, :, 1] = 1.0009
        self.assertFalse(metrics(*args)["improved"])
        h["loss"][0, :, 1] = 1
        h["loss"][0, :256, 1] = 1.5
        z = metrics(*args)
        self.assertGreater(z["delta"][1, 0], 0.001)
        self.assertEqual(z["interval"][1, 0, 0], 0)
        self.assertFalse(z["improved"])

    def test_bad_trace(self):
        args = fixture()
        args[-1]["risk"][0, 0, 0] = 1.01
        with self.assertRaisesRegex(ValueError, "risk"):
            metrics(*args)
        args[-1]["risk"][0, 0, 0] = 0
        args[-1]["loss"][0, 0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "loss"):
            metrics(*args)
