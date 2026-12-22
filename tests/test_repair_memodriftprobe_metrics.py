"""Synthetic time paths and resampling checks for the one-probe decision study."""

import unittest

import numpy as np
from rtm_repair_memodriftprobe_metrics import evaluate


def fixture():
    target = np.tile([[6, 6], [6, 7], [7, 6], [7, 7]], (32, 1, 1))
    target[1::2] = 13 - target[1::2]
    truth = np.zeros((128, 24), dtype=int)
    paths = np.zeros((2, 128, 24, 4), dtype=int)
    # A single miss per 96 ticks for alternating after, three each for
    # active latest and before. Only the second answer is incorrect.
    paths[0, ::4, 0, 3] = 1
    paths[1, ::4, :3, 1:3] = 1
    choice = np.broadcast_to(np.arange(24) % 2, (2, 128, 24)).copy()
    obs = np.zeros_like(choice)
    amount = np.broadcast_to(13 - target[None, ..., None], (2, 32, 4, 2, 19)).copy()
    amount[..., 0] = target
    # Two contenders per family miss different subsets of service pairs.
    for a, b, n in ((1, 5, 8), (2, 6, 6), (9, 18, 10)):
        amount[:, n:, :, :, a] = target[n:]
        amount[:, :-n, :, :, b] = target[:-n]
    return (
        target,
        truth,
        {"amount": amount},
        {"choice": choice, "obs": obs, "paths": paths},
    )


class ProbeMetrics(unittest.TestCase):
    def test_resampling_reselects_three_families(self):
        z = evaluate(*fixture())
        self.assertEqual(z["byPair"].shape, (2, 32, 2, 4, 19))
        self.assertEqual(z["rate"].shape, (2, 2, 4, 19))
        self.assertEqual(z["interval"].shape, (2, 6, 2))
        for name in ("byPair", "rate", "interval", "delta"):
            self.assertEqual(z[name].dtype, np.float64)
        np.testing.assert_array_equal(
            z["delta"], np.tile([3, 3, 1, 30, 24, 18], (2, 1)) / 96
        )
        np.testing.assert_array_equal(z["improved"], True)
        np.testing.assert_array_equal(z["internal"], True)
        draw = np.random.default_rng(811002).integers(32, size=(4096, 32))
        for index, n in enumerate((10, 8, 6), 3):
            left = (draw < n).sum(1)
            right = (draw >= 32 - n).sum(1)
            expected = np.percentile(np.minimum(left, right) / 32, [2.5, 97.5])
            np.testing.assert_array_equal(
                z["interval"][:, index], np.tile(expected, (2, 1))
            )

    def test_time_level_replay(self):
        target, truth, y, h = fixture()
        # Different trajectories within every service pair, including a
        # nontrivial initial memory and simultaneous bit changes.
        pair, tick = np.indices(truth.shape)
        truth[:] = (pair + tick // 3) % 4
        for selector, memory in np.ndindex(2, 4):
            h["paths"][selector, :, :, memory] = (
                pair + selector + memory * (tick // 5)
            ) % 4
        y["amount"][1, ..., 0] = y["amount"][1, :, ::-1, :, 0]
        y["amount"][0, ::3, :, :, 12] = 6
        z = evaluate(target, truth, y, h, seed=3)
        reference = np.empty_like(z["byPair"])
        for group, selector, memory in np.ndindex(32, 2, 4):
            rows = slice(group * 4, group * 4 + 4)
            expected = target[group, truth[rows]]
            remembered = h["paths"][selector, rows, :, memory]
            actions = y["amount"][:, group][:, remembered]
            success = (actions == expected[None, ..., None]).all(axis=3)
            reference[:, group, selector, memory] = success.mean((1, 2))
        np.testing.assert_array_equal(z["byPair"], reference)
        rate = reference.mean(1)
        np.testing.assert_array_equal(z["rate"], rate)
        for m in range(2):
            active = rate[m, 1, 3]
            baseline = [
                rate[m, 1, 1, 0],
                rate[m, 1, 2, 0],
                rate[m, 0, 3, 0],
                max(active[9:]),
                max(active[1], active[5]),
                max(active[2], active[6]),
            ]
            np.testing.assert_allclose(
                z["delta"][m], active[0] - np.array(baseline), rtol=0, atol=1e-14
            )

    def test_observed_bit_and_correct_ignores(self):
        target, truth, y, h = fixture()
        # At tick zero the alternating choice reads the high bit. All
        # existing after errors are low-bit errors and therefore irrelevant.
        h["obs"][0, 0, 0] = 1
        h["paths"][0, 1, 1, 3] = 1
        h["choice"][1, :3, 0] = [0, 1, 0]
        h["paths"][1, :3, 0, 3] = [2, 2, 1]
        h["obs"][1, :3, 0] = [0, 1, 1]
        z = evaluate(target, truth, y, h)
        np.testing.assert_array_equal(z["ignored"], [2, 3])
        np.testing.assert_array_equal(z["rightIgnored"], [1, 2])
        for name in ("ignored", "rightIgnored"):
            self.assertEqual(z[name].dtype, np.int64)

    def test_gates_require_margin_and_positive_lower_bound(self):
        for selector, memory in ((1, 1), (1, 2), (0, 3)):
            target, truth, y, h = fixture()
            h["paths"][selector, ::4, 0, memory] = 0
            z = evaluate(target, truth, y, h)
            self.assertFalse(z["improved"].any())
            self.assertFalse(z["internal"].any())
        target, truth, y, h = fixture()
        y["amount"][0, 1:, :, :, 13] = target[1:]
        y["amount"][1, :, :, :, 5] = target
        z = evaluate(target, truth, y, h)
        self.assertGreater(z["delta"][0, 3], 0.02)
        self.assertEqual(z["interval"][0, 3, 0], 0)
        np.testing.assert_array_equal(z["improved"], True)
        np.testing.assert_array_equal(z["internal"], False)

    def test_invalid_values(self):
        for field, bad in (("choice", 2), ("obs", -1), ("paths", 4)):
            target, truth, y, h = fixture()
            h[field].flat[0] = bad
            with self.assertRaises(ValueError):
                evaluate(target, truth, y, h)
        target, truth, y, h = fixture()
        for value in (truth[:127], truth.astype(float), truth - 1):
            with self.assertRaises(ValueError):
                evaluate(target, value, y, h)
        with self.assertRaises(ValueError):
            evaluate(target, truth, {"amount": y["amount"] + 1}, h)
