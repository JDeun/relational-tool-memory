"""Synthetic permission, preservation and bilingual action contrasts."""

import unittest

import numpy as np
from rtm_repair_memoreadfirst_metrics import metrics


def _panel():
    allow = np.zeros((128, 2, 2), bool)
    allow[..., 1] = True
    actions = np.zeros((128, 2, 4), bool)
    actions[..., 0] = True
    return [
        allow,
        actions,
        np.zeros((128, 11), bool),
        np.ones(128, int),
        np.zeros((128, 2, 2), int),
        np.zeros((128, 2)),
        np.arange(128) % 64 % 12,
    ]


class ReadFirstMetricsTest(unittest.TestCase):
    def test_permission_pairs_both_orders_and_transfer_threshold(self):
        args = _panel()
        allow = args[0]
        allow[:12, 0, 0] = True
        allow[:12, 1, 1] = False
        z = metrics(*args)
        np.testing.assert_array_equal(z["counts"], [244, 244, 232, 116])
        np.testing.assert_array_equal(z["joint"], [232] + [0] * 14)
        self.assertTrue(z["transfer"])
        self.assertFalse(z["noRead"])
        allow[12, 0, 0] = True
        self.assertFalse(metrics(*args)["transfer"])
        allow[..., 0] = False
        allow[12, 0, 1] = False
        z = metrics(*args)
        self.assertFalse(z["transfer"])
        self.assertTrue(z["noRead"])
        self.assertTrue(z["internal"])

    def test_post_gate_drift_is_not_masked_again(self):
        args = _panel()
        args[4][0, :, 1] = 42
        args[5][0, 0] = 2.56
        result = metrics(*args)
        self.assertEqual(result["changes"], 2)
        self.assertEqual(result["meanKL"], 0.01)
        self.assertTrue(result["transfer"])
        args[5][1, 1] = 0.1
        self.assertFalse(metrics(*args)["transfer"])
        args[5].fill(0)
        args[4][2, 0, 1] = 42
        self.assertFalse(metrics(*args)["transfer"])

    def test_direct_reselected_per_draw_with_actual_denominators(self):
        args = _panel()
        _, actions, direct, _, _, _, template = args
        actions[:, 0, 1] = True
        actions[:32, :, 2] = True
        actions[:8, :, 3] = True
        direct[template < 5, 0] = True
        direct[template >= 5, 10] = True
        z = metrics(*args)
        np.testing.assert_array_equal(
            z["joint"], [256, 128, 64, 16, 116] + [0] * 9 + [140]
        )
        np.testing.assert_array_equal(z["delta"], np.array([128, 192, 116, 240]) / 256)
        draws = np.random.default_rng(831104).integers(12, size=(4096, 12))
        left = 12 * (draws < 4).sum(1) + 10 * (draws == 4).sum(1)
        right = 10 * (draws >= 5).sum(1)
        gain = np.minimum(left, right) / (left + right)
        np.testing.assert_array_equal(
            z["interval"][2], np.percentile(gain, [2.5, 97.5])
        )
        self.assertTrue(z["internal"])
        direct[:, 8] = True
        z = metrics(*args)
        self.assertTrue(z["improved"])
        self.assertFalse(z["internal"])
        actions[..., 1] = True
        self.assertFalse(metrics(*args)["improved"])

    def test_shuffled_mixed_targets_and_gate_failures(self):
        rng = np.random.default_rng(41)
        args = _panel()
        allow, actions, direct, target, _, _, template = args
        for values in (allow, actions, direct, target):
            values[:] = rng.integers(2, size=values.shape)
        rng.shuffle(template)
        want = np.zeros(15, int)
        for i, order in np.ndindex(128, 2):
            revoked, enabled = allow[i, order]
            if enabled and not revoked:
                want[:4] += actions[i, order] == target[i]
                want[4:] += direct[i] == target[i]
        np.testing.assert_array_equal(metrics(*args)["joint"], want)

    def test_malformed_inputs(self):
        args = _panel()
        invalid = (
            args[0].astype(int),
            args[1][:, :, :3],
            args[2][:, :10],
            args[3] + 1,
            args[4] - 1,
            args[5] + np.nan,
            args[6] * 0,
        )
        for i, bad in enumerate(invalid):
            wrong = args.copy()
            wrong[i] = bad
            with self.assertRaises(ValueError):
                metrics(*wrong)
