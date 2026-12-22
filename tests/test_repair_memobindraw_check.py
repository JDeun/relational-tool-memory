"""Synthetic crossed-reader panels with competing bilingual template effects."""

import unittest

import numpy as np
from rtm_repair_memobindraw_check import check
from rtm_repair_memobindraw_metrics import metrics


def _panel():
    ids = np.arange(128) % 64 % 12
    left = ids < 5
    flags = np.zeros((128, 2, 2, 4), bool)
    flags[:, :, 1, 0] = True
    flags[left, :, 1, 1] = True
    flags[~left, :, 1, 2] = True
    active = np.ones((128, 2), bool)
    direct = np.zeros((128, 11), bool)
    direct[left, 0] = True
    direct[~left, 10] = True
    return [flags, active, direct, np.ones(128, int), ids]


class RawReplayTest(unittest.TestCase):
    def test_reselect_after_bilingual_weighting(self):
        args = _panel()
        result = check(*args, metrics(*args))
        np.testing.assert_array_equal(result["pairs"], [256, 116, 140, 0])
        np.testing.assert_array_equal(result["delta"], [116 / 256] * 3)
        # The top method serves the larger of two disjoint sets of families.
        draw = np.random.default_rng(829904).integers(12, size=(4096, 12))
        big = (draw < 4).sum(axis=1)
        left = 12 * big + 10 * (draw == 4).sum(axis=1)
        right = 10 * (draw >= 5).sum(axis=1)
        margin = np.minimum(left, right) / (left + right)
        expected = np.quantile(margin, [0.025, 0.975])
        np.testing.assert_array_equal(result["interval"], np.tile(expected, (3, 1)))
        self.assertTrue(result["passes"].all())

    def test_internal_gate_and_direct_action_can_win_together(self):
        args = _panel()
        flags, active, direct, _, _ = args
        active[:, 0] = False
        direct[:, 7] = True
        flags[0, 0, 0, 0] = True
        result = check(*args, metrics(*args))
        self.assertEqual(result["pairs"][0], 255)
        self.assertEqual(result["task"][0, 0], 128)
        self.assertEqual(result["task"][0, 8], 255)
        self.assertEqual(result["delta"][2], (128 - 255) / 256)
        self.assertFalse(result["passes"][2])

    def test_audit_every_field_on_shuffled_data(self):
        rng = np.random.default_rng(123445)
        args = _panel()
        for arr in args[:-1]:
            arr[:] = rng.integers(2, size=arr.shape)
        rng.shuffle(args[-1])
        original = metrics(*args)
        check(*args, original)
        for key, value in original.items():
            with self.subTest(field=key):
                altered = value.copy()
                if value.dtype.kind == "b":
                    altered[-1] ^= True
                else:
                    altered.flat[-1] -= 1
                with self.assertRaises(AssertionError):
                    check(*args, {**original, key: altered})

    def test_malformed_inputs(self):
        args = _panel()
        result = metrics(*args)
        for i, wrong in enumerate(
            (
                args[0][:, :, :1],
                args[1].astype(int),
                args[2][:, :10],
                args[3] + 1,
                args[4] * 0,
            )
        ):
            replacement = args.copy()
            replacement[i] = wrong
            with self.assertRaises(ValueError):
                check(*replacement, result)
