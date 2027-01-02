"""Synthetic bilingual noun-by-verb panels for R8314."""

import unittest

import numpy as np
from rtm_repair_memotimecross_metrics import metrics


def _panel():
    noun, verb = divmod(np.arange(128) % 64, 8)
    allow = np.zeros((128, 2, 2, 6), bool)
    allow[:, :, 1, 0] = True
    return [allow, noun, verb, np.zeros((128, 2, 2), int), np.zeros((128, 2))]


class TimeCrossTest(unittest.TestCase):
    def test_independent_cross_and_best_control_on_every_draw(self):
        args = _panel()
        allow, noun, verb = args[:3]
        for method, keep in enumerate(
            (noun < 4, verb < 2, noun < verb, noun > verb, noun == verb), 1
        ):
            allow[keep, :, 1, method] = True
        z = metrics(*args)
        np.testing.assert_array_equal(z["delta"], [0.5, 0.75, 36 / 64])
        draws = np.random.default_rng(831404).integers(8, size=(4096, 2, 8))
        n, v = draws[:, 0, :, None], draws[:, 1, None, :]
        alternatives = np.stack([n < v, n > v, n == v]).sum(axis=(2, 3))
        gaps = np.stack(
            (
                (n >= 4).mean((1, 2)),
                (v >= 2).mean((1, 2)),
                1 - alternatives.max(axis=0) / 64,
            )
        )
        np.testing.assert_array_equal(
            z["interval"], np.percentile(gaps, [2.5, 97.5], axis=1).T
        )
        self.assertTrue(z["improved"])
        self.assertTrue(z["better"])

    def test_orders_and_languages_kept_together(self):
        args = _panel()
        allow = args[0]
        allow[:64, :, 1, 1] = True
        allow[:, 0, 1, 2] = True
        allow[:, :, 0, 3] = True
        allow[:, :, 1, 3] = True
        permutation = np.random.default_rng(124).permutation(128)
        z = metrics(*(a[permutation] for a in args))
        np.testing.assert_array_equal(z["counts"][1], [128, 256, 128, 64])
        np.testing.assert_array_equal(z["counts"][2], [128, 256, 128, 0])
        np.testing.assert_array_equal(z["counts"][3], [256, 0, 0, 0])
        np.testing.assert_array_equal(z["interval"], [[0.5, 0.5], [0.5, 0.5], [1, 1]])

    def test_transfer_revocations_and_drift_limits(self):
        args = _panel()
        allow, _, _, top, kl = args
        allow[:12, 0, 1, 0] = False
        allow[:12, 1, 0, 0] = True
        top[0, :, 1] = 9
        kl[0, 0] = 2.56
        z = metrics(*args)
        np.testing.assert_array_equal(z["counts"][0], [244, 244, 232, 116])
        self.assertTrue(z["transfer"])
        self.assertFalse(z["noRead"])
        self.assertEqual(z["changes"], 2)
        self.assertEqual(z["meanKL"], 0.01)
        top[1, 0, 0] = 1
        self.assertFalse(metrics(*args)["transfer"])
        top.fill(0)
        kl[0, 0] = 2.57
        self.assertFalse(metrics(*args)["transfer"])
        kl.fill(0)
        allow[12, 0, 0, 0] = True
        self.assertFalse(metrics(*args)["transfer"])
        allow[:, :, 0, 0] = False
        allow[12, 0, 1, 0] = False
        z = metrics(*args)
        self.assertTrue(z["noRead"])
        self.assertFalse(z["transfer"])

    def test_independent_comparison_gates(self):
        args = _panel()
        allow = args[0]
        allow[:, :, 1, 2] = True
        z = metrics(*args)
        self.assertFalse(z["improved"])
        self.assertTrue(z["better"])
        allow[:, :, 1, 2] = False
        allow[:, :, 1, 5] = True
        z = metrics(*args)
        self.assertTrue(z["improved"])
        self.assertFalse(z["better"])

    def test_malformed_inputs(self):
        args = _panel()
        for i, bad in enumerate(
            (
                args[0].astype(int),
                args[1] * 0,
                args[2] + 1,
                args[3] - 1,
                args[4] + np.nan,
            )
        ):
            changed = args.copy()
            changed[i] = bad
            with self.assertRaises(ValueError):
                metrics(*changed)
