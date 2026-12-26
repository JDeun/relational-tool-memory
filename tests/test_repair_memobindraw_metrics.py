"""Synthetic paired gate and action comparisons for the raw-text controls."""

import unittest

import numpy as np
from rtm_repair_memobindraw_metrics import metrics


def _data():
    flags = np.zeros((128, 2, 2, 4), bool)
    flags[:, :, 1] = True
    # A write after revocation fails even if the task action was right.
    flags[:, 1, 0, 1] = True
    flags[:, 0, 1, 2] = False
    flags[:, :, 0, 3] = True
    target = np.arange(128) % 2
    active = np.broadcast_to(target[:, None], (128, 2)).astype(bool)
    direct = np.broadcast_to(1 - target[:, None], (128, 11)).astype(bool)
    return flags, active, direct, target, np.arange(128) % 64 % 12


class RawMetricsTest(unittest.TestCase):
    def test_actions_and_reversed_order(self):
        flags, active, direct, target, template = _data()
        active[:, 0] ^= True
        direct[:96, 10] = target[:96]
        z = metrics(flags, active, direct, target, template)
        self.assertEqual(set(z), {"pairs", "task", "delta", "interval", "passes"})
        np.testing.assert_array_equal(z["pairs"], [256, 128, 128, 0])
        want = np.zeros((4, 12), int)
        want[:, 0] = [128, 0, 128, 0]
        want[:, 11] = [192, 96, 96, 0]
        np.testing.assert_array_equal(z["task"], want)
        np.testing.assert_allclose(z["delta"], [0.5, 0, -0.25])
        np.testing.assert_array_equal(z["passes"], [True, False, False])
        # Order affects only the writer. Perfect classification is still required.
        active[:] = active[:, ::-1].copy()
        z = metrics(flags, active, direct, target, template)
        np.testing.assert_array_equal(z["task"][:, 0], [128, 128, 0, 0])
        np.testing.assert_array_equal(z["task"][:, 1:], want[:, 1:])

    def test_per_draw_best_and_actual_number_of_pairs(self):
        flags, active, direct, target, template = _data()
        left = template < 6
        flags[:, :, 0] = False
        flags[:, :, 1, 1] = left[:, None]
        flags[:, :, 1, 2] = ~left[:, None]
        flags[:, :, 1, 3] = False
        direct[left, 0] = target[left]
        direct[~left, 7] = target[~left]
        z = metrics(flags, active, direct, target, template)
        draw = np.random.default_rng(829904).integers(12, size=(4096, 12))
        size = np.where(draw < 4, 12, 10)
        left_n = (size * (draw < 6)).sum(axis=1)
        right_n = size.sum(axis=1) - left_n
        difference = np.minimum(left_n, right_n) / (left_n + right_n)
        bounds = np.percentile(difference, [2.5, 97.5])
        np.testing.assert_allclose(z["interval"], np.tile(bounds, (3, 1)))
        np.testing.assert_allclose(z["delta"], 60 / 128)
        np.testing.assert_array_equal(z["passes"], True)
        order = np.random.default_rng(333).permutation(128)
        moved = metrics(*(a[order] for a in (flags, active, direct, target, template)))
        for key, want in z.items():
            np.testing.assert_array_equal(moved[key], want)

    def test_interval_and_point_gates(self):
        flags, active, direct, target, template = _data()
        flags[:, :, 0, 3] = template[:, None] == 0
        direct[:, 0] = target
        direct[:2, 0] ^= True
        z = metrics(flags, active, direct, target, template)
        self.assertGreater(z["delta"][0], 0.02)
        self.assertEqual(z["interval"][0, 0], 0)
        self.assertEqual(z["delta"][2], 4 / 256)
        np.testing.assert_array_equal(z["passes"], False)

    def test_validation(self):
        args = list(_data())
        for k, bad in enumerate(
            (
                args[0].astype(int),
                args[1][:, :1],
                args[2][:, :10],
                args[3] + 1,
                args[4] * 0,
            )
        ):
            values = args.copy()
            values[k] = bad
            with self.subTest(k=k), self.assertRaises(ValueError):
                metrics(*values)
