"""Synthetic cost and audit histories without model or experiment dependencies."""

import unittest

import numpy as np
from rtm_repair_memoparallel_history import schedule


def _law(n, p):
    law = np.array([1.0])
    for _ in range(n):
        law = np.convolve(law, [1 - p, p])
    return law


def _oracle(cost, rates, old, current):
    # Enumerate joint count histories. Compare the three losses directly,
    # including both decisions when the two rechecks alone tie.
    early, recent = np.indices((9, 5))
    short = (1 + recent) / 6
    pooled = (1 + early + recent) / 14
    decay = (1 + 0.25 * early + recent) / (2 + 0.25 * 8 + 4)
    forecast = np.stack((decay, short, pooled, (short + pooled) / 2), axis=-1)
    i, j, k, l = np.indices((13, 13, 9, 5)).reshape(4, -1)
    u = (1 + i[:, None]) / 14
    v = (1 + j[:, None]) / 14
    a, b = cost
    keep = a * u + b * v
    first = a * v + b * forecast[k, l]
    last = a * u + b * forecast[k, l]
    accept = np.minimum(first, last) < keep - 1e-12
    pick = (first < last - 1e-12) + 0.5 * (abs(first - last) < 1e-12)
    action = np.zeros((len(rates), len(old), 4, 3, 2))
    for m, (p, q) in enumerate(rates):
        orig = _law(12, p)[i] * _law(12, q)[j]
        for n, (e, r) in enumerate(zip(old, current, strict=True)):
            mass = orig * _law(8, e)[k] * _law(4, r)[l]
            action[m, n, :, 0, 0] = mass @ (~accept)
            action[m, n, :, 1, 1] = mass @ (accept * pick)
            action[m, n, :, 2, 0] = mass @ (accept * (1 - pick))
    return {"forecast": forecast, "action": action}


class TestParallelHistory(unittest.TestCase):
    def test_stable_shifted_and_repeated(self):
        args = (
            [0.125, 0.375],
            [[0.25, 0.1], [0.1, 0.25], [0.2, 0.2], [0.25, 0.1]],
            [0.1, 0.35, 0.6, 0.325, 0.1, 0.35],
            [0.1, 0.1, 0.6, 0.45, 0.1, 0.1],
        )
        actual = schedule(*args)
        for k, expected in _oracle(*args).items():
            self.assertEqual(actual[k].dtype, np.float64)
            np.testing.assert_allclose(actual[k], expected, atol=1e-12, rtol=0)
        actions = actual["action"]
        self.assertEqual(actions.shape, (4, 6, 4, 3, 2))
        np.testing.assert_array_equal(actions[0], actions[3])
        np.testing.assert_array_equal(actions[:, :2], actions[:, 4:])
        np.testing.assert_array_equal(actions[:, 0, 1], actions[:, 1, 1])
        np.testing.assert_allclose(actions.sum((-1, -2)), 1, rtol=0, atol=1e-15)
        np.testing.assert_allclose(
            actual["forecast"][::-1, ::-1], 1 - actual["forecast"]
        )

    def test_limiting_sources(self):
        action = schedule(
            [1, 2], [[0, 0], [1, 1], [1, 0], [0, 1]], [0, 1, 0], [0, 0, 1]
        )["action"]
        np.testing.assert_array_equal(action[0, :, :, 0, 0], 1)
        np.testing.assert_array_equal(action[1, 0, :, 1, 1], 0.5)
        np.testing.assert_array_equal(action[1, 0, :, 2, 0], 0.5)
        np.testing.assert_array_equal(action[2, 1, :, 1, 1], [1, 1, 0, 1])
        np.testing.assert_array_equal(action[2, 2, :, 1, 1], [0, 0, 1, 0])
        np.testing.assert_array_equal(action[3, 0, :, 2, 0], 1)
        np.testing.assert_array_equal(action[..., 0, 1], 0)
        np.testing.assert_array_equal(action[..., 1, 0], 0)
        np.testing.assert_array_equal(action[..., 2, 1], 0)

    def test_equal_loss_skips(self):
        # Recheck with eight early errors and zero recent ones estimates
        # 3/8 under decay. This is exactly the call boundary at costs 17,48.
        x = schedule([17, 48], [[1.0, 0.0]], [1.0], [0.0])
        self.assertEqual(x["forecast"][8, 0, 0], 3 / 8)
        self.assertEqual(x["action"][0, 0, 0, 0, 0], 1)
        higher = schedule([17.0000000001, 48], [[1.0, 0.0]], [1.0], [0.0])
        self.assertEqual(higher["action"][0, 0, 0, 1, 1], 1)
        # With two perfect original sources and a perfect recheck, the
        # pooled posterior is tied with keeping the original records.
        equal = schedule([1, 1], [[0, 0]], [0], [0])
        self.assertEqual(equal["action"][0, 0, 2, 0, 0], 1)

    def test_malformed_inputs(self):
        args = ([1, 2], [[0.1, 0.2]], [0.4], [0.2])
        for idx, replacement in (
            (0, [0, 1]),
            (0, [2, 1]),
            (0, [1, np.inf]),
            (1, [0.1, 0.2]),
            (1, [[0.2, -0.5]]),
            (2, [np.nan]),
            (2, []),
            (3, [0.1, 0.3]),
            (3, [[0.1]]),
            (3, [1.01]),
        ):
            with (
                self.subTest(idx=idx, value=replacement),
                self.assertRaises(ValueError),
            ):
                schedule(*args[:idx], replacement, *args[idx + 1 :])
