"""Synthetic full-grid and causal checks for the three direct predictors."""

import unittest
from itertools import product
from math import fsum

import numpy as np
from rtm_trace_direct import predict

GRID = (0.02, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50)


def brute(keys, counts, t, discount, pooled=False):
    # Independently sum over all 363 joint models without factorization,
    # recursion, or logs. Each group has a fresh equiprobable orientation.
    models = ((0, f, f) for f in GRID) if pooled else product(range(3), GRID, GRID)
    mass = []
    numerator = []
    for flag, zero, one in models:
        w = 1.0
        for j, (a, b) in enumerate(counts[:t].tolist()):
            f = one if keys[j, flag] else zero
            likelihood = (f**a * (1 - f) ** b + (1 - f) ** a * f**b) / 2
            w *= likelihood ** (discount ** (t - 1 - j))
        f = one if keys[t, flag] else zero
        mass.append(w)
        numerator.append(w * 2 * f * (1 - f))
    return fsum(numerator) / fsum(mass)


class TraceDirectTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(6039)
        self.keys = rng.integers(2, size=(3, 24, 3), dtype=np.int8)
        self.counts = rng.multinomial(8, [0.4, 0.3, 0.3], size=(3, 24))[..., :2]

    def test_full_joint_oracle(self):
        out = predict(self.keys, self.counts)
        self.assertEqual(out.shape, (3, 24, 3))
        self.assertEqual(out.dtype, np.float64)
        for i in range(3):
            for t in (0, 1, 2, 7, 16, 23):
                for arm, rate in enumerate((1.0, 0.5 ** (1 / 6), 1.0)):
                    target = brute(self.keys[i], self.counts[i], t, rate, arm == 2)
                    self.assertAlmostEqual(out[i, t, arm], target, places=13)
        self.assertGreater(np.max(abs(out[:, :, 0] - out[:, :, 1])), 1e-5)

    def test_current_counts_and_future_excluded(self):
        out = predict(self.keys, self.counts)
        for t in (0, 9, 23):
            k, c = self.keys.copy(), self.counts.copy()
            c[:, t:] = [0, 8]
            k[:, t + 1 :] = 1 - k[:, t + 1 :]
            changed = predict(k, c)
            np.testing.assert_array_equal(out[:, : t + 1], changed[:, : t + 1])
        self.assertTrue(
            np.any(out[:, 1:] != predict(self.keys, np.zeros_like(self.counts))[:, 1:])
        )

    def test_symmetries_and_separate_streams(self):
        x, y = self.keys, self.counts
        out = predict(x, y)
        swapped = y.copy()
        swapped[:, ::2] = swapped[:, ::2, ::-1]
        np.testing.assert_allclose(predict(x, swapped), out, atol=1e-14, rtol=0)
        perm = (x[:, :, [2, 0, 1]] ^ [1, 0, 1]).astype(bool)
        np.testing.assert_allclose(predict(perm, y), out, atol=1e-14, rtol=0)
        np.testing.assert_array_equal(predict(x[::-1], y[::-1]), out[::-1])
        np.testing.assert_array_equal(predict(np.zeros_like(x), y)[..., 2], out[..., 2])

    def test_empty_evidence_and_long_extreme_stream(self):
        prior = fsum(2 * f * (1 - f) for f in GRID) / len(GRID)
        y = np.zeros_like(self.counts)
        np.testing.assert_allclose(predict(self.keys, y), prior, atol=1e-14, rtol=0)
        y[:] = [4, 4]
        x = np.zeros_like(self.keys)
        out = predict(x, y)
        self.assertGreater(out[0, -1, 0], 0.49)
        self.assertAlmostEqual(out[0, -1, 0], brute(x[0], y[0], 23, 1.0), places=13)
        np.testing.assert_allclose(out[..., 0], out[..., 2], atol=1e-14, rtol=0)

    def test_invalid_shapes_flags_and_counts(self):
        x, y = self.keys, self.counts
        for k in (x[0], x[:, :23], x[..., 1:], x.astype(float), x + 1, -x, x[:0]):
            with self.assertRaises(ValueError):
                predict(k, y)
        for c in (
            y[0],
            y[:2],
            y[:, :23],
            y.astype(float),
            y.astype(bool),
            -y,
            np.full_like(y, 5),
            np.full_like(y, 255, dtype=np.uint8),
        ):
            with self.assertRaises(ValueError):
                predict(x, c)
