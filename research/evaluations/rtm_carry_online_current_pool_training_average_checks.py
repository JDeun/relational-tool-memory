"""Test the training-mean controls without reading any held outcomes."""

import unittest

import numpy as np
from rtm_carry_online_current_pool_training_average import averages


class TrainingControls(unittest.TestCase):
    def test_weighting(self):
        rng = np.random.default_rng(274501)
        raw = rng.normal(size=(5, 3, 4, 4))
        bits = rng.integers(2, size=raw.shape[:3])
        w = np.array([0.1, 0.3, 0.6])
        a, b, c, m = averages(raw, bits, w)
        repeated = np.tanh(np.repeat(raw, [1, 3, 6], axis=1))
        selection = np.repeat(bits, [1, 3, 6], axis=1)
        np.testing.assert_allclose(a, repeated.mean((0, 1, 2)))
        np.testing.assert_allclose(b, repeated.mean((0, 1)))
        for t in range(4):
            for r in (0, 1):
                chosen = repeated[:, :, t][selection[:, :, t] == r]
                self.assertAlmostEqual(m[r, t], len(chosen) / 10)
                np.testing.assert_allclose(c[r, t], chosen.mean(0))

    def test_fallback(self):
        x = np.arange(16, dtype=float).reshape(1, 1, 4, 4)
        _, b, c, m = averages(x, np.zeros((1, 1, 4)), np.ones(1))
        np.testing.assert_array_equal(c[0], b)
        np.testing.assert_array_equal(c[1], b)
        self.assertFalse(m[1].any())

    def test_tanh_before_average(self):
        x = np.array([[[[0.0]], [[2.0]]]])
        a, *_ = averages(x, np.zeros((1, 2, 1)), np.full(2, 0.5))
        self.assertAlmostEqual(a.item(), np.tanh(2) / 2)
        self.assertLess(a.item(), np.tanh(1))


if __name__ == "__main__":
    unittest.main()
