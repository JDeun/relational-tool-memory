"""Synthetic count-decoder checks with independent least-squares references."""

import unittest
from itertools import product

import numpy as np
import rtm_carry_online_budget_confirmation_source_decode as m


class TestDecoder(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(140)
        self.grid = np.array(list(product(range(33), range(9), range(9))), np.int16)
        self.x = rng.normal(size=(2673, 8)) * np.arange(1, 9) + 0.125
        self.pairs = rng.integers([0, 0], [1103, 257], size=(64, 128, 2))

    def test_against_augmented_least_squares(self):
        beta, center, scale, constant = m.decoder(self.x, self.grid, self.pairs)
        self.assertEqual(beta.shape, (64, 9, 3))
        for field in (center, scale, constant):
            self.assertEqual(field.shape, (64, 3))
        self.assertEqual(constant.dtype, np.bool_)
        self.assertFalse(constant.any())
        for i in (0, 12, 63):
            rows = self.pairs[i, :, 0]
            sample, target = self.x[rows], self.grid[rows]
            np.testing.assert_array_equal(center[i], target.mean(0))
            np.testing.assert_array_equal(scale[i], target.std(0))
            y = (target - target.mean(0)) / target.std(0)
            design = (self.x - sample.mean(0)) / sample.std(0) / np.sqrt(8)
            w = np.linalg.lstsq(
                np.vstack((design[rows], 0.01 * np.eye(8))),
                np.vstack((y, np.zeros((8, 3)))),
                rcond=None,
            )[0]
            actual = np.column_stack((self.x, np.ones(2673))) @ beta[i]
            np.testing.assert_allclose(actual, design @ w, atol=1e-12, rtol=0)

    def test_sample_only_and_no_confirmation_supervision(self):
        self.x[:1103, 4:] = 0.1
        self.pairs[0, :, 0] = 0
        self.pairs[1, :, 0] = np.tile([0, 9], 64)
        first = m.decoder(self.x, self.grid, self.pairs)
        self.x[1103:] *= 1e120
        self.pairs[..., 1] = 256 - self.pairs[..., 1]
        second = m.decoder(self.x, self.grid, self.pairs)
        for a, b in zip(first, second, strict=True):
            np.testing.assert_array_equal(a, b)
        beta, center, scale, constant = first
        np.testing.assert_array_equal(constant[0], True)
        np.testing.assert_array_equal(constant[1], [True, False, True])
        np.testing.assert_array_equal(center[1], [0, 0.5, 0])
        np.testing.assert_array_equal(scale[1], [1e-8, 0.5, 1e-8])
        np.testing.assert_array_equal(beta[:, 4:8], 0)
        np.testing.assert_array_equal(beta[0], 0)
        np.testing.assert_array_equal(beta[1, :, [0, 2]], 0)

    def test_direct_control_shrinkage_no_clipping_or_rounding(self):
        rows = [a * 81 + b * 9 + c for a, b, c in product((15, 17), (3, 5), (3, 5))]
        self.pairs[..., 0] = np.tile(rows, 16)
        self.x[:, :3] = self.grid
        self.x[:, 3:] = 0
        beta, center, scale, constant = m.decoder(self.x, self.grid, self.pairs)
        self.assertFalse(constant.any())
        np.testing.assert_array_equal(scale, 1)
        np.testing.assert_array_equal(center[0], [16, 4, 4])
        prediction = self.x @ beta[0, :8] + beta[0, 8]
        expected = (self.grid - [16, 4, 4]) * (16 / (16 + 0.0001))
        np.testing.assert_allclose(prediction, expected, atol=1e-12, rtol=0)

    def test_nonconstant_small_scale_is_floored_not_excluded(self):
        self.x[:] = 0
        self.x[:2, 0] = [-1e-10, 1e-10]
        self.pairs[..., 0] = np.tile([0, 1], 64)
        beta, _, _, _ = m.decoder(self.x, self.grid, self.pairs)
        gram = 128 * (1e-10 / 1e-8) ** 2 / 8
        np.testing.assert_allclose(
            beta[:, 0, 2] * 1e-10, gram / (gram + 0.0001), atol=1e-13, rtol=0
        )

    def test_invalid_inputs(self):
        for x, grid, pairs in (
            (self.x[:, :-1], self.grid, self.pairs),
            (self.x.astype(np.float32), self.grid, self.pairs),
            (self.x * np.nan, self.grid, self.pairs),
            (self.x, self.grid[::-1], self.pairs),
            (self.x, self.grid.astype(float), self.pairs),
            (self.x, self.grid, self.pairs[:, :-1]),
            (self.x, self.grid, self.pairs.astype(float)),
        ):
            with self.assertRaises(ValueError):
                m.decoder(x, grid, pairs)
        for j, value in ((0, -1), (0, 2673), (1, 257)):
            pairs = self.pairs.copy()
            pairs[0, 0, j] = value
            with self.assertRaises(ValueError):
                m.decoder(self.x, self.grid, pairs)


if __name__ == "__main__":
    unittest.main()
