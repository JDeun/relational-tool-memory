import unittest
from itertools import product

import numpy as np
import rtm_carry_online_budget_confirmation_source_direction as m


class Direction(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(5659)
        self.grid = np.array(
            list(product(range(33), range(9), range(9))), dtype=np.int8
        )
        self.pairs = rng.integers([0, 0], [2673, 257], size=(64, 128, 2))
        self.fitted = np.tile([0.25, 0.75], (64, 1))
        self.p = rng.random((4, 2673))

    def test_signed_statistics_and_complement(self):
        self.fitted[3] = [0.17, 0.49]
        index, stats = m.estimate(self.p, self.pairs, self.fitted)
        self.assertEqual(index.shape, (64, 4))
        self.assertEqual(index.dtype, np.int64)
        self.assertEqual(stats.shape, (64, 4, 3))
        self.assertEqual(stats.dtype, np.float64)
        for r, j in ((0, 2), (3, 1), (63, 0)):
            low, high = self.fitted[r]
            d = np.array([self.p[j, row] - 0.5 for row, _ in self.pairs[r]])
            y = (self.pairs[r, :, 1] / 256 - (low + high) / 2) / (high - low)
            a = d @ d / 128
            b = d @ y / 128
            se = np.sqrt(np.sum((d * y - b) ** 2) / (127 * 128))
            np.testing.assert_allclose(stats[r, j], [a, b, se], atol=1e-15, rtol=0)
            self.assertEqual(
                index[r, j],
                round(16 * np.sign(b) * np.clip((abs(b) - 1.645 * se) / a, 0, 1)),
            )
        flipped, other = m.estimate(1 - self.p, self.pairs, self.fitted)
        np.testing.assert_array_equal(flipped, -index)
        np.testing.assert_array_equal(other, stats * [1, -1, 1])

    def test_zero_gap_flat_arm_rounding_and_clipping(self):
        self.fitted[0] = [0.3, 0.3]
        self.pairs[1:7, :, 1] = np.array([129, 131, 127, 125, 256, 0])[:, None]
        p = np.tile([[0.75], [0.5]], (1, 2673))
        with np.errstate(all="raise"):
            index, stats = m.estimate(p, self.pairs, self.fitted)
            direct = m.linear(self.grid, self.pairs, self.fitted)
        np.testing.assert_array_equal(index[:7, 0], [0, 0, 2, 0, -2, 16, -16])
        np.testing.assert_array_equal(stats[0, 0], [0.0625, 0, 0])
        np.testing.assert_array_equal(stats[:, 1], 0)
        np.testing.assert_array_equal(index[:, 1], 0)
        np.testing.assert_array_equal(direct[0], 0.5)

    def test_linear_against_augmented_least_squares(self):
        self.fitted[2] = [0.13, 0.46]
        self.pairs[7] = [0, 256]
        out = m.linear(self.grid, self.pairs, self.fitted)
        self.assertEqual(out.shape, (64, 2673))
        self.assertEqual(out.dtype, np.float64)
        self.assertEqual(out[7, 0], 1)
        self.assertEqual(out[7, -1], 0)
        np.testing.assert_allclose(out + out[:, ::-1], 1, atol=1e-14, rtol=0)
        a, b, c = self.grid.T / np.array([[16], [4], [4]]) - 1
        design = np.column_stack((a, b, c, a * b * c))
        for r in (0, 2, 7, 16):
            rows, bits = self.pairs[r].T
            low, high = self.fitted[r]
            y = (bits / 256 - (high + low) / 2) / (high - low)
            w = np.linalg.lstsq(
                np.vstack((design[rows], np.eye(4))), np.r_[y, np.zeros(4)], rcond=None
            )[0]
            np.testing.assert_allclose(
                out[r], np.clip(0.5 + design @ w, 0, 1), atol=1e-13, rtol=0
            )

    def test_invalid_inputs(self):
        for p in (self.p[:, :-1], self.p[:0], self.p * np.nan, self.p + 1):
            with self.assertRaises(ValueError):
                m.estimate(p, self.pairs, self.fitted)
        for grid in (self.grid[:-1], self.grid + 1, self.grid / 2):
            with self.assertRaises(ValueError):
                m.linear(grid, self.pairs, self.fitted)
        for pairs, fitted in (
            (self.pairs.astype(float), self.fitted),
            (self.pairs[:-1], self.fitted),
            (self.pairs + [2673, 0], self.fitted),
            (self.pairs + [0, 257], self.fitted),
            (-self.pairs, self.fitted),
            (self.pairs, self.fitted[::-1, ::-1]),
            (self.pairs, self.fitted[0]),
            (self.pairs, self.fitted + 0.25),
            (self.pairs, self.fitted * np.nan),
        ):
            with self.assertRaises(ValueError):
                m.estimate(self.p, pairs, fitted)
            with self.assertRaises(ValueError):
                m.linear(self.grid, pairs, fitted)


if __name__ == "__main__":
    unittest.main()
