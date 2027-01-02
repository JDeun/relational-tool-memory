"""Exhaustive independent comparison over each ordered pair of cut points."""

import unittest

import numpy as np
import rtm_trust_receipt_asymmetric as a


class AsymmetricTests(unittest.TestCase):
    def test_pair(self):
        rng = np.random.default_rng(1527)
        x = rng.integers(-5, 6, size=(6, 20)).astype(float)
        change = np.stack([x, -x], 1)
        witnesses = [
            (int(rng.integers(-30, 30)), rng.integers(-70, 70, (change.size, 5)))
            for _ in range(3)
        ]
        grid = a.grids(change)
        result = a.all_bounds(change, witnesses)
        brute = []
        for c, slope in witnesses:
            values = []
            for lower in grid[0]:
                neg = change <= -lower
                prior = np.logical_or.accumulate(neg, -1)
                vals = []
                for upper in grid[1]:
                    pos = change >= upper
                    labels = np.where(
                        neg,
                        1,
                        np.where(pos, np.where(prior, 4, 2), np.where(prior, 3, 0)),
                    )
                    vals.append(
                        c
                        + sum(
                            int(slope[labels.ravel() == j].sum(0).max())
                            for j in range(5)
                        )
                    )
                values.append(vals)
            np.testing.assert_array_equal(values, list(a.rows(change, grid, c, slope)))
            brute.append(values)
        self.assertEqual(int(result["upper"]["numerator"]), int(np.min(brute, 0).max()))

    def test_ceil(self):
        den = 7 * a.UNIT
        slope = np.array([[-19, 0, 14, 20]], dtype=object)
        c, v = a.rounded(1, slope, den)
        self.assertEqual(c, 1)
        np.testing.assert_array_equal(v, [[-2, 0, 2, 3]])
