"""Exhaustive small-sample checks for the highest-priority inspection."""

import unittest
from itertools import product

import numpy as np
from rtm_repair_dual_select import maximum


def _enumerate(priority, size):
    """Give each tied draw a vote, including repeated draws of the same type."""
    k = len(priority)
    wins = np.zeros(k, dtype=np.float64)
    for draws in product(range(k), repeat=size):
        best = max(priority[index] for index in draws)
        tied = [index for index in draws if priority[index] == best]
        for index in tied:
            wins[index] += 1 / len(tied)
    return wins / k**size


class TestRepairDualOrder(unittest.TestCase):
    def test_all_small_sizes_and_tie_patterns(self):
        sizes = np.arange(1, 5)
        for k in (3, 4):
            for levels in product((-2.0, 0.0, 1.5), repeat=k):
                with self.subTest(priority=levels):
                    row = np.array(levels)
                    expected = np.stack([_enumerate(row, int(n)) for n in sizes])
                    actual = maximum(row, sizes)
                    self.assertEqual(actual.shape, (4, k))
                    self.assertEqual(actual.dtype.kind, "f")
                    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12)

    def test_multiple_batch_axes_and_nonmonotone_sizes(self):
        priority = np.array(
            [
                [[2, 4, 3, 1], [1, 2, 1, 2], [-4, -2, -4, -3]],
                [[0, 0, 0, 0], [3, 3, 1, 0], [4, 1, 2, 3]],
            ],
            dtype=float,
        )
        sizes = np.array([4, 1, 3, 2])
        actual = maximum(priority, sizes)
        self.assertEqual(actual.shape, (2, 3, 4, 4))
        for idx in np.ndindex(priority.shape[:-1]):
            expected = np.stack([_enumerate(priority[idx], int(n)) for n in sizes])
            np.testing.assert_allclose(actual[idx], expected, rtol=0, atol=1e-12)

    def test_equal_priorities_stay_uniform(self):
        for k in (3, 4):
            priority = np.full((2, k), -1.25)
            actual = maximum(priority, np.array([1, 2, 4, 256]))
            np.testing.assert_allclose(actual, 1 / k, rtol=0, atol=1e-12)

    def test_large_sample_normalization_and_tied_maxima(self):
        priority = np.array([[0, 3, 1, 3], [2, -1, 0, 1], [1, 1, 0, 1]], dtype=float)
        actual = maximum(priority, np.array([1, 256]))
        self.assertEqual(actual.shape, (3, 2, 4))
        self.assertTrue(np.isfinite(actual).all())
        self.assertTrue((actual >= 0).all())
        np.testing.assert_allclose(actual.sum(axis=-1), 1, rtol=0, atol=1e-12)
        np.testing.assert_allclose(actual[:, 0], 0.25, rtol=0, atol=1e-12)
        for row, probabilities in zip(priority, actual[:, 1], strict=True):
            top = row == row.max()
            missed = (1 - top.mean()) ** 256
            np.testing.assert_allclose(
                probabilities[top], (1 - missed) / top.sum(), rtol=0, atol=1e-12
            )
            self.assertAlmostEqual(probabilities[~top].sum(), missed, places=12)
