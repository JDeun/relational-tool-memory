"""Synthetic path and grouping checks for R7266."""

import unittest

import numpy as np
from rtm_repair_softread_counts import counts


class SoftReadCounts(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(7266)
        self.index = rng.permutation(np.repeat(list(np.ndindex(8, 2, 2)), 4, axis=0))
        self.truth = 1 - 2 * self.index[:, 2]
        self.vote = np.zeros((2, 17, 4, 2, 2, 2, 128, 4), dtype=np.int8)
        self.mass = rng.dirichlet(np.ones(17), size=(5, 5))

    def result(self):
        return counts(self.index, self.vote, self.mass)

    def test_ties_groups_and_languages(self):
        self.vote[0, ..., 0] = self.truth
        self.vote[1, ..., 0] = -self.truth
        selected = (self.index[:, 0] == 5) & (self.index[:, 1] == 1)
        self.vote[1, ..., 1] = selected * self.truth
        expected = np.full((8, 2, 4), 0.5)
        expected[:, :, 0] = [1, 0]
        expected[5, 1, 1] = 0.75
        np.testing.assert_allclose(self.result(), expected, atol=1e-14)

    def test_joint_calibration_and_repetition(self):
        # Each repetition rate has a distinct calibration count.
        self.mass[0] = np.eye(5, 17)
        self.vote[..., 0] = -self.truth
        self.vote[:, 0, 0, 1, 1, 1, :, 0] = self.truth
        self.vote[:, 4, 2, 1, 0, 0, :, 1] = self.truth
        self.vote[:, 4, :, :, 0, 1, :, 2] = self.truth
        self.vote[:, :, :, :, 1, 1, :, 3] = self.truth
        result = self.result()
        # The fully repeating regime never yields a mixed pair.
        expected = [
            0.2 * 0.7 * 0.5 * 0.04,
            0.5 + 0.5 * 0.2 * 0.1 * 0.5 * 0.8,
            0.5,
            0.5 + 0.5 * (0.04 + 0.20) / 2,
        ]
        np.testing.assert_allclose(result, np.broadcast_to(expected, result.shape))
        self.mass[1:] = np.eye(5, 17)
        np.testing.assert_array_equal(self.result(), result)

    def test_invalid_inputs(self):
        for field in (self.index, self.mass, self.vote):
            original = field.flat[-1]
            field.flat[-1] = 8
            with self.assertRaises(ValueError):
                self.result()
            field.flat[-1] = original
        with self.assertRaises(ValueError):
            counts(self.index, self.vote[..., :0], self.mass)
        self.index[0, 1] ^= 1
        with self.assertRaises(ValueError):
            self.result()
