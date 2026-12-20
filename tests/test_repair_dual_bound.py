"""Synthetic checks of the two pre-label first-inspection bounds."""

import unittest

import numpy as np
from rtm_repair_dual_bound import bound


class TestDualBound(unittest.TestCase):
    def setUp(self):
        self.cases = np.array([[1, 0], [1, 1], [0, 0], [0, 1]])
        self.law = np.zeros((3, 64, 2))
        self.law[:, 0] = [0.5, 0.5]
        self.rates = np.array([[0.75, 0.25, 0.125]] * 4)
        self.choices = np.zeros((2, 2, 3, 48, 4, 64), dtype=np.int8)

    def calculate(self):
        return bound(self.choices, self.cases, self.law, self.rates)

    def test_conflicts_and_one_topic_per_notice(self):
        self.choices[:, :, 1] = 1
        self.choices[:, :, 2, :, 0] = 1
        disagreement, loose, tight = self.calculate()
        for x in (disagreement, loose, tight):
            self.assertEqual(x.shape, (2, 2, 3))
            np.testing.assert_array_equal(x[..., 0], 0)
        np.testing.assert_array_equal(disagreement[..., 1], 1)
        np.testing.assert_array_equal(disagreement[..., 2], 0.25)
        np.testing.assert_array_equal(loose[..., 1], 0.25)
        np.testing.assert_array_equal(loose[..., 2], 0)
        np.testing.assert_array_equal(tight, 0)

    def test_mix_worlds_before_maximizing_and_ignore_null_histories(self):
        self.law[0, 0] = [1, 0]
        self.law[1, 0] = [0, 1]
        self.law[2, 0] = [0.25, 0.75]
        self.choices[:, :, 1, :, 0, 0] = 1
        self.choices[:, :, 2, :, :, 1:] = 1
        disagreement, loose, tight = self.calculate()
        np.testing.assert_allclose(disagreement[..., 1], 0.25)
        np.testing.assert_allclose(loose[..., 1], 0.5 / (6 * 4))
        np.testing.assert_allclose(tight[..., 1], loose[..., 1])
        for x in (disagreement, loose, tight):
            np.testing.assert_array_equal(x[..., 2], 0)

    def test_one_topic_can_differ_across_notices(self):
        self.choices[:, :, 1, :24, 1] = 1
        self.choices[:, :, 1, 24:, 2] = 1
        _, loose, tight = self.calculate()
        np.testing.assert_array_equal(loose[..., 1], 0.125)
        np.testing.assert_array_equal(tight[..., 1], 0.125)

    def test_direct_success_enumeration(self):
        rng = np.random.default_rng(77)
        self.law[:, :3] = rng.dirichlet(np.ones(6), size=3).reshape(3, 3, 2)
        self.choices[:] = rng.integers(2, size=self.choices.shape)
        self.rates[:] = [[0.8, 0.4, 0.2], [0.5, 0.1, 0.1], [0.6, 0.6, 0.3], [1, 0, 0]]
        disagreement, loose, tight = self.calculate()
        for model, seed, arm in np.ndindex(2, 2, 3):
            first = self.choices[model, seed, 0]
            other = self.choices[model, seed, arm]
            gain = np.zeros((48, 4, 3, 2))
            mass = 0.0
            for c, h, winner, world in np.ndindex(4, 3, 2, 3):
                weight = self.law[world, h, winner] / (3 * 4)
                a, b = first[:, c, h], other[:, c, h]
                mass += weight * np.mean(a != b)
                for topic in (0, 1):
                    risky = topic ^ self.cases[c, 1 - winner]
                    for high, low, _ in self.rates:
                        # Correct outputs require the uninspected operation to stay put.
                        p = np.where(a == risky, 1 - low, 1 - high)
                        q = np.where(b == risky, 1 - low, 1 - high)
                        gain[:, c, h, topic] += weight * (p - q) / 4
            idx = model, seed, arm
            self.assertAlmostEqual(disagreement[idx], mass)
            self.assertAlmostEqual(loose[idx], gain.max(axis=-1).sum() / 48)
            self.assertAlmostEqual(
                tight[idx], gain.sum(axis=(1, 2)).max(axis=-1).mean()
            )

    def test_reject_invalid_distributions_and_indices(self):
        for args in (
            (self.choices, self.cases, self.law * 2, self.rates),
            (self.choices, self.cases, self.law, np.array([[0.8, 0.6, 0.2]] * 4)),
            (self.choices, self.cases[[0, 0, 2, 3]], self.law, self.rates),
            (self.choices + 2, self.cases, self.law, self.rates),
        ):
            with self.assertRaises(ValueError):
                bound(*args)
