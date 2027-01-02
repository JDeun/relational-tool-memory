"""Synthetic checks of online audit evidence and its five decision controls."""

import unittest
from itertools import pairwise, product

import numpy as np
from rtm_repair_memoauditroute_replay import replay


class AuditReplayTest(unittest.TestCase):
    def test_exact_prefixes_and_normalization(self):
        # Every possible sequence of five observations, scored from every
        # latent path. The mass of all observation sequences must sum to one.
        inputs = np.zeros((32, 32), dtype=bool)
        inputs[:, :5] = list(product((False, True), repeat=5))
        mean, actions = replay(inputs)
        self.assertEqual(mean.shape, (32, 32))
        self.assertEqual(mean.dtype, np.float64)
        self.assertEqual(actions.shape, (32, 32, 5))
        self.assertEqual(actions.dtype, np.int64)
        rates = np.array([0.9, 0.5, 0.1])
        for length in range(1, 6):
            evidence = np.zeros(32)
            weighted = np.zeros(32)
            for path in product(range(3), repeat=length):
                mass = 1 / 3
                for left, right in pairwise(path):
                    mass *= 0.9 if left == right else 0.05
                p = rates[list(path)]
                likelihood = np.where(inputs[:, :length], p, 1 - p).prod(axis=1)
                evidence += mass * likelihood
                weighted += mass * likelihood * p[-1]
            self.assertAlmostEqual(evidence.sum() / 2 ** (5 - length), 1)
            np.testing.assert_allclose(
                mean[:, length - 1], weighted / evidence, atol=1e-14, rtol=0
            )
        self.assertTrue(((mean >= 0.1) & (mean <= 0.9)).all())

    def test_routing_controls_and_window(self):
        inputs = np.zeros((32, 32), dtype=bool)
        inputs[1] = True
        inputs[2, :5] = [True, False, False, True, False]
        means, actions = replay(inputs)
        np.testing.assert_allclose(means[:2, 0], [4.3 / 15, 10.7 / 15])
        np.testing.assert_array_equal(actions[0, 0], [2, 1, 0, 0, 2])
        np.testing.assert_array_equal(actions[1, 0], [1, 1, 0, 1, 1])
        np.testing.assert_array_equal(actions[2, :5, 4], [1, 0, 0, 0, 2])
        np.testing.assert_array_equal(actions[..., 1], 1)
        np.testing.assert_array_equal(actions[..., 2], 0)
        np.testing.assert_array_equal(actions[..., 3], actions[..., 0] == 1)
        np.testing.assert_array_equal(
            actions[..., 0],
            np.select([means >= 0.7 - 1e-12, means <= 0.3 + 1e-12], [1, 2], 0),
        )

    def test_no_future_or_other_stream_leakage(self):
        inputs = np.random.default_rng(18).random((32, 32)) < 0.5
        changed = inputs.copy()
        changed[0, 11:] ^= True
        for original, modified in zip(replay(inputs), replay(changed), strict=True):
            np.testing.assert_array_equal(original[:, :11], modified[:, :11])
            np.testing.assert_array_equal(original[1:], modified[1:])
        self.assertNotEqual(replay(inputs)[0][0, 11], replay(changed)[0][0, 11])

    def test_invalid_audit(self):
        for invalid in (np.zeros((32, 33), dtype=bool), np.ones((32, 32), dtype=int)):
            with self.assertRaises(ValueError):
                replay(invalid)
