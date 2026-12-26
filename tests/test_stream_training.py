import unittest

import numpy as np
import rtm_carry_online_budget_stream_training as training


class TrainingTests(unittest.TestCase):
    def test_ties(self):
        x = np.zeros((32, 9))
        weights, change, err = training.allocation(x, x)
        np.testing.assert_allclose(
            weights, np.broadcast_to(training.matching.W / 2, weights.shape), atol=1e-14
        )
        self.assertEqual(change, 0)
        self.assertLess(err, 1e-14)

    def test_reversal(self):
        x = np.broadcast_to(np.arange(32)[:, None], (32, 9))
        weights, change, err = training.allocation(x, -x)
        expected = training.matching.W * x / 31
        np.testing.assert_allclose(weights[0], expected, atol=1e-14)
        np.testing.assert_allclose(weights[1], expected[::-1], atol=1e-14)
        self.assertAlmostEqual(change, 1)
        self.assertLess(err, 1e-14)

    def test_invalid(self):
        for x in (np.zeros((31, 9)), np.full((32, 9), np.nan)):
            with self.assertRaises(ValueError):
                training.enumerate_pairs(x)
        for i in (-1, 4):
            with self.assertRaises(ValueError):
                training.path(i)
