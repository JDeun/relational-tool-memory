"""Synthetic checks on retry allocation and revision. No pilot data."""

import unittest

import numpy as np
from rtm_repair_memodaydory_trust import choose, seal


class RetryTrust(unittest.TestCase):
    def test_unreliable_source(self):
        margins = np.array([[0.1, 1.0, 3.0], [2.0, 0.01, 1.0]])
        p = np.array([0.5, 0.01, 0.1])
        picks = choose(margins, p)
        np.testing.assert_array_equal(picks, [[0, 1], [1, 1], [0, 0]])
        np.testing.assert_array_equal(picks, choose(-margins, 1 - p))
        np.testing.assert_array_equal(choose(margins, np.full(3, 0.5))[1], [0, 0])
        with self.assertRaises(ValueError):
            choose(margins, np.array([-1.0, 0.0, 0.0]))

    def test_recovery_and_shared_budget(self):
        old = np.ones((2, 32))
        p = np.zeros((2, 3, 2, 4, 32))
        p[..., 1::2, :] = 0.75
        s = np.tile(np.array([1.0, -2.0]), 128).reshape(2, 4, 4, 8)
        s[1] *= -1
        raw = seal(s, np.arange(32).reshape(4, 8), old, p)
        pred = raw["pred"]
        self.assertEqual(pred.shape, (7, 4, 2, 3, 2, 4, 4, 8))
        self.assertTrue(pred[5].all())
        np.testing.assert_array_equal(pred[0], ~pred[6])
        np.testing.assert_array_equal(pred[..., 0, :, :], pred[..., 2, :, :])
        np.testing.assert_array_equal(pred[..., 1, :, :], pred[..., 3, :, :])
        np.testing.assert_array_equal((pred[2:5] != pred[0]).sum(-1), 1)
        p[0, 0, 0, 2, 0] = 1
        with self.assertRaises(AssertionError):
            seal(s, np.arange(32).reshape(4, 8), old, p)
