"""Small trees with known timing credits."""

import unittest

import numpy as np
import rtm_carry_delivery_attribution as study


class AttributionTests(unittest.TestCase):
    def test_cancel_before_sign(self):
        # Pairs (0,2) and (1,3) share the observable first bit.
        gains = np.array([[2.0, -1.0, -2.0, 1.0], [0.0] * 4])
        parts, _ = study.decompose(
            gains, np.full(4, 0.25), np.zeros((1, 4), bool), np.zeros((1, 4), int)
        )
        np.testing.assert_array_equal(parts[0], [[1, 0, 0], [0, 0, 0]])

    def test_repeated_wait_and_stop(self):
        g = np.repeat(np.array([[3.0], [1.0], [5.0]]), 8, axis=1)
        hit = np.ones((2, 8), bool)
        ranks = np.array([[2] * 8, [1] * 8, [0] * 8])
        parts, chosen = study.decompose(g, np.full(8, 0.125), hit, ranks)
        np.testing.assert_array_equal(chosen, [5, 1, 3])
        np.testing.assert_array_equal(parts[:, 1], [[2, 4, -2], [1, 0, -2], [0, 0, 0]])
        self.assertFalse(parts[:, 0].any())

    def test_prefix_masses(self):
        g = np.array([[3.0, 2.0, -1.0, 1.0], [1.0, 1.0, 1.0, 3.0]])
        weights = np.array([0.125, 0.25, 0.375, 0.25])
        hit = np.array([[False, True, False, True]])
        parts, chosen = study.decompose(g, weights, hit, np.array([[0, 1, 0, 1]]))
        np.testing.assert_array_equal(parts[0], [[0.5, 0, -0.5], [0.5, 0.25, 0]])
        self.assertEqual(chosen[0], 1.0)

    def test_future_bit(self):
        with self.assertRaises(AssertionError):
            study.decompose(
                np.ones((2, 4)),
                np.full(4, 0.25),
                np.zeros((1, 4), bool),
                np.array([[0, 0, 1, 1]]),
            )
