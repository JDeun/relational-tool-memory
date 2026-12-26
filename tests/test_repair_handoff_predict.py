import unittest

import numpy as np
import rtm_repair_handoff_predict as trial


class Handoff(unittest.TestCase):
    def test_crossing(self):
        delta = np.zeros((4, 2, 3))
        delta[0, :, -1] = np.log([3, 1 / 3])
        w = trial.carry(delta)
        np.testing.assert_allclose(w[:3, 0], 0.5)
        np.testing.assert_allclose(
            w[:, 1, :, 0], [[0.625, 0.375], [0.75, 0.25], [0.5, 0.5], [0.7, 0.7]]
        )
        np.testing.assert_allclose(w[0, 2, :, 0], [0.5625, 0.4375])
        np.testing.assert_allclose(w[3], 0.7)

    def test_reversibility(self):
        delta = np.zeros((4, 1, 96))
        delta[0] = 3.0
        delta[1] = -3.0
        w = trial.carry(delta)
        self.assertEqual(w[1, 1, 0, 0], 1.0)
        self.assertEqual(w[1, 2, 0, 0], 0.5)
        self.assertAlmostEqual(w[0, 2, 0, 0], 0.25)

    def test_no_current_or_future(self):
        delta = np.random.default_rng(3).normal(size=(4, 2, 3, 12))
        w = trial.carry(delta)
        delta[1, ..., 5:] += 3
        v = trial.carry(delta)
        np.testing.assert_array_equal(w[:, 0], v[:, 0])
        np.testing.assert_array_equal(w[:, 1, ..., :6], v[:, 1, ..., :6])
        np.testing.assert_array_equal(w[2:, 2:], v[2:, 2:])
        self.assertTrue(np.any(w[:2, 2:] != v[:2, 2:]))

    def test_bad_likelihood(self):
        for d in (np.zeros((3, 2, 3)), np.full((4, 2, 3), np.nan)):
            with self.assertRaises(ValueError):
                trial.carry(d)
