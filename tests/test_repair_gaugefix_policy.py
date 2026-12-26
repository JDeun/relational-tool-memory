import unittest

import numpy as np
import rtm_repair_gaugefix_policy as p


class Anchor(unittest.TestCase):
    def setUp(self):
        self.history = np.broadcast_to(
            p.probe.SIGNS[:, None, :] * np.array([1, -1])[:, None], (8, 4, 2, 2)
        ).copy()
        self.current = np.tile(np.array([[1, 1], [-1, -1]]), (8, 1, 1))

    def test_withheld(self):
        x = p.plan(self.history, self.current)
        y = p.plan(self.history, -self.current)
        np.testing.assert_array_equal(x[..., 0, :], y[..., 0, :])
        np.testing.assert_array_equal(x[..., 1, :], -y[..., 1, :])

    def test_same_observations(self):
        x = p.plan(self.history, self.current)
        np.testing.assert_array_equal(x[0, 0, 0, 0, 0, 0, 0], x[0, 0, 1, 1, 1, 1, 0])
        np.testing.assert_array_equal(x[0, 0, 0, 0, 0, 0, 1], -x[0, 0, 1, 1, 1, 1, 1])

    def test_invalid(self):
        self.current[0, 0, 0] = 0
        with self.assertRaises(ValueError):
            p.plan(self.history, self.current)
