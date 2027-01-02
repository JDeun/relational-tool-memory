"""Equal input histories must not receive opposite trust writes."""

import unittest

import numpy as np
import rtm_trust_coupled as check


class PairedLimits(unittest.TestCase):
    def test_opposing(self):
        curve = np.tile(np.eye(2), (32, 1, 1))
        pair = [[{"ranges": [(-16.0, 16.0)], "curve": curve}]] * 2
        y = np.array([[0.0] * 32, [1.0] * 32])
        d = check.both(pair, y, np.array([True]), 0.1)
        self.assertGreater(d["free"]["grid"], 0.1)
        self.assertEqual(d["tied"]["grid"], 0.0)
        self.assertLessEqual(d["tied"]["upper"], 9e-8)
        self.assertEqual(d["free"], check.both(pair, y, np.array([False]), 0.1)["tied"])

    def test_boundary(self):
        curve = np.tile(np.eye(2), (32, 1, 1))
        z = np.tile(np.array([[1.0, 0.0], [1.0, 0.0]]), (32, 1, 1))
        paths = [
            [
                {"ranges": [(-16.0, 0.8)], "curve": curve},
                {"ranges": [(0.8, 16.0)], "curve": z},
            ]
        ]
        value = check.evaluate(paths, [np.zeros(32)], 1.6)
        self.assertEqual(value[3], 0)
        self.assertAlmostEqual(value[0], 0.125)
        self.assertEqual(value[4], 0)
        self.assertLessEqual(value[1], 0)
