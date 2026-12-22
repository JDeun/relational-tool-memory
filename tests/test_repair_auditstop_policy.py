import unittest

import numpy as np
import rtm_repair_auditstop_policy as p


class Decide(unittest.TestCase):
    def setUp(self):
        self.joint = np.array([[0.4, 0.45, 0.05, 0.1], [0.4, 0.05, 0.45, 0.1]])
        self.channel = np.array([[[1.0, 0.0], [0.7, 0.7]]])

    def test_perfect(self):
        _, a, keep, s, v = p.solve(6, self.channel, self.joint)
        self.assertEqual(a[0].tolist(), [1, 1])
        np.testing.assert_array_equal(s, [1, 0])
        np.testing.assert_allclose(v, 0.89)
        self.assertEqual(keep[0], 0.5)

    def test_no_signal(self):
        for d, cost in ((0, 0), (3, 1)):
            _, a, _, s, v = p.solve(d, self.channel, self.joint, cost)
            np.testing.assert_allclose(v, 0.5)
            np.testing.assert_array_equal(s, [0, 0])
            self.assertFalse(a[0].any())

    def test_action(self):
        self.assertEqual(p.step((4, 0, 0, 0, 0), 1, 1), (4, 1, 1, 0, 0))
        with self.assertRaises(ValueError):
            p.step((14, 0, 0, 0, 0), 2, 1)
