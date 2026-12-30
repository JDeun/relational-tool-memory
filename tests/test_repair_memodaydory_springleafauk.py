import unittest

import numpy as np
import rtm_repair_memodaydory_springleafauk as a


class Corrections(unittest.TestCase):
    def test_solve(self):
        np.testing.assert_allclose(a.solve(np.eye(3), np.ones(3)), np.full(3, 2 / 3))
        np.testing.assert_array_equal(
            a.solve(np.zeros((0, 3)), np.zeros(0)), np.zeros(3)
        )

    def test_mixing(self):
        x = np.array([1.0, -0.5, 0.8, -1.0])
        y = np.array([1.0, 1.0, -1.0, 2.0])
        z = a.mix(x, y[:, None], np.array([0, 1, 1, 1], bool), -x, np.array([0.5]))
        np.testing.assert_array_equal(z[0], [1.0, -0.25, 0.8, 0.0])

    def test_one(self):
        s = 217956001
        model = a.train(s)
        row = a.trial(
            s, 0, a.net.core.a.c.fit(s + 50), a.net.core.sensor.learn(s), model, 64
        )
        self.assertEqual(len(row["info"]["unseen"]), 76)
        self.assertEqual(sum(row["info"]["changedpairs"][::4]), 64)
        self.assertEqual(row["scores"]["directfit"], row["scores"]["protected"])
