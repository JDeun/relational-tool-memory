import unittest

import numpy as np
import rtm_repair_memodaydory_copperridgeauk as a


class Split(unittest.TestCase):
    def test_exposure(self):
        F = np.zeros((4, 6), bool)
        x = np.array([[0] * 6, [1] * 6], bool)
        ids = a.sample(
            218956002,
            F,
            (x, np.array([0, 1]), np.ones(2)),
            np.array([0, 0, 0, 1], bool),
        )
        np.testing.assert_array_equal(ids[:32], 3)
        np.testing.assert_array_equal(ids[32:], 1)

    def test_one(self):
        s = 218956001
        model = a.train(s)
        row = a.trial(
            s, 0, a.net.core.a.c.fit(s + 50), a.net.core.sensor.learn(s), model, 64
        )
        self.assertEqual(len(row["info"]["unseen"]), 80)
        self.assertEqual(row["info"]["exposure"][3], 512)
        self.assertEqual(row["scores"]["directfit"], row["scores"]["protected"])
