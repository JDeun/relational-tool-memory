import unittest

import numpy as np
import rtm_repair_memodaydory_blueheathpipit as a


class Split(unittest.TestCase):
    def test_folds(self):
        r = np.array([3, 5, 0, 2, 5, 3])
        np.testing.assert_array_equal(a.partition(r), [0, 1, 0, 1, 1, 0])
        f = np.zeros(6)
        y = np.ones(6)
        self.assertEqual(a.guard(y, f, y, r, a.partition(r))[:2], (1, 1))
        self.assertEqual(a.guard(y, f, f, r, a.partition(r))[:2], (0, 0))

    def test_one(self):
        s = 220956001
        row = a.trial(
            s,
            0,
            a.sample.net.core.a.c.fit(s + 50),
            a.sample.net.core.sensor.learn(s),
            a.train(s),
            64,
        )
        self.assertEqual(len(row["info"]["unseen"]), 72)
        self.assertEqual(row["scores"]["directfit"], row["scores"]["protected"])

    def test_variation(self):
        self.assertEqual(
            a.features(0, 0.5, [2, 2, 2000000, 2000000, 2, 2, 0, 2000000])[-1], 1
        )
