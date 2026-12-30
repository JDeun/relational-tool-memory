import unittest

import numpy as np
import rtm_repair_memodaydory_windblufftern as c


class Switch(unittest.TestCase):
    def test_ridge(self):
        X = np.array([[1.0, -1], [1, 0], [1, 1]])
        np.testing.assert_allclose(c.coeff(X, X[:, 1]), [0, 2 / 3])

    def test_run(self):
        s = 221356001
        par = c.train(s)
        row = c.trial(s, 0, c.core.a.c.fit(s + 50), c.core.sensor.learn(s), par, 64)
        self.assertEqual(len(row["info"]["unseen"]), 76)
        self.assertEqual(row["scores"]["protected"], row["scores"]["directfit"])
