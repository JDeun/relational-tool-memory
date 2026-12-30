import unittest

import numpy as np
import rtm_repair_memodaydory_burnetcoastlark as b


class Acceptance(unittest.TestCase):
    def test_mean(self):
        X = np.ones((5, 6))
        Z = np.zeros((5, 9))
        Z[:, 2] = 0.8
        f, z = b.combine((X, Z))
        self.assertEqual(f.shape, (8,))
        np.testing.assert_allclose(z, 0.4)

    def test_repair(self):
        s = 217156001
        p = b.train(s)
        x = b.trial(s, 0, b.core.a.c.fit(s + 50), b.core.sensor.learn(s), p, 48)
        self.assertEqual(x["scores"]["undo"], x["scores"]["dirty"])
        self.assertEqual(x["scores"]["again"], x["scores"]["protected"])
        self.assertEqual(len(x["info"]["unseen"]), 84)
