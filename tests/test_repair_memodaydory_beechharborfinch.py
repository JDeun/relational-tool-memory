import unittest

import numpy as np
import rtm_repair_memodaydory_beechharborfinch as c


class Release(unittest.TestCase):
    def test_ties(self):
        base = np.zeros(2, int)
        for mode in range(4):
            x, y = c.variants(np.ones((2, 2)) * 0.5, base, np.zeros(2), base, mode)
            np.testing.assert_array_equal(x, base)
            np.testing.assert_array_equal(y, base)

    def test_conservative(self):
        base = np.zeros(2, int)
        p = np.array([[0.4, 0.6], [0.45, 0.55]])
        x, y = c.variants(p, base, np.array([0.15, 0.2]), base, 1)
        self.assertEqual(x.tolist(), [1, 0])
        self.assertEqual(y.tolist(), [0, 0])

    def test_trial(self):
        s = 214356001
        p = c.router.train(s)
        for k in (0, 7):
            x = c.trial(
                s + 100 * k, k, c.core.a.c.fit(s + 50), c.core.sensor.learn(s), p, 1, 48
            )
            self.assertEqual(x["scores"]["tworelease"], x["scores"]["picked"])
            self.assertEqual(len(x["info"]["unseen"]), 92)
            self.assertIn(c.choose([x]), range(4))
