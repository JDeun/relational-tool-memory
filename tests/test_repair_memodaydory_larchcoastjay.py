import unittest

import numpy as np
import rtm_repair_memodaydory_larchcoastjay as a


class Pairs(unittest.TestCase):
    def test_gate(self):
        n = np.array([0, 50, 50])
        self.assertEqual(a.choose(np.full(3, 0.055 / 256), n), 0)
        self.assertEqual(a.choose(np.array([1.0, 0.1, 0.1]), n), 2)

    def test_shared(self):
        s = 215956001
        model = a.train(s)
        t = a.core.a.c.fit(s + 50)
        r = a.core.sensor.learn(s)
        self.assertEqual(model[6].shape, (8, 3))
        for k in (1, 6):
            x = a.trial(s + 100 * k, k, t, r, model, 48)
            self.assertEqual(x["scores"]["protected"], x["scores"]["fullroute"])
            self.assertEqual(sum(x["info"]["decision"][:4]), 1)
            self.assertEqual(len(x["info"]["unseen"]), 92)

    def test_no_action(self):
        w = [None] * 4 + [np.zeros((8, 2)), np.ones(2), np.zeros((8, 3))]
        self.assertFalse(a.select(w, np.ones((6, 8)), "row").any())
