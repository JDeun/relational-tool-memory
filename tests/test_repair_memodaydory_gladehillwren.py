import unittest

import numpy as np
import rtm_repair_memodaydory_gladehillwren as d


class Gain(unittest.TestCase):
    def test_binary(self):
        y = np.array([[1.0, -1.0]])
        q = np.array([[1.0, 1.0], [1.0, -1.0]])
        for prior in (0.0, 0.1, 0.45, 0.5, 0.81, 1.0):
            p = np.array([prior, 1.0 - prior])
            args = (y, q, p, np.array([0.75, 0.75]), np.array([0.5, 0.5]))
            g = d.gain(*args)
            np.testing.assert_allclose(g, d.brute(*args), rtol=0.0, atol=1.0e-12)
            self.assertEqual(g[0], 0.0)
            if prior == 0.5:
                self.assertEqual(g[1], 0.25)

    def test_zero(self):
        v = np.zeros((2, 2))
        p = np.array([0.5, 0.5])
        np.testing.assert_array_equal(d.gain(v, v, p, p, p), [0.0, 0.0])

    def test_plan(self):
        s = 212356004
        par = d.net.train(s)
        w = d.core.a.c.fit(s + 50)
        for k in (0, 3, 7):
            v = d.trial(s + 100 * k, k, w, d.core.sensor.learn(s), par, 48)
            self.assertEqual(len(v["info"]["unseen"]), 64)
            self.assertEqual(len(v["info"]["planning"]), 18)
