import unittest

import numpy as np
import rtm_repair_memodaydory_autumncreekjay as b


class Disagreement(unittest.TestCase):
    def test_pair(self):
        self.assertTrue(np.array_equal(b.hits(2, 3), [1, 0, 0]))
        self.assertTrue(np.array_equal(b.hits(1, 3), [0, 1, 0]))
        self.assertEqual(b.rank(b.second(np.ones(4) * 0.25)), 1)
        w = np.zeros((13, 3))
        x = np.ones(6)
        p, q = np.eye(4)[:2]
        self.assertIs(b.route(x, p, q, w), q)
        w[0, 2] = 1
        self.assertIs(b.route(x, p, q, w), p)
        self.assertIs(b.route(x, p, q, w, True), q)

    def test_transfer(self):
        s = 272366001
        weights, _ = b.f.develop(s + 30000, 1)
        model = b.train(b.d.calibrate(s + 40000, weights, 1))
        params = b.d.j.h.fit(s)
        report = b.d.trial(s, 3, "return", False, params, weights, model, b.predict)
        self.assertEqual(report["scores"]["memory"], report["scores"]["direct"])
