import unittest

import numpy as np
import rtm_repair_memodaydory_orchidvaleauk as d


class Coupling(unittest.TestCase):
    def test_bound(self):
        x = np.ones((2, 1))
        p, q = np.eye(2), np.eye(2)[::-1]
        self.assertTrue(0 <= d.project(x, p, q, p)[0] < 1e-4)
        self.assertTrue(0.9999 < d.project(x, p, q, q)[0] <= 1)

    def test_holdout(self):
        s = 272166001
        weights, _ = d.f.develop(s + 30000, 1)
        model = d.train(d.calibrate(s + 40000, weights, 1))
        params = d.j.h.fit(s)
        report = d.trial(s, 6, "again", True, params, weights, model)
        self.assertEqual(report["scores"]["memory"], report["scores"]["direct"])
