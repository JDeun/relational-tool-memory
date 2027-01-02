import unittest

import numpy as np
import rtm_repair_memodaydory_tundrabeachtern as r


class Trust(unittest.TestCase):
    def test_renormalize(self):
        w = np.zeros((15, 4))
        w[0] = [-1.0, 0.5, 0.5, 0.0]
        p = np.ones(4) * 0.25
        q = r.correct(np.ones(6) / 6, p, p, w)
        self.assertEqual(q[0], 0)
        self.assertAlmostEqual(q.sum(), 1)

    def test_holdout(self):
        s = 272766001
        weights, _ = r.f.develop(s + 30000, 1)
        model = r.train(r.d.calibrate(s + 40000, weights, 1))
        self.assertTrue(np.all((model[0] >= 0) & (model[0] <= 1)))
        report = r.d.trial(
            s, 4, "stable", True, r.d.j.h.fit(s), weights, model, r.predict
        )
        self.assertEqual(report["scores"]["direct"], report["scores"]["memory"])
