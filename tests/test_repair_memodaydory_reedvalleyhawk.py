import unittest

import numpy as np
import rtm_repair_memodaydory_reedvalleyhawk as h


class Transfer(unittest.TestCase):
    def test_slope(self):
        x = np.array([0.2, 0.8])
        self.assertEqual(h.solve(x, x)[0], 0)
        self.assertAlmostEqual(h.solve(x, x[::-1])[0], 0.5)

    def test_loss(self):
        _b, r = h.train(174356001, h.d.COEF, 2048)
        for w, x, z, t in r:
            self.assertLessEqual(t, min(x, z) + 1e-12)

    def test_trials(self):
        model = h.c.fit(174356002)
        params = h.train(174356002, model[0], 2048)
        for k in range(8):
            h.trial(174356101 + k, k, model, params, 48)
