import unittest

import numpy as np
import rtm_repair_memodaydory_marshwillowlark as r


class Control(unittest.TestCase):
    def test_gap(self):
        a = np.array([0.0, -0.1, -0.5])
        self.assertEqual(r.cutoff(a, np.ones(3), 3), 0.0)

    def test_limit(self):
        params = r.calibrate(172556001, r.j.d.COEF, (32, 64, 128))
        for p in params:
            self.assertLessEqual(max(p[2::2]), p[0] + 1e-8)

    def test_cases(self):
        coef = r.e.train(172556002)[0]
        levels = r.calibrate(172556002, coef, (32, 64, 128))
        for k in range(8):
            r.trial(172556101 + k, k, coef, levels, 64)
