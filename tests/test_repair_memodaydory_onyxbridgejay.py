import unittest

import numpy as np
import rtm_repair_memodaydory_onyxbridgejay as j


class Calibrated(unittest.TestCase):
    def test_zero(self):
        u = np.array([0.0, 0.5, 1.0])
        v = j.f.View(None, None, None, None, u)
        np.testing.assert_array_equal(j.adjust(v, 0).u, u)
        np.testing.assert_allclose(j.adjust(v, 2).u, [0, 0.25, 1])

    def test_budget(self):
        model = j.c.fit(174156001)
        p = j.calibrate(174156001, model, 48)
        self.assertLessEqual(max(p[2], p[4]), p[0] + 1e-8)

    def test_cases(self):
        model = j.c.fit(174156002)
        p = j.calibrate(174156002, model, 32)
        for k in range(8):
            j.trial(174156101 + k, k, model, p, 64)
