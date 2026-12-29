import unittest

import numpy as np
import rtm_repair_memodaydory_sugarmaplejay as j


class Budget(unittest.TestCase):
    def test_match(self):
        coef = j.e.train(171956001)[0]
        x = j.calibrate(171956001, coef, 64)
        a, (b, c) = j.b.calibrate(171956001, coef, 64)
        np.testing.assert_allclose([x[0], x[2], x[3]], [a, b, c])

    def test_cases(self):
        coef = j.e.train(171956002)[0]
        x = j.calibrate(171956002, coef, 64)
        for k in range(8):
            j.trial(171956101 + k, k, coef, x, 128)

    def test_plain(self):
        _, w, i, x, y, p, _ = j.h.run(171956201, 3, 256, j.d.COEF)
        v = j.independent(w, i, x, y, j.d.COEF)
        good = abs(v - 1) > 1e-8
        np.testing.assert_array_equal(v[good] > 1, p["independent"][good] < 0)
