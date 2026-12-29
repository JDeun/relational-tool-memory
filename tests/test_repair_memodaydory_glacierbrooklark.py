import unittest

import numpy as np
import rtm_repair_memodaydory_glacierbrooklark as b


class Deploy(unittest.TestCase):
    def test_timing(self):
        samples = [b.draw(174556001, k, 32, b.a.d.COEF) for k in [0, 2, 4]]
        np.testing.assert_array_equal(samples[0][3], samples[2][3])
        np.testing.assert_array_equal(samples[0][1], -samples[2][1])
        np.testing.assert_array_equal(samples[1][1], samples[2][1])
        np.testing.assert_array_equal(samples[1][2][0], samples[0][2][0])

    def test_same(self):
        _, _, log, rows = b.draw(174556002, 6, 64, b.a.d.COEF)
        np.testing.assert_array_equal(log[1], rows[4:])

    def test_trial(self):
        model = b.a.c.fit(174556003)
        params = b.a.train(174556003, model[0], 2048)
        for k in range(8):
            b.trial(174556101 + k, k, model, params, 48)
