import unittest

import numpy as np
import rtm_repair_memodaydory_cherryplainswift as m


class Timing(unittest.TestCase):
    def test_latent(self):
        a = m.simulate(176356001, 0, 128, m.a.d.COEF)
        b = m.simulate(176356001, 6, 128, m.a.d.COEF)
        for x, y in zip(a[1], b[1]):
            np.testing.assert_array_equal(x, y)
        np.testing.assert_array_equal(a[0], -b[0])

    def test_twin(self):
        _, log, b = m.simulate(176356002, 2, 32, m.a.d.COEF)
        np.testing.assert_array_equal(log[1], b)

    def test_pred(self):
        s = m.a.c.fit(176356003)
        p = m.training(176356003, s[0], 2048)
        for k in range(8):
            m.trial(176356101 + k, k, s, p, 64)
