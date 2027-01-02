import unittest

import numpy as np
import rtm_repair_memodaydory_palegardenfinch as m


class TestStudy(unittest.TestCase):
    def test_routes(self):
        trained = m.a.c.fit(191156001)
        for k in range(8):
            m.trial(191156001 + 100 * k, k, trained, 32)

    def test_factor(self):
        op = m.a.c.fit(191156809)[1][2]
        _, nets = m.net.fit(191156809, op, factor=True)
        x = m.net.features(np.arange(-2, 3), np.linspace(0, 1, 5))
        for gate, up, down in nets:
            self.assertTrue(np.allclose(m.net.activate(x, gate, up)[:, 10:], 0))
