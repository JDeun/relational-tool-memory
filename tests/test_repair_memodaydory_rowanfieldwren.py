import unittest

import numpy as np
import rtm_repair_memodaydory_rowanfieldwren as e


class Cycle(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fit = e.c.fit(170956001)

    def test_identity(self):
        _, _, _, x = e.observe(e.Cycle(170956002, 2, 64))
        p = e.channels(x, self.fit[1], 0)
        np.testing.assert_allclose(p[0], e.c.channels(x, self.fit[1])[0], atol=2e-12)

    def test_shift(self):
        _, _, _, x = e.observe(e.Cycle(170956003, 7, 64))
        p = e.channels(x, self.fit[1], 0)
        q = e.channels(x, self.fit[1], 1)
        np.testing.assert_allclose(p.sum(2), q.sum(2), atol=2e-12)
        self.assertGreater(abs(p - q).max(), 0.001)

    def test_types(self):
        for k in range(8):
            e.trial(170956101 + k, k, self.fit, 48)
