import unittest

import numpy as np
import rtm_repair_memodaydory_snowhavenpipit as v


class TestDecision(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.t = v.b.fit(162956001)
        cls.tab = v.h.triples(cls.t[2].kernel, 6)[0]

    def test_copy(self):
        p = np.linspace(0, 1, 24)
        m = np.arange(24) % 2
        u, w = v.value(self.t, self.tab, p, 1.0, m, p, p[::-1])
        np.testing.assert_allclose(u, w, atol=2e-12, rtol=0)

    def test_control(self):
        for k in v.a.CASES:
            r = v.trial(162956200 + k, k, self.t, self.tab, 64)
            self.assertEqual(r["info"]["memory"], [0, 0.0])

    def test_equal(self):
        p = np.linspace(0.1, 0.9, 36)
        x, y = v.value(self.t, self.tab, p, 0.0, np.arange(36) % 2, p, p * 0)
        np.testing.assert_allclose(x, 1.0)
        np.testing.assert_allclose(y, 1.0)
