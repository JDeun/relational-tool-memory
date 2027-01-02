import unittest

import numpy as np
import rtm_repair_memodaydory_brightfirwren as m


class TestStudy(unittest.TestCase):
    def test_routes(self):
        trained = m.a.c.fit(194156001)
        for k in range(8):
            m.trial(194156001 + 100 * k, k, trained, 32)

    def test_swap(self):
        _R, flag, Q = m.device(194156001, 2, False, 0.0)
        np.testing.assert_allclose(Q.sum(2), 1.0)
        self.assertTrue(flag.any() and (~flag).any())
