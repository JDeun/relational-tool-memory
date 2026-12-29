import unittest

import numpy as np
import rtm_repair_memodaydory_maplefordjay as m


class TestStudy(unittest.TestCase):
    def test_routes(self):
        trained = m.a.c.fit(196156001)
        for k in range(8):
            m.trial(196156001 + 100 * k, k, trained, 32)

    def test_duplicates(self):
        R, F, Y, fn = m.simulator(196156050, 0, True)
        self.assertGreaterEqual(len(m.candidates(R, F, Y)[1]), 1)
        self.assertEqual(np.unique(F.reshape(-1, 6).T, axis=0).shape[0], 5)
        np.testing.assert_allclose(fn(F, np.zeros(R.shape[:2])).sum(2), 1.0)
