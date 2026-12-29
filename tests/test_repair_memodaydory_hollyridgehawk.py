import unittest

import numpy as np
import rtm_repair_memodaydory_hollyridgehawk as m


class TestStudy(unittest.TestCase):
    def test_routes(self):
        trained = m.a.c.fit(203556001 + 50)
        for k in range(8):
            m.trial(203556001 + 100 * k, k, trained, 32)

    def test_balance(self):
        seed = 203556003
        R, _F, M, _, ask, _ = m.u.circuit(seed, 2)
        X, row, _, _ = m.plan(seed, R, M, 0)
        self.assertEqual(M[row, 0].sum(), 96)
        first = ask(X[:192], row)
        np.testing.assert_array_equal(first, m.u.circuit(seed, 2)[4](X[:192], row))

    def test_missing(self):
        R = np.ones((2, 3, 4)) / 4
        _, idx, _, _ = m.plan(203556010, R, np.zeros((6, 8), bool), 3)
        self.assertEqual(len(idx), 192)
