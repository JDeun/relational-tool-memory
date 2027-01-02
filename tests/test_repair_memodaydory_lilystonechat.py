import unittest

import numpy as np
import rtm_repair_memodaydory_lilystonechat as m


class TestStudy(unittest.TestCase):
    def test_routes(self):
        trained = m.a.c.fit(203956001 + 50)
        for k in range(8):
            m.trial(203956001 + 100 * k, k, trained, 32)

    def test_cube(self):
        seed = 203956009
        R, _F, M, _, _, _ = m.u.circuit(seed, 2)
        X, row = m.plan(seed, R, M, 1)
        for j in range(2):
            x = m.net.design(X[j::2])
            np.testing.assert_array_equal(x.T @ x, np.eye(42) * 192)
            self.assertTrue((M[row[j::2], 1] == j).all())

    def test_blank(self):
        _, row = m.plan(203956030, np.ones((2, 4, 3)) / 3, np.ones((8, 8), bool), 0)
        self.assertEqual(row.size, 384)
