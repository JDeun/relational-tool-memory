import unittest

import numpy as np
import rtm_repair_memodaydory_mulberrylark as m


class Positive(unittest.TestCase):
    def test_identity(self):
        self.assertEqual(m.TREES.shape, (16, 3))
        p = np.ones(16) / 16
        for q in m.approximations(p)[0].values():
            np.testing.assert_allclose(q, p)

    def test_pair(self):
        p = m.t.h.unit(np.exp(0.4 * m.PRODUCT[:, 0] - 0.36 * m.PRODUCT[:, 3]))
        a = m.check(p)
        self.assertLess(a["metrics"]["pair"][0], 1.0e-10)
        self.assertLess(a["metrics"]["tree"][0], 1.0e-10)
