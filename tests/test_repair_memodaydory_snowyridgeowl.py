import unittest

import numpy as np
import rtm_repair_memodaydory_snowyridgeowl as m


class TestStudy(unittest.TestCase):
    def test_routes(self):
        trained = m.a.c.fit(189156001)
        for k in range(8):
            m.trial(189156001 + 100 * k, k, trained, 32)

    def test_rule(self):
        x = np.array([1, 2, 3])
        y = np.array([1, 1, 1])
        z = np.array([0, 2, 2])
        np.testing.assert_equal(m.protect(x, y, z), [1, 2, 2])
