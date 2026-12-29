import unittest

import numpy as np
import rtm_repair_memodaydory_icewoodwren as m


class TestStudy(unittest.TestCase):
    def test_routes(self):
        trained = m.a.c.fit(191756001)
        for k in range(8):
            m.trial(191756001 + 100 * k, k, trained, 32)

    def test_peer(self):
        np.testing.assert_array_equal(m.pairs(np.array([0, 1, 0, 0])), [1, 1, 0, 0])
