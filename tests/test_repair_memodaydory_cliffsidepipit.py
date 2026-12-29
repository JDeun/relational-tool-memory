import unittest

import numpy as np
import rtm_repair_memodaydory_cliffsidepipit as m


class TestStudy(unittest.TestCase):
    def test_routes(self):
        trained = m.a.c.fit(187156001)
        for k in range(8):
            m.trial(187156001 + 100 * k, k, trained, 32)

    def test_shrink(self):
        np.testing.assert_equal(m.shrink(np.array([-1, 0.5]), 1), [-0.25, 0.5])
