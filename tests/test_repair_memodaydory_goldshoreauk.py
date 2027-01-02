import unittest

import numpy as np
import rtm_repair_memodaydory_goldshoreauk as m


class TestStudy(unittest.TestCase):
    def test_routes(self):
        trained = m.a.c.fit(199556001 + 50)
        for k in range(8):
            m.trial(199556001 + 100 * k, k, trained, 32)

    def test_xor(self):
        x = np.array([[True, True], [False, True], [True, False], [False, False]])
        np.testing.assert_array_equal(
            m.e.b.w.change(x, 0, 1, 4), m.e.b.w.change(~x, 0, 1, 4)
        )
