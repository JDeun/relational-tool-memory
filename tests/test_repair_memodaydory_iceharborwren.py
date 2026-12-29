import unittest

import numpy as np
import rtm_repair_memodaydory_iceharborwren as m


class TestStudy(unittest.TestCase):
    def test_routes(self):
        trained = m.a.c.fit(196556001)
        for k in range(8):
            m.trial(196556001 + 100 * k, k, trained, 32)

    def test_shift(self):
        R, F, P = m.b.c.simulator(196556090, 3, False)
        U, G, Q = m.b.c.simulator(196556090, 3, False, "reversed")
        np.testing.assert_array_equal(F, G)
        np.testing.assert_array_equal(R, U)
        np.testing.assert_allclose(P.sum(2), 1)
        self.assertGreater(abs(P - Q).sum(), 0)
