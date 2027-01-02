import unittest

import numpy as np
import rtm_repair_memodaydory_mistymeadowtern as m


class TestStudy(unittest.TestCase):
    def test_routes(self):
        trained = m.a.c.fit(194356001)
        for k in range(8):
            m.trial(194356001 + 100 * k, k, trained, 32)

    def test_frozen(self):
        L, _fee, _get, _order = m.panel(194356001)
        G, I, _p = m.values(0.5, L, np.ones((2, 1, 3)))
        np.testing.assert_allclose(G, 0.0, atol=1.0e-12)
        self.assertTrue((I >= 0).all())
