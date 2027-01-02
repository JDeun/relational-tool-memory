import unittest

import numpy as np
import rtm_repair_memodaydory_raincedargull as m


class TestStudy(unittest.TestCase):
    def test_routes(self):
        trained = m.a.c.fit(194556001)
        for k in range(8):
            m.trial(194556001 + 100 * k, k, trained, 32)

    def test_uninformative(self):
        L = np.full((16, 2, 4), 0.25)
        U = np.array([[[0.2], [0.8]], [[0.9], [0.1]]])
        np.testing.assert_allclose(m.decision.values(0.5, L, U)[0], 0.0, atol=1.0e-12)
