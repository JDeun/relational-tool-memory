import unittest

import numpy as np
import rtm_repair_memodaydory_copperbrooktern as m


class TestStudy(unittest.TestCase):
    def test_routes(self):
        trained = m.a.c.fit(195556001)
        for k in range(8):
            m.trial(195556001 + 100 * k, k, trained, 32)

    def test_hidden_rival(self):
        ids = np.tile([0, 1], (2, 1))
        V = np.broadcast_to([0.35, 0.1], (2, 1, 2))
        _, ok = m.sparse.certificate(
            ids, V, np.full((2, 1), 0.55), np.ones(3), np.zeros(3)
        )
        self.assertFalse(ok.any())
