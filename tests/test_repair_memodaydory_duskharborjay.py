import unittest

import numpy as np
import rtm_repair_memodaydory_duskharborjay as m


class TestStudy(unittest.TestCase):
    def test_routes(self):
        trained = m.a.c.fit(195356001)
        for k in range(8):
            m.trial(195356001 + 100 * k, k, trained, 32)

    def test_duplicates(self):
        ids = np.tile([0, 0, 1], (2, 1))
        V = np.full((2, 5, 3), 0.5)
        _col, ok = m.certificate(ids, V, np.zeros((2, 5)), np.ones(2), np.zeros(2))
        self.assertFalse(ok.any())

    def test_negative(self):
        ids = np.tile([0, 0, 1], (2, 1))
        V = np.broadcast_to([1.0, 1.0, 0.0], (2, 5, 3))
        _col, ok = m.certificate(
            ids, V, np.zeros((2, 5)), np.array([-1.0, 1.0]), np.zeros(2)
        )
        self.assertFalse(ok.any())
