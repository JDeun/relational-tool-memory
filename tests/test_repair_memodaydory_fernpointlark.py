import unittest

import numpy as np
import rtm_repair_memodaydory_fernpointlark as m


class TestStudy(unittest.TestCase):
    def test_routes(self):
        trained = m.a.c.fit(193356001)
        for k in range(8):
            m.trial(193356001 + 100 * k, k, trained, 32)

    def test_vertex(self):
        x = np.array([[1.0, -1.0], [1.0, -1.0]])
        q = np.zeros((2, 5, 2))
        self.assertTrue(m.vertex(x, np.ones(2), q, np.ones(2), np.zeros(2)).all())
