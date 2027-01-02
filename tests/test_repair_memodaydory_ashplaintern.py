import unittest

import numpy as np
import rtm_repair_memodaydory_ashplaintern as m


class TestStudy(unittest.TestCase):
    def test_routes(self):
        trained = m.a.c.fit(193156001)
        for k in range(8):
            m.trial(193156001 + 100 * k, k, trained, 32)

    def test_strict(self):
        x = np.array([[1.0, -1.0], [1.0, -1.0]])
        self.assertTrue(m.safe(x, np.zeros(2), np.ones(2), np.zeros(2)).all())
        self.assertFalse(m.safe(x, np.array([0.0, 2.0]), np.ones(2), np.zeros(2)).any())
