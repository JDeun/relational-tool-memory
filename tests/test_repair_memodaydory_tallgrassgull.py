import unittest

import numpy as np
import rtm_repair_memodaydory_tallgrassgull as m


class TestStudy(unittest.TestCase):
    def test_routes(self):
        trained = m.a.c.fit(196356001)
        for k in range(8):
            m.trial(196356001 + 100 * k, k, trained, 32)

    def test_abstain(self):
        self.assertIsNone(m.decide(np.ones(6)))
        self.assertEqual(m.decide(np.array([0, 0, 0, 0.8, 0, 0])), 3)

    def test_constant(self):
        R, F, _Y, fn = m.c.simulator(196356077, 1, True, "constant")
        self.assertIsNone(m.decide(m.probe(196356077, R, F, fn)))
