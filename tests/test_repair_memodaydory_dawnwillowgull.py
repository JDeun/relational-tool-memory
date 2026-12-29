import unittest

import numpy as np
import rtm_repair_memodaydory_dawnwillowgull as m


class TestStudy(unittest.TestCase):
    def test_routes(self):
        trained = m.a.c.fit(198756001 + 50)
        for k in range(8):
            m.trial(198756001 + 100 * k, k, trained, 32)

    def test_bound(self):
        self.assertIsNone(m.select(np.zeros(6), 192))
        self.assertIsNone(m.select(np.ones(6) * 192, 192))
        self.assertEqual(m.select(np.array([0, -80, 0, 0, 0, 0]), 192), (1, True))

    def test_complements(self):
        z = 198756041
        R, _, _, port = m.w.world(z, 3)
        _full, cut, _strict = m.monitor(z, R, port)
        self.assertEqual(cut, m.monitor(z, R, port, True))
        self.assertIn(cut[1], (48, 96, 144, 192))
