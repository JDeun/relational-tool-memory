import unittest

import rtm_repair_memodaydory_stonewoodswift as m


class Gate(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = m.a.c.fit(185356001)
        cls.params = m.fit(185356001, cls.model, 32), m.m.fit(185356001, cls.model, 32)

    def test_trials(self):
        for k in range(8):
            m.trial(185356101 + k, k, self.model, self.params, 24)

    def test_threshold(self):
        w, th = self.params[0]
        self.assertIn(w, m.GRID)
        data, z = m.m.calibration(185356001, self.model, w, 32, m.value)
        self.assertEqual(m.m.skip(data["memory"], z, th).sum(), int(0.10 * len(z)))
