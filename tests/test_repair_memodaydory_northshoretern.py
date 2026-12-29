import unittest

import rtm_repair_memodaydory_northshoretern as m


class Limits(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = m.a.c.fit(184956001)
        cls.params = m.fit(184956001, cls.model, 48)

    def test_trials(self):
        for k in range(8):
            m.trial(184956101 + k, k, self.model, self.params, 32)

    def test_count(self):
        x = m.np.repeat([1, 2, 3], 100)
        z = m.random(184956201, 300)
        threshold = m.cut(x, z, 0.1)
        mask = m.skip(x, z, threshold)
        self.assertEqual(mask.sum(), 30)
        self.assertEqual(mask[11], m.skip(x[11], z[11], threshold))

    def test_order(self):
        x = m.np.arange(100)
        z = m.random(184956301, 100)
        self.assertEqual(m.cut(x, z, 0.1)[0], 10)
