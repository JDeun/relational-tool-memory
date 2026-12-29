import unittest

import rtm_repair_memodaydory_redhillmagpie as m


class Delay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = m.a.c.fit(186156001)

    def test_delay(self):
        for k in range(8):
            info = m.trial(186156101 + k, k, self.model, 64)["info"]
            b, e, l, t = info["timing"]
            self.assertEqual(e + l, t)
            self.assertLessEqual(t, b)
            self.assertEqual(info["later_memory"], info["later_full"])

    def test_small(self):
        for k in range(8):
            m.trial(186156201 + k, k, self.model, 1)
