import unittest

import rtm_repair_memodaydory_flaxswift as m


class Persistent(unittest.TestCase):
    def test_inversion(self):
        a, b = m.study()
        self.assertTrue(a[0] < 0 < b[0])
        self.assertTrue(a[2] < 1 < b[2])

    def test_limit(self):
        self.assertEqual(m.odds(m.Q(1)), 1)
        self.assertGreater(m.odds(m.Q(1, 81) ** 11), m.Q(1, 9))
