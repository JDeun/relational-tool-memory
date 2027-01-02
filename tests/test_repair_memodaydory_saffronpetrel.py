import unittest

import rtm_repair_memodaydory_saffronpetrel as m


class Holdout(unittest.TestCase):
    def test_window(self):
        self.assertEqual(len(set(m.PATHS)), 12)
        for u, v in m.PATHS:
            self.assertNotEqual(u, v)
            seq = m.sequence(u, v)
            self.assertEqual(seq[:3], (u,) * 3)
            self.assertEqual(seq[3:-1], (v,) * 2)
            self.assertEqual(seq[-1], u)
