import unittest

import rtm_repair_memodaydory_laurelmartin as l


class Check(unittest.TestCase):
    def test_parity(self):
        for p in l.a.S:
            d = l.law(4, p)
            self.assertEqual(sum(d.values()), 1)
            self.assertEqual(l.mean(d, [0, 2]), 0)
            self.assertEqual(l.mean(d, [0, 1, 2]), p * l.a.P**3)
