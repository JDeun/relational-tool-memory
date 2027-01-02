import unittest

import rtm_repair_memodaydory_meadowowl as t


class Threshold(unittest.TestCase):
    def test_flip(self):
        for u, v, w in t.product((0, 1), repeat=3):
            a, b = t.rates(u, v, w, False)
            c, d = t.rates(u, v, w, True)
            self.assertEqual(a, c)
            self.assertEqual(b + d, 1)
