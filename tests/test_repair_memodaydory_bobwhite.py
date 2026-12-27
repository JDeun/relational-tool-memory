import unittest

import rtm_repair_memodaydory_bobwhite as b


class One(unittest.TestCase):
    def test_uniform(self):
        w = b.prior(4, 0, 0)
        self.assertEqual(b.hit(w), 2048)
        self.assertEqual(b.values(w, b.STRENGTH[0]), b.forecast(4, 0, 0, b.STRENGTH[0]))
        self.assertEqual(b.values(w, b.STRENGTH[0])[0], 32768)
