import unittest

import rtm_repair_memodaydory_rockgardenwren as t


class Learn(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = t.a.c.fit(182956001)
        cls.net = t.train(182956001, cls.model, 64)

    def test_width(self):
        self.assertEqual(self.net[0].shape, (21, 32))
        self.assertEqual(self.net[1].shape, (53,))

    def test_count(self):
        for k in range(8):
            row = t.m.trial(182956101 + k, k, self.model, 64, t.plans(self.net))
            self.assertEqual(row["info"]["risk"][3], row["info"]["typeonly"][3])
