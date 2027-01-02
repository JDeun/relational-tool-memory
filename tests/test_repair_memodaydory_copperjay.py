import unittest

import rtm_repair_memodaydory_copperjay as t


class Hist(unittest.TestCase):
    def test_short(self):
        for p in t.g.PAIRS:
            k = t.count(p, 4, 0)
            self.assertEqual(k["classes"], 2)
            self.assertEqual(k["collisions"][0], 0)
            self.assertLessEqual(k["classes"], t.count(p, 4, 2)["classes"])
