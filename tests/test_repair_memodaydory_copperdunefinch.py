import unittest

import rtm_repair_memodaydory_copperdunefinch as r


class Replication(unittest.TestCase):
    def test_new(self):
        self.assertEqual(len(r.SEEDS), 3)
        self.assertTrue(set(r.SEEDS).isdisjoint(r.base.SEEDS))
