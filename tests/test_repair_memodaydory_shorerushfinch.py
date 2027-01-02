import unittest

import rtm_repair_memodaydory_shorerushfinch as r


class Replication(unittest.TestCase):
    def test_new(self):
        self.assertEqual(len(r.SEEDS), 16)
        self.assertTrue(set(r.SEEDS).isdisjoint(r.base.SEEDS))
