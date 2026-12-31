import unittest

import rtm_repair_memodaydory_sandstonepipit as r


class Replication(unittest.TestCase):
    def test_new(self):
        self.assertEqual(len(r.SEEDS), 12)
        self.assertTrue(set(r.SEEDS).isdisjoint(r.base.SEEDS))
