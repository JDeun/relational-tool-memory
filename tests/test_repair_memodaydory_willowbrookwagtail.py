import unittest

import rtm_repair_memodaydory_willowbrookwagtail as m


class Replication(unittest.TestCase):
    def test_ranges(self):
        self.assertEqual(len(m.SEEDS), 8)
        self.assertTrue(set(m.SEEDS).isdisjoint(m.base.SEEDS))
