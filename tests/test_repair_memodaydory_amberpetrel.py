import unittest

import rtm_repair_memodaydory_amberpetrel as r


class NewWires(unittest.TestCase):
    def test_new(self):
        self.assertEqual(len(r.SEEDS), 4)
        self.assertTrue(set(r.SEEDS).isdisjoint(r.base.SEEDS))
