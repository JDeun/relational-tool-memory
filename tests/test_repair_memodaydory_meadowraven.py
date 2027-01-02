import unittest

import rtm_repair_memodaydory_meadowraven as r


class NewWires(unittest.TestCase):
    def test_new(self):
        self.assertEqual(len(r.SEEDS), 48)
        self.assertTrue(set(r.SEEDS).isdisjoint(r.base.SEEDS))
