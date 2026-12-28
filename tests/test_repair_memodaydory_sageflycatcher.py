import unittest

import rtm_repair_memodaydory_sageflycatcher as r


class NewWires(unittest.TestCase):
    def test_new(self):
        self.assertEqual(len(r.SEEDS), 2)
        self.assertTrue(set(r.SEEDS).isdisjoint(r.base.SEEDS))
