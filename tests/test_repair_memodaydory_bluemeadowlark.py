import unittest

import rtm_repair_memodaydory_bluemeadowlark as r


class NewWires(unittest.TestCase):
    def test_new(self):
        self.assertEqual(len(r.SEEDS), 12)
        self.assertTrue(set(r.SEEDS).isdisjoint(r.base.SEEDS))
