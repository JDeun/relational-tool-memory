import unittest

import rtm_repair_memodaydory_coastsparrow as r


class NewWires(unittest.TestCase):
    def test_new(self):
        self.assertEqual(len(r.SEEDS), 32)
        self.assertTrue(set(r.SEEDS).isdisjoint(r.base.SEEDS))
