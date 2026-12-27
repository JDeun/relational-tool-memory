import unittest

import rtm_repair_memodaydory_tody as t


class Cache(unittest.TestCase):
    def test_lookup(self):
        self.assertEqual(t.cost(0, 1), 1)
        self.assertEqual(t.cost(16, 1), 2)
        self.assertTrue(t.decide(8, 1, -1))
        self.assertFalse(t.decide(8, -1, 1))
