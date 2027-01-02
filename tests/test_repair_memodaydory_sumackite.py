import unittest

import rtm_repair_memodaydory_sumackite as t


class Pairs(unittest.TestCase):
    def test_mass(self):
        self.assertTrue(all(sum(u) == 8 for u in t.masses()))

    def test_adapt(self):
        self.assertEqual(t.path([1] * 8, 0, 1, 2), (2, 2, 2, 2))
