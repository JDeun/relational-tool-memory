import unittest

from rtm_repair_memodaydory_treecreeper import F, optimum, pack


class Codes(unittest.TestCase):
    def test_small(self):
        self.assertEqual(optimum(1, 1), 1)
        self.assertEqual(optimum(3, 3), F(3, 4))
        self.assertEqual(pack((1, 0, 1)), 5)
