import unittest

import rtm_repair_memodaydory_treeplover as t


class Polarity(unittest.TestCase):
    def test_law(self):
        self.assertEqual(sum(t.count(x, 5) for x in t.H), 8**4)
        self.assertEqual(t.count(7, 0), 350)

    def test_repeated(self):
        self.assertEqual(t.choose([3, 3, 3]), 3)
        self.assertEqual(t.vote((1, 6, 2)), 2)
