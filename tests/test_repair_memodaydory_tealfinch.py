import unittest

import rtm_repair_memodaydory_tealfinch as t


class Self(unittest.TestCase):
    def test_diagonal(self):
        self.assertEqual(t.contract(({8: 7}, 49), 0)[1], [0] * 8)
        self.assertEqual(t.contract(({8: 7}, 25), 0)[1][0], 24)
        self.assertEqual(t.contract(({8: 7, 1: 6}, 85), 1)[1][1], 84)
