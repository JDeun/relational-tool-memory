import unittest

import rtm_repair_memodaydory_shearwing as t


class Linear(unittest.TestCase):
    def test_shift(self):
        self.assertEqual(
            t.matrix([[2]], [[3, 4, 5]]), [[6, 8, 10], [0, 6, 8], [0, 0, 6]]
        )
        self.assertEqual(t.rank(t.matrix([[1]], [[0, 1, 1]])), 2)
