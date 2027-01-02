import unittest

from rtm_repair_memodaydory_antbird import F, col, rank


class Check(unittest.TestCase):
    def test_clean(self):
        self.assertEqual(col(1, F(0), 2)[1, 1], F(9, 16))

    def test_copy(self):
        self.assertEqual(col(0, F(1), 3)[1, -1, 1], 0)

    def test_rank(self):
        self.assertEqual(rank([col(i, F(0), 2) for i in (1, -1, 0)]), 3)
