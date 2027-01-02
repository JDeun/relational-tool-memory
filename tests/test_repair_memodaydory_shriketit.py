import unittest

import rtm_repair_memodaydory_shriketit as s


class Rank(unittest.TestCase):
    def test_rank(self):
        self.assertEqual(s.reduce_rows([[0, 1, 2], [0, 2, 4]])[1], [1])

    def test_merge(self):
        self.assertEqual(s.primitive((6, 9, 12, 15)), (2, 3, 4, 5))
