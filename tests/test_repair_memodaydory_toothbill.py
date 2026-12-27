import unittest

import rtm_repair_memodaydory_toothbill as t


class SignedCounts(unittest.TestCase):
    def test_cancellation(self):
        self.assertEqual(t.count([(1, 2), (2, 4)]), (1, 1))
        self.assertEqual(t.count([(1, 0), (0, 1), (2, -1)]), (1, 3, 2))
        self.assertEqual(t.count([(1, 0), (0, 0)]), (0,))

    def test_generic(self):
        self.assertEqual(
            t.count([(1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 1)]), (1, 4, 6, 3)
        )
