import unittest

import rtm_repair_memodaydory_orangewing as t


class HiddenDictionary(unittest.TestCase):
    def test_swap(self):
        self.assertEqual(
            t.equivalent((1,), [(0, 1, 1)]), t.equivalent((2,), [(0, 1, 1)])
        )
        self.assertNotEqual(
            t.equivalent((1,), [(1, 1, 0)]), t.equivalent((2,), [(1, 1, 0)])
        )
