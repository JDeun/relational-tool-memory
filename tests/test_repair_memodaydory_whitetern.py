import unittest

import rtm_repair_memodaydory_whitetern as t


class Count(unittest.TestCase):
    def test_hand(self):
        self.assertEqual(t.trial(3, 2, 3, t.Random(7)), [54, 35])
        self.assertEqual(t.trial(1, 1, 1, t.Random(8)), [5, 6])
