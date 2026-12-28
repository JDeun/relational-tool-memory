import unittest

import rtm_repair_memodaydory_crownwren as t


class Pair(unittest.TestCase):
    def test_first(self):
        self.assertEqual(t.seq(()), (21, 3, 1, 7))
        self.assertEqual(t.seq((1,)), (168, 24, 72, 504))
        self.assertIsNone(t.score(1)["example"])
