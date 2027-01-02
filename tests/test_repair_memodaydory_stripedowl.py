import unittest

import rtm_repair_memodaydory_stripedowl as s


class Interval(unittest.TestCase):
    def test_same(self):
        self.assertEqual(s.decide([1] * 12)[0], 1)
        self.assertLess(s.decide([1] * 12)[1], 12)

    def test_opposite(self):
        self.assertEqual(s.decide([1, -1])[0], -1)
