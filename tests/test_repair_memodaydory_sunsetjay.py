import unittest

import rtm_repair_memodaydory_sunsetjay as s


class Averaging(unittest.TestCase):
    def test_second(self):
        self.assertEqual(s.by_bit(False, s.Q(1, 8)), s.Q(7, 108))
        self.assertEqual(s.by_bit(True, s.Q(1, 4)), s.Q(5, 4))
