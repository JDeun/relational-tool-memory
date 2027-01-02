import unittest

import rtm_repair_memodaydory_sunlark as s


class Flip(unittest.TestCase):
    def test_erase(self):
        self.assertEqual(s.after(1, 0, 0), ((0, 2), (1, 1)))
        self.assertNotEqual(s.signature((1, 0, 0)), s.signature((0, 0, 1)))

    def test_mixed(self):
        self.assertEqual(s.signature((0, 0, 1, 1)), s.signature((0, 1, 1, 0)))
