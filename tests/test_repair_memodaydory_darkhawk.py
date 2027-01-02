import unittest

import rtm_repair_memodaydory_darkhawk as m


class Rank(unittest.TestCase):
    def test_equal(self):
        self.assertEqual(m.obs([1, 1], [[1, 1]]), [1] * 9)
        self.assertEqual(m.obs([1, 2], [[1, 1]]), [1] + [2] * 8)
