import unittest

import rtm_repair_memodaydory_orchidtern as t


class Hidden(unittest.TestCase):
    def test_prior(self):
        self.assertEqual(t.reward(9, 8, False), (8, 9))
        self.assertEqual(t.reward(9, 8, True), (0, 1))
        self.assertEqual(list(t.branches([2, 3], 1, (1, 10))), [(2, 27), (18, 3)])
