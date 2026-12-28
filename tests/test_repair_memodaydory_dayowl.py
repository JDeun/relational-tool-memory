import unittest

import rtm_repair_memodaydory_dayowl as t


class Tie(unittest.TestCase):
    def test_ties(self):
        self.assertTrue(t.verify((3, 2, 1, 1))[2])
        self.assertFalse(t.verify((2, 3, 1, 1))[2])
        self.assertTrue(all(t.verify((8, 1, 1, 1))))
