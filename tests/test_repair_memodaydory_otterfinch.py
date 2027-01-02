import unittest

import rtm_repair_memodaydory_otterfinch as r


class Units(unittest.TestCase):
    def test_skip_ties(self):
        self.assertEqual(r.sign([2, 0, 3, -1]), [2, 1, 1, "1/2", False])
        self.assertEqual(r.sign([0] * 4)[3], "1")

    def test_limit(self):
        self.assertFalse(r.sign([1] * 14 + [-1] * 6)[4])
        self.assertTrue(r.sign([1] * 15 + [-1] * 5)[4])
