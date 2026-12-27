import unittest

import rtm_repair_memodaydory_riverchat as r


class Reduction(unittest.TestCase):
    def test_same_address(self):
        a, b = (1, 1, 0, 0), (0, 0, 1, 1)
        self.assertEqual(r.reduce(a), r.reduce(b))
        self.assertEqual(r.read(0, a), r.read(0, b))
        self.assertNotEqual(r.read(2, a)[0], r.read(2, b)[0])

    def test_swap(self):
        self.assertEqual(r.fix((0, 1, 0, 1), 1), (1, 0, 0, 1))
