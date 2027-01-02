import unittest

import rtm_repair_memodaydory_sparrowlark as t


class Trust(unittest.TestCase):
    def test_undo(self):
        a, b, *_ = t.repair((1, 1, 1), [1, 1, 0])
        self.assertEqual(a[0], (9, 3, 8))
        self.assertEqual(b[0], (3, 9, 8))
        self.assertNotEqual(a[2], b[2])

    def test_neutral(self):
        self.assertEqual(t.score((1, 1, 1)), t.Q(1, 2))
