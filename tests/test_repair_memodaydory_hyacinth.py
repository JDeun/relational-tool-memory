import unittest

import rtm_repair_memodaydory_hyacinth as q


class TestEdit(unittest.TestCase):
    def test_inverse(self):
        before = q.rebuild("0223", [1] * 4)
        hist = q.revise(before, 0, 1)
        self.assertEqual(hist, q.rebuild("1223", [1] * 4))
        self.assertEqual(q.revise(hist, 1, 0), before)

    def test_absent(self):
        with self.assertRaises(ValueError):
            q.revise(((1, 0, 0, 0),), 1, 2)

    def test_untouched(self):
        v = ((1, 2, 3, 4), (5, 6, 7, 8))
        self.assertEqual(q.revise(v, 1, 0)[1], v[1])
        self.assertEqual(v[0], (1, 2, 3, 4))
