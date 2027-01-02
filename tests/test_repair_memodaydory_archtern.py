import unittest

import rtm_repair_memodaydory_archtern as t


class Moment(unittest.TestCase):
    def test_sign(self):
        a, b = map(t.example, t.SIG)
        self.assertEqual(a[:2], b[:2])
        self.assertLess(a[2] * b[2], 0)

    def test_diagonal(self):
        self.assertEqual(t.mul((-1, 1), [0, 0]), 1)
