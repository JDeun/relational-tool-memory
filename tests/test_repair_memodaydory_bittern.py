import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_bittern as b


def answers():
    return [[[x, x] for x, _ in b.SIGNS] for _ in b.SUPPORT]


class Paid(unittest.TestCase):
    def test_threshold(self):
        law = [(Q(1, 2), Q(1, 2))] * 6 + [(Q(1, 8), Q(3, 8)), (Q(3, 8), Q(1, 8))]
        pred = answers()
        pred[6][1] = [1, 1]
        self.assertTrue(b.want(law, pred, 0, 1))
        self.assertFalse(b.want(law, pred, 0, 1, Q(1, 4)))
        self.assertFalse(b.want(law, pred, 0, 0))
        pred[6][1] = [1, -1]
        self.assertFalse(b.want(law, pred, 0, 1, Q(1, 8)))

    def test_no_change(self):
        self.assertFalse(b.want([(Q(1), Q(1))] * 13, answers(), 1, 2))

    def test_fixed_a(self):
        t = (Q(1, 2), Q(1, 2), Q(1, 2))
        table = b.truth_table(t)
        a = b.metric(table, answers(), ((False, True, True, False),) * 6)
        self.assertEqual(a[:4], (Q(3, 4), Q(3, 4), Q(3, 4), Q(1, 2)))
        self.assertEqual(a[-1], Q(3, 4) - b.FEE / 2)

    def test_not_independent(self):
        table = b.truth_table((Q(1, 2), Q(3, 4), Q(1, 2)))
        pred = [[[x, y] for x, y in b.SIGNS] for _ in b.SUPPORT]
        vals = b.metric(table, pred, ((False,) * 4,) * 6)
        self.assertEqual(vals[:3], (Q(3, 4), Q(3, 4), Q(1, 2)))

    def test_unsupported_grid(self):
        with self.assertRaises(ValueError):
            b.truth_table((Q(1, 3), Q(2, 3), Q(1, 3)))
