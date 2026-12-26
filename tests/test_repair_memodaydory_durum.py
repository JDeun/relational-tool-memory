import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_durum as d


class TestRules(unittest.TestCase):
    def test_leave_out(self):
        w = (2, 1, 1)
        self.assertTrue(d.protected(w, (1, 1, 1)))
        self.assertFalse(d.protected(w, (1, 1, -1)))
        self.assertFalse(d.protected(w, (4, 0, 0)))

    def test_weights(self):
        self.assertEqual(d.posterior([1] * 7), (Q(1, 2),) * 3)
        self.assertEqual(d.pair_hits((0, 0, 0), 3), 10)

    def test_stop_value(self):
        self.assertEqual(
            sum(d.values(i, (0, (0,)))[0] for i in range(64)), d.r.DEN // 2
        )
