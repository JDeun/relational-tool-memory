"""Hand checks of FIREBACK's price tie and two-answer restriction."""

import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_fireback as f


class Hand(unittest.TestCase):
    def test_tie_stops(self):
        # An audit moves E|m| from 1/32 to 1/16. Half the change is
        # 1/64, exactly the fee. The two unaudited answers disagree.
        rows = list(f.cells(Q(1, 8), Q(-1, 8), Q(-1, 4), Q(1, 4), Q(3, 8), 1))
        self.assertEqual(len(rows), 1)
        prob, row = rows[0]
        self.assertEqual(prob, 1)
        self.assertEqual(row["primary_buy"], 0)
        t = f.finish(row, 1)
        self.assertEqual(t["conditional_gap"], Q(1, 32))
        self.assertEqual(t["oracle_gain"], Q(31, 64))
        self.assertEqual(t["extra_gain"], Q(14, 64))

    def test_no_choice(self):
        _, row = next(f.cells(Q(-1, 8), Q(1, 8), Q(1, 4), Q(1, 4), Q(1, 4), 1))
        t = f.finish(row, 1)
        self.assertIsNone(t["conditional_mean_abs"])
        self.assertEqual(t["extra_buy"], 0)
        self.assertFalse(t["positive_value"])

    def test_audit(self):
        p, m = f.posterior(Q(1, 2), Q(-1, 4), Q(1, 4), Q(1, 4), 1)
        self.assertEqual((p, m), (Q(5, 8), Q(1, 5)))
