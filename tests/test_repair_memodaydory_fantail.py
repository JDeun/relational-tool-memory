import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_fantail as f


class TestFantail(unittest.TestCase):
    def test_single_report(self):
        for rate in f.RATES:
            self.assertEqual(f.estimate(rate, (1,), ()), (1 - 2 * rate) * Q(5, 16))
            self.assertEqual(f.estimate(rate, (), (1, 1)), Q(10, 21))

    def test_equal_and_opposite_scores(self):
        history = (1, -1, 1)
        before, after, drop, now = f.predictions(Q(0), history, (-1, 1))
        self.assertGreater(before, 0)
        self.assertEqual(f.change(before, after), "direction")
        self.assertEqual((drop, now), (0, 0))
        self.assertEqual(f.toggle(f.toggle(history)), history)
        self.assertEqual(f.choice(0), 1)
        self.assertEqual(f.change(0, Q(1, 3)), "strength")
        self.assertEqual(f.change(0, -Q(1, 3)), "other")
        self.assertEqual(f.change(0, 0), "unchanged")

    def test_scoring(self):
        scores = (Q(-1, 2), Q(1, 2), Q(0), Q(-1, 3))
        row = f.metrics(scores, Q(3, 4))
        self.assertEqual(row["after_fixed"], Q(7, 8))
        self.assertEqual(row["after_lost"], Q(1, 8))
        self.assertEqual(row["after_mse_mean"], Q(1, 16))
        self.assertEqual(row["after_mse_sign"], Q(1, 2))
        self.assertEqual(row["current_only_lost"], 0)
