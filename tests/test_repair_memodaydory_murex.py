import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_murex as f


class Murex(unittest.TestCase):
    def test_recover(self):
        self.assertEqual(f.recover(Q(1, 9), Q(1, 27)), (Q(2, 3), Q(1, 3)))

    def test_no_signal(self):
        self.assertEqual(f.recover(Q(), Q()), (Q(1, 2), None))

    def test_impossible(self):
        with self.assertRaises(ValueError):
            f.recover(Q(1, 9), Q(1, 2))

    def test_unknown_direction(self):
        self.assertEqual(
            f.block((1, -1), Q(2, 3), Q(2, 5)), f.block((1, 1), Q(1, 3), Q(2, 5))
        )

    def test_unconditional_and_conditional(self):
        m = f.features(f.block((2, 1), Q(2, 3), Q(1, 3)))
        self.assertEqual(m["same_cross_opposite"], Q(1, 27))
        self.assertEqual(m["plus_cross_minus"], Q(1, 27))
        self.assertEqual(m["opposite_report_product"], -Q(1, 9))

    def test_uninformative_meter(self):
        self.assertEqual(f.invert_paid(Q(2, 5), Q(), Q()), (Q(1, 2), None))

    def test_paid(self):
        p, m, q = Q(1, 3), Q(4, 5), Q(2, 3)
        self.assertEqual(
            f.invert_paid(p, f.report_mean(p, m), f.report_mean(q, m)), (m, q)
        )
        self.assertEqual(f.invert_paid(Q(1, 2), Q(), Q(1, 5)), (None, None))
