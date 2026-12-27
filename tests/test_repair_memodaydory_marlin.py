import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_marlin as m


class PaidChecks(unittest.TestCase):
    def test_no_checks(self):
        for method in (m.paths, m.likelihood):
            self.assertEqual(method((None, None), (Q(0), Q(1))), 1)
            self.assertEqual(method((None, 1, None), (Q(1, 3),)), Q(1, 2))

    def test_gap_clock(self):
        rates = (Q(1),)
        self.assertEqual(m.moment(m.pair_law(1, rates)), -(m.KAPPA**2))
        self.assertEqual(m.moment(m.pair_law(2, rates)), m.KAPPA**2)
        with self.assertRaises(ValueError):
            m.pair_law(0, rates)

    def test_one_rate_per_stream(self):
        # Stationary and alternating paths have opposite lag-one correlations.
        rates = (Q(0), Q(1))
        self.assertEqual(m.moment(m.pair_law(1, rates)), 0)
        self.assertEqual(m.moment(m.pair_law(2, rates)), m.KAPPA**2)

    def test_selection(self):
        result = m.selective((Q(1, 2),), (Q(), Q(), Q()))
        self.assertEqual(result["paid"], "1/2")
        self.assertEqual(result["paid_correlation"], "0")
        self.assertEqual(result["logs"]["++."], "3/16")
        self.assertEqual(result["logs"]["+-+"], "3/32")

    def test_positive_decays(self):
        with self.assertRaises(ValueError):
            m.signature(Q(1, 2), Q(1, 4), Q(1))
        self.assertEqual(m.determinant(m.signature(Q(1, 3), Q(0), Q(1, 2))), 0)
        self.assertGreater(m.determinant(m.signature(Q(1, 3), Q(1, 16), Q(1, 2))), 0)
