import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_anglerfish as a


class CalibrationChecks(unittest.TestCase):
    def test_channel(self):
        self.assertEqual(a.positive(Q(1), "two"), Q(7, 32))
        self.assertEqual(a.positive(Q(1), "xor"), Q(1, 8))
        for method in a.METHODS:
            self.assertEqual(
                a.positive(Q(1, 3), method), a.explicit_positive(Q(1, 3), method)
            )

    def test_update_likelihood(self):
        keep, lam = a.update(Q(1, 3), Q(1, 7), Q(1))
        self.assertEqual(keep, Q(1, 2))
        self.assertEqual(lam, Q(1, 2))
        self.assertEqual(sum(a.binomial(3, j, Q(1, 3)) for j in range(4)), 1)

    def test_calibration_call_cost(self):
        row = a.Entry("two", 3, 6, Q(1), Q(1), Q(1))
        self.assertEqual(row.total("stay", 3), Q(9, 4))

    def test_unchanged_marginal(self):
        self.assertEqual(a.positive(Q(1, 5), "s"), a.positive(Q(4, 5), "s"))
        prior = a.calibration(Q(1, 3), "s", 3)
        self.assertEqual(prior.mixture, a.calibration(Q(1, 3), "xor", 0).mixture)
