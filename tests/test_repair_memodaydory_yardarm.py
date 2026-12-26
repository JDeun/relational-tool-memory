"""Hand examples without running the YARDARM allocation grid."""

import unittest
from fractions import Fraction as F

import rtm_repair_memodaydory_yardarm as y


class Yardarm(unittest.TestCase):
    def test_integer_weights(self):
        self.assertEqual(y.binomial(3, F(1, 3)), ([8, 12, 6, 1], 27))
        self.assertEqual(y.binomial(0, F(4, 7)), ([1], 1))

    def test_no_audit_symmetric_costs(self):
        # Error 9/64 vs 25/64 gives opposing penalties of 1/16 after pooling.
        a, b = y.policies(0, (F(9, 64), F(25, 64)))
        self.assertEqual(a.regrets, (0, F(1, 16)))
        self.assertEqual(b.regrets, (F(1, 32), F(1, 32)))
        self.assertEqual(b.certificate, y.Certificate(0, F(1, 2), F(1, 2), F(1, 32)))

    def test_randomization_at_zero_errors(self):
        # One sample, error probabilities 1/8 and 13/32. Both penalties 9/128.
        # At zero errors keep with probability 32/47, otherwise call.
        a, b = y.policies(1, (F(1, 8), F(13, 32)))
        self.assertEqual(a.actions, ((0, 0, 1), (0, 0, 1)))
        self.assertEqual(b.certificate.boundary, 0)
        self.assertEqual(b.certificate.keep_at_boundary, F(32, 47))
        self.assertEqual(b.certificate.prior_low, F(19, 47))
        self.assertEqual(b.regrets, (F(9 * 19, 128 * 47),) * 2)

    def test_randomization_at_upper_count(self):
        # Penalties 9/128 and 1/128. Keep at zero, mix at the upper count.
        _, b = y.policies(1, (F(1, 8), F(9, 32)))
        self.assertEqual(b.certificate.boundary, 1)
        self.assertEqual(b.certificate.keep_at_boundary, F(13, 45))
        self.assertEqual(b.certificate.prior_low, F(1, 5))

    def test_four_world_order(self):
        # Manually constructed all-signal policy for both groups.
        mix = ((F(0), F(0), F(1)),) * 2
        first = y.Group(mix, (F(9, 128), F(0)), None)
        second = y.Group(mix, (F(13, 128), F(0)), None)
        row = y.evaluate(first, second)
        self.assertEqual(
            [w.regret for w in row.worlds], [F(a, 128) for a in (22, 9, 13, 0)]
        )
        self.assertEqual(row.worst, F(11, 64))

    def test_reject_wrong_action_regime(self):
        with self.assertRaises(ValueError):
            y.policies(1, (F(1, 3), F(1, 2)))
