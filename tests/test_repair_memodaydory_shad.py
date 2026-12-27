import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_shad as m


class SmallChecks(unittest.TestCase):
    def test_no_probe(self):
        self.assertEqual(m.likelihoods(Q(1, 3), ()), (1, 1))
        self.assertEqual(m.posterior(Q(3, 5), Q(1), Q(1)), (1, Q(3, 5)))

    def test_one_receipt(self):
        self.assertEqual(m.likelihoods(Q(1, 3), ((0, 1),)), (Q(5, 16), Q(5, 16)))

    def test_independent_repeat_error(self):
        joint, naive = m.likelihoods(Q(1, 3), ((1, 0), (1, 1)))
        self.assertEqual(joint, Q(7, 64))
        self.assertEqual(naive, Q(55, 256))

    def test_alternate_prior(self):
        row = m.assess((0, -1, 1), Q(1, 3), Q(3, 5))
        self.assertGreater(row["posterior_mse"], 0)
        self.assertEqual(
            row["product_brier"] - row["joint_brier"], row["posterior_mse"]
        )
        self.assertGreaterEqual(row["loss"], 0)
