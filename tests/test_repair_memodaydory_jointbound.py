"""Cross-check the null-constrained value against the joint 8-round planner."""

import unittest
from fractions import Fraction

import numpy as np
import rtm_repair_memodaydory_jointbound as bound
import rtm_repair_memodaydory_jointplan as plan


class JointBound(unittest.TestCase):
    def test_null_ties(self):
        cert = bound.no_loss()
        self.assertEqual(cert["extrema"], [cert["unlinked"]] * 4)
        self.assertGreater(Fraction(cert["maxReads"]), 0)
        self.assertLess(Fraction(cert["maxReads"]), 1)
        self.assertEqual(bound.learning(0), [[Fraction(cert["unlinked"])] * 3] * 3)

    def test_prediction_under_change(self):
        _, roots = plan.policy()
        x = plan.expected(roots)
        exact = np.asarray(bound.learning(8), float)
        np.testing.assert_allclose(
            exact, np.mean(x["calibrated"], axis=2), rtol=0, atol=1e-12
        )
        no_prior = np.asarray(bound.learning(0), float)
        self.assertLess(exact[0, 2], no_prior[0, 2])
        self.assertLess(exact[2, 0], no_prior[2, 0])
        self.assertGreater(np.trace(exact), np.trace(no_prior))
        with self.assertRaises(ValueError):
            bound.learning(-1)
