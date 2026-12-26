"""Check the evidence boundary and pair ordering of the sign diagnosis."""

import unittest

import numpy as np
import rtm_trust_sign_rule as rule
import rtm_trust_signal_direction as diagnostic


class SignChecks(unittest.TestCase):
    def test_grouping(self):
        w = diagnostic.draws()
        for family in range(4):
            ids = [(block * 4 + family) * 8 + j for block in range(2) for j in range(8)]
            np.testing.assert_array_equal(w[:, ids].sum(1), 16)

    def test_preserve_and_reverse(self):
        x = np.array([-0.2, 0, 0.0001])
        np.testing.assert_array_equal(rule.action(x, "sign"), [-0.1, 0, 0.1])
        np.testing.assert_array_equal(rule.action(x, "positive"), [0, 0, 0.1])
        np.testing.assert_array_equal(
            rule.action(x, "reverse"), -rule.action(x, "sign")
        )
        for k in rule.MODES:
            self.assertEqual(rule.action(x, k)[1], 0)

    def test_zero(self):
        values = np.ones((3, 128, 2, 2, 3))
        values[:, :, 0] = 2
        signs = np.zeros((3, 128))
        signs[:, 0] = -1
        signs[:, 1] = 1
        a = diagnostic.select(values, signs)
        for i, value in enumerate((2, 1, 0)):
            np.testing.assert_array_equal(a[:, i], value)
