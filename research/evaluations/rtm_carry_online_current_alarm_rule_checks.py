"""Cause identity and original rule identity can resolve independently."""

import unittest

import numpy as np
import rtm_carry_online_current_alarm_rule as rule


class OldRule(unittest.TestCase):
    def test_same_cause_different_rule(self):
        a = np.zeros((2, 4, 2))
        a[0, 2, 0] = a[1, 2, 1] = 0.5
        u, v, _ = rule.contribution(a)
        self.assertEqual(v, 0.5)
        np.testing.assert_array_equal(u, [0, 0, 0.5, 0])
        np.testing.assert_array_equal(rule.info.value(a.sum(-1)), 0)
        np.testing.assert_allclose(rule.weights(u, 0), [-1 / 6, -1 / 6, 0.5, -1 / 6])

    def test_different_cause_same_rule(self):
        a = np.zeros((2, 4, 2))
        a[0, 1, 0] = a[1, 3, 0] = 0.5
        u, v, _ = rule.contribution(a)
        self.assertEqual(v, 0)
        self.assertEqual(rule.info.value(a.sum(-1)).sum(), 0.5)
        np.testing.assert_array_equal(rule.weights(u, 0), 0)

    def test_opposed(self):
        a = np.zeros((2, 4, 2))
        a[0, 1, 0] = a[1, 1, 1] = 0.4
        a[0, 2, 1] = a[1, 2, 0] = 0.1
        u, v, _ = rule.contribution(a)
        self.assertLess(u[2], 0)
        self.assertAlmostEqual(v, 0.18)
        np.testing.assert_allclose(rule.contribution(a[::-1])[0], u)

    def test_known(self):
        a = np.zeros((2, 4, 3))
        a[1, 2, :] = 1 / 3
        with np.errstate(all="raise"):
            u, v, _ = rule.contribution(a)
        self.assertEqual(v, 0)
        np.testing.assert_array_equal(u, 0)
