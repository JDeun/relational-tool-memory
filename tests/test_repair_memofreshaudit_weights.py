"""Enumerate ordered audit events and an independent fifth target observation."""

import unittest
from itertools import product

import numpy as np
from rtm_repair_memofreshaudit_weights import weights


def enumerate_events(old_count, actual, assumed):
    totals = np.zeros(3)
    for audits in product((0, 1), repeat=4):
        beliefs = np.zeros(2)
        observed = np.zeros(2)
        for prior, current, target in product((0, 1), repeat=3):
            mass = 0.5
            for i, success in enumerate(audits):
                source = prior if i < old_count else current
                mass *= 0.9 if success == source else 0.1
            mass *= 0.9 if target == current else 0.1
            beliefs[target] += mass * (assumed if prior != current else 1 - assumed)
            observed[target] += mass * (actual if prior != current else 1 - actual)
        forecast = beliefs[1] / beliefs.sum()
        for target in (0, 1):
            if forecast <= 0.3 + 1e-12:
                branch = 1 + target
            elif forecast >= 0.7 - 1e-12:
                branch = 2 - target
            else:
                branch = 0
            totals[branch] += observed[target]
    return totals


class TestFreshAuditWeights(unittest.TestCase):
    def test_ordered_event_enumeration(self):
        result = weights()
        self.assertEqual(result.shape, (2, 6, 3))
        self.assertEqual(result.dtype, np.float64)
        np.testing.assert_allclose(result.sum(axis=-1), 1, atol=1e-15, rtol=0)
        self.assertTrue((result >= 0).all())
        for i, switch in enumerate((0.02, 0.5)):
            for arm, before in enumerate((3, 3, 4, 0)):
                expected = enumerate_events(before, switch, 0 if arm == 1 else switch)
                np.testing.assert_allclose(result[i, arm], expected, atol=1e-14, rtol=0)

    def test_independent_boundary(self):
        result = weights()
        # Old evidence provides no information here. One fresh audit predicts
        # the independent target with probability .9**2 + .1**2.
        np.testing.assert_array_equal(result[1, 0], [0, 0.82, 0.18])
        np.testing.assert_array_equal(result[1, 2], [1, 0, 0])
        self.assertFalse(np.array_equal(result[1, 0], result[1, 1]))

    def test_all_fresh_and_constant_controls(self):
        result = weights()
        # Two successes in four fresh audits give an exactly tied posterior.
        for row in result:
            np.testing.assert_array_equal(row[3], [0.0486, 0.8533, 0.0981])
            np.testing.assert_array_equal(row[4], [0, 0.5, 0.5])
            np.testing.assert_array_equal(row[5], [1, 0, 0])
