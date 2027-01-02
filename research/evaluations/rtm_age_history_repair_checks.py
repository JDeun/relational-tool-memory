"""Verify exact pair restoration and fail closed on ambiguous partners."""

import unittest

import numpy as np
import rtm_age_history_repair as task


class Repair(unittest.TestCase):
    def test_unique(self):
        first = task.audit.evidence(np.exp(np.linspace(-5, 5, 16)))
        checks, changes, states = task.effects(task.audit.PRIOR, first)
        self.assertEqual(checks["restore"], 0.0)
        self.assertGreater(checks["density"], 0.0)
        self.assertLess(checks["commute"], 1e-12)
        self.assertTrue((changes[0] > 0).any())
        np.testing.assert_array_equal(states[0], states[-1])
        for i in (task.I, task.J):
            a, b = task.repair(first[task.swap.INDEX], i, first[i])
            self.assertTrue((a != b).any())
            np.testing.assert_array_equal(a, np.broadcast_to(first, a.shape))

    def test_duplicates(self):
        with self.assertRaises(AssertionError):
            task.effects(task.audit.PRIOR, task.audit.evidence(np.ones(16)))
