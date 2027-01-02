"""Check matched contrasts, signs, and additive error contributions."""

import unittest

import numpy as np
import rtm_carry_delivery_revision_trial as revision


class RevisionTrialTests(unittest.TestCase):
    def test_grade(self):
        a = np.zeros((8, 5, 128, 1))
        i, j = map(revision.trial.trial.CASES.index, ("persistent", "iid20"))
        weights = np.eye(128)
        for k, mean in ((i, 0.0001), (j, -0.0001)):
            a[k, 1, :, 0] = mean + np.linspace(-0.001, 0.001, 128)
            a[k, 4] = a[k, 1]
        result = revision.grade(a, weights)
        self.assertTrue(result["pass"])
        self.assertAlmostEqual(result["paired"]["bounds"][0], 0.0002)
        self.assertLess(result["cases"]["persistent"]["gain"]["bounds"][0], 0)
        a[j] = a[j, :, ::-1].copy()
        self.assertFalse(revision.grade(a, weights)["pass"])
        a[j] = 0
        self.assertFalse(revision.grade(a, weights)["pass"])
        a[i, 3] += 0.001
        with self.assertRaises(AssertionError):
            revision.grade(a, weights)
