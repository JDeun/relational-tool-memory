"""History concentration and causal mask checks."""

import unittest

import numpy as np
import rtm_age_audit_attribution as a


class AttributionTests(unittest.TestCase):
    def test_leave_out(self):
        data = np.array([[1.0, 1.0], [1.0, -2.0], [0.5, 0.5], [0.0, 0.0]])
        r = a.concentration(data)
        self.assertEqual(r["positive"], 2)
        self.assertEqual(r["negative"], 1)
        self.assertAlmostEqual(r["topShare"][0], 2 / 3)
        means = [np.delete(data, i, axis=0).mean() for i in range(len(data))]
        np.testing.assert_allclose(r["leaveOutRange"], [min(means), max(means)])

    def test_steps(self):
        ph = np.array([[0, 2, 0], [1, 0, 2]])
        policy, groups = a.masks(
            np.array([1, 2]), np.array([False, True]), np.array([True, False]), ph
        )
        np.testing.assert_array_equal(policy["postFirst"], [[0, 0, 0], [0, 0, 1]])
        np.testing.assert_array_equal(policy["postConfirmed"], [[0, 1, 1], [0, 0, 0]])
        self.assertFalse((groups["before"] & policy["post"]).any())
        self.assertTrue(groups["faultAtCheck"].all())
