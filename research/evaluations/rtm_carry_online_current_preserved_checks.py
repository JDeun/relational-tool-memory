"""Very small non-recovery probabilities and strict detection of other drift."""

import unittest

import numpy as np
import rtm_carry_online_current_repair_inputs as repair


class PrecisionTests(unittest.TestCase):
    def test_record_error_without_rewriting(self):
        y = np.zeros((2, 2, 8))
        y[..., 1, 1] = 1 - 1e-10
        x = y.copy()
        x[..., 1, 6] = 1e-7
        save = x.copy()
        count, diff, joint, remain = repair.audit_inputs(x, y)
        self.assertEqual(count, 2)
        self.assertEqual(diff, 1e-7)
        self.assertLess(joint, 2e-17)
        self.assertLess(remain, 2e-10)
        np.testing.assert_array_equal(x, save)
        x[..., 0, 1] = 1e-7
        with self.assertRaises(AssertionError):
            repair.audit_inputs(x, y)

    def test_large_joint_must_fail(self):
        x = np.zeros((2, 2, 8))
        y = x.copy()
        y[..., 1, 6] = 1e-7
        with self.assertRaises(AssertionError):
            repair.audit_inputs(x, y)
