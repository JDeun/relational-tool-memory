import unittest

import numpy as np
import rtm_carry_online_budget_stream_check_value_score as m


class AllocationTests(unittest.TestCase):
    def test_joint(self):
        x = np.arange(3 * 12 * 6).reshape(3, 12, 6)
        w = np.eye(6)
        y = m.cross(x, w)
        for k in range(6):
            np.testing.assert_array_equal(y[:, k * 12 : (k + 1) * 12], x * w[k])
        with self.assertRaises(ValueError):
            m.cross(x, w[:5])

    def test_audit(self):
        old = np.zeros((3, 61))
        old[:, 12:24] = np.arange(12)
        now = np.zeros((3, 72))
        now[:, -12:] = old[:, 12:24]
        out, err = m.audit(now, old)
        self.assertEqual(err, 0)
        self.assertEqual(out.shape, (3, 73))
        with self.assertRaises(AssertionError):
            m.audit(now[:, ::-1], old)
