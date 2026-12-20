"""Keep policy safety and model-specific superiority as independent decisions."""

import unittest

import numpy as np
import rtm_failure_log_mixture_score as s


class Gates(unittest.TestCase):
    def test_safety_requires_both_lower_loss_and_absolute_control(self):
        cell = np.arange(8192) % 4
        a = np.full((2, 19, 8192), 0.08)
        a[:, s.SINGLE] = 0.083
        a[0, 0] = 0.0809
        a[1, 0] = 0.0811
        stats = s.analyze(a, cell)
        np.testing.assert_array_equal(stats["reduced"], [True, True])
        np.testing.assert_array_equal(stats["passed"], [True, False])
        np.testing.assert_array_equal(stats["architecture"], [False, False])
        a[0, 0, cell != 1] = 0.09
        self.assertFalse(s.analyze(a, cell)["passed"].any())
        a[0, 0] = 0.0809
        a[0, s.SINGLE] = 0.0812
        self.assertFalse(s.analyze(a, cell)["reduced"][0])

    def test_competitor_gate_and_pairing(self):
        cell = np.arange(8192) % 4
        a = np.full((2, 19, 8192), 0.08)
        a[:, 0] = 0.079
        a[1, -1] = 0.07905
        stats = s.analyze(a, cell)
        np.testing.assert_array_equal(stats["architecture"], [True, False])
        self.assertFalse(stats["passed"].any())
        a[0, 1, ::2] += 0.06
        a[0, 1, 1::2] -= 0.06
        self.assertFalse(s.analyze(a, cell)["architecture"].any())

    def test_reply_mask_and_posterior(self):
        c = {
            "pay": np.array([True, True, False]),
            "yes": np.array([1, 2, 3]),
            "no": np.array([4, 5, 6]),
            "mixed": np.array([7, 8, 9]),
        }
        np.testing.assert_array_equal(s.probes.after(c, np.array([1, 0, 2])), [1, 5, 9])
        for wrong in ([0, 0, 1], [2, 0, 2], [0, 3, 2]):
            with self.assertRaises(ValueError):
                s.probes.after(c, np.array(wrong))
