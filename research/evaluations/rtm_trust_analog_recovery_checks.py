"""R1832. Constructive cases in which recovery and utility disagree."""

import unittest

import numpy as np
from rtm_trust_analog_recovery import decompose


class Recovery(unittest.TestCase):
    def test_exact_recovery_can_hurt(self):
        recovery, other, total = decompose(0.7, 0.1, 0.1, 1.0)
        self.assertAlmostEqual(recovery, 0.36)
        self.assertLess(other, 0)
        self.assertAlmostEqual(total, -0.72)

    def test_better_than_clean(self):
        recovery, other, total = decompose(0.4, 0.9, 0.4, 1.0)
        self.assertLess(recovery, 0)
        self.assertGreater(other, 0)
        self.assertAlmostEqual(total, 0.35)

    def test_correct_reference(self):
        p = np.arange(11) / 10
        a, b, c = decompose(p, 1 - p, 0.0, 0.0)
        np.testing.assert_array_equal(a, c)
        self.assertEqual(abs(b).max(), 0)
