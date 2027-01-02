"""Restrict recovery attribution to the latest available check."""

import unittest

import numpy as np
import rtm_carry_probe_recovery_origin as study


class RecoveryTests(unittest.TestCase):
    def test_preceding_phase(self):
        lag = np.array([[-1, 0, 1, 2, 0, 1, 2]])
        phase = np.array([[0, 2, 2, 4, 4, 4, 4]])
        current, parts = study.partition(lag, phase, np.array([True]))
        self.assertEqual(current.sum(), 3)
        np.testing.assert_array_equal(np.flatnonzero(parts["fault"]), [3])
        np.testing.assert_array_equal(np.flatnonzero(parts["recovered"]), [5, 6])
        self.assertFalse(study.partition(lag, phase, np.array([False]))[0].any())
        lag[0, 5] = 4
        with self.assertRaises(AssertionError):
            study.partition(lag, phase, np.array([True]))
