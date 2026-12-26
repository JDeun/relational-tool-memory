"""Validate cause-only intervention, activation time, and restrictions on oracle gains."""

import unittest
from fractions import Fraction as F

import numpy as np
import rtm_age_audit_privileged as trial


class PrivilegedChecks(unittest.TestCase):
    def test_known_phase(self):
        z = [[0, 0], [F(1, 2), 0], [0, F(1, 2)], [0, 0]]
        for i in (0, 3, 4):
            self.assertEqual(trial.directed(z, i, None), F(1, 2))
        self.assertEqual(trial.directed(z, 1, 8), F(1, 9))
        self.assertEqual(trial.directed(z, 2, 8), F(8, 9))
        self.assertEqual(trial.directed(z, 2, None), 1)
        self.assertEqual(trial.directed(z, 1, None), 0)

    def test_blind_to_targets(self):
        z = np.zeros((1, 6, 2, 4, 2))
        z[..., 1, 0] = 0.5
        z[..., 2, 1] = 0.5
        q = np.full((1, 6, 2), 0.5)
        ph = np.array([[1, 0, 1, 2, 3, 4]])
        fixed, lows = trial.costs(z, q, np.ones_like(ph), ph, [1])
        other, _ = trial.costs(z, q, np.zeros_like(ph), ph, [1])
        for k, v in fixed.items():
            np.testing.assert_array_equal(v, other[k])
            np.testing.assert_array_equal(v[0, [0, 1, 4, 5]], 0.5)
        self.assertEqual(lows["toward_all"][0, 2, 0], trial.cap.UNIT // 4)
        self.assertEqual(lows["either_all"][0, 2, 0], 0)
        self.assertEqual(lows["toward_all"][0, 3, 0], 0)
