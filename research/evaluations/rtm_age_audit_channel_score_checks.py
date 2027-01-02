"""Confidence state transitions and the bit-exchange symmetry."""

import unittest

import numpy as np
import rtm_age_audit_channel_score as s


class ScoreTests(unittest.TestCase):
    def test_orient(self):
        x = np.arange(256).reshape(2, 64, 2)
        bits = np.array([1, 0])
        flipped = s.orient(x, bits)
        np.testing.assert_array_equal(flipped[0], x[0, :, ::-1])
        np.testing.assert_array_equal(flipped[1], x[1])
        np.testing.assert_array_equal(s.orient(flipped, bits), x)
        np.testing.assert_allclose(
            s.average(flipped), (15 * flipped[:, :, 0] + flipped[:, :, 1]) / 16
        )

    def test_transitions(self):
        q = np.ones((3, 64))
        q[:, 0] = 0
        q[0, 1] = 0.1
        q[1, 2:] = 0.3
        q[2, -1] = 0.5
        v = s.transition(q, np.ones(3, int))
        self.assertEqual(v["atArrival"], 1)
        self.assertEqual(v["newlyLow"], 1)
        self.assertEqual(v["trustedAgain"], 1)
        self.assertEqual(v["everLow"], 2)
        self.assertEqual(v["lastLow"], 1)
        self.assertEqual(v["stepsLow"], 63)
