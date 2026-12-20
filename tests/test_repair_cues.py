"""Cue classification and exact pair support tests."""

import unittest
from fractions import Fraction as F

import numpy as np
import rtm_repair_cue_verify as audit


class CueTest(unittest.TestCase):
    def test_boundaries(self):
        rows = np.array(
            [["abcdefghij", "abcdefghix", "abcdefghij", "ab", "abcdefghix", "xyz"]] * 36
        )
        projection = np.ones((2, 36, 4))
        projection[1] *= -1
        m, _ = audit.cues.groups(rows, projection)
        self.assertTrue(m[0, 4, 0, 0] and m[1, 3, 0, 0])
        self.assertTrue(m[:, 2, :, 1].all())
        self.assertFalse(m[:, 2, :, 0].any())
        self.assertTrue((m[:, 1:5].sum(1) == 1).all())

    def test_identical(self):
        m, _ = audit.cues.groups(np.full((36, 6), "same"), np.zeros((2, 36, 4)))
        self.assertTrue(m[:, 1].all())
        self.assertFalse(m[:, 2:].any())

    def test_support_and_harm(self):
        self.assertTrue(audit.gate([F(1, 10)] * 12, [0] * 12))
        self.assertFalse(audit.gate([F(1, 10)] * 11, [0] * 11))
        self.assertFalse(audit.gate([F(1, 10)] * 12, [-1] * 12))
        self.assertFalse(audit.gate([], []))
