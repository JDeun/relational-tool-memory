"""Check exact extrema against enumerated feasible ratios and receipt weights."""

import unittest
from fractions import Fraction as F

import numpy as np
import rtm_age_audit_cause_ceiling as bound


class CauseBounds(unittest.TestCase):
    def test_enumeration(self):
        for c1 in range(5):
            for f1 in range(5):
                z = [
                    [F(1, 8), F(1, 8)],
                    [F(4 - c1, 16), F(c1, 16)],
                    [F(4 - f1, 16), F(f1, 16)],
                    [F(1, 8), F(1, 8)],
                ]
                for k in (1, 2, 4, 8):
                    values = []
                    for i in range(1, k * 8 + 1):
                        r = F(i, 8)
                        if r >= F(1, k):
                            values.append(
                                F(1, 4) + F(1, 2) * (c1 + r * f1) / (4 + 4 * r)
                            )
                    self.assertEqual(bound.optimal(z, 1, k), max(values))
                    self.assertEqual(bound.optimal(z, 0, k), min(values))
                self.assertEqual(bound.optimal(z, 1, None), F(1, 4) + F(max(c1, f1), 8))

    def test_no_switch(self):
        z = [[F(1, 4), 0], [0, F(1, 2)], [0, 0], [0, F(1, 4)]]
        for k in bound.LIMITS:
            self.assertEqual(bound.optimal(z, 0, k), F(3, 4))

    def test_receipts(self):
        z = np.zeros((1, 2, 2, 4, 2))
        z[:, :, 0, 1, 0] = z[:, :, 0, 2, 1] = 0.5
        z[:, :, 1, 0, 0] = 1
        q = np.array([[[0.75, 0.5], [0.75, 0.5]]])
        v = bound.costs(z, q, np.ones((1, 2)), [1])
        np.testing.assert_array_equal(v[:, 0, 0], np.broadcast_to(v[0, 0, 0], (5, 2)))
        np.testing.assert_array_equal(
            v[-1, 0, 1], np.array([1, 4]) * bound.cap.UNIT // 16
        )
