"""R1550. Endpoint and interior optima of fixed non-inverting receipt weights."""

import unittest
from fractions import Fraction

import numpy as np
import rtm_age_audit_noninverting as r


class FixedTests(unittest.TestCase):
    def test_optima(self):
        p = np.zeros(4)
        q = np.ones(4)
        for i in range(5):
            y = (np.arange(4) < i).astype(int)
            w, err = r.fixed(p, q, y)
            self.assertEqual(w, Fraction(i, 4))
            self.assertEqual(err, Fraction(i * (4 - i), 4))
            self.assertEqual(r.fixed(p, p, y), (0, i))

    def test_bounds(self):
        p = np.zeros((1, 3, 2))
        q = np.ones_like(p)
        y = np.array([[0, 0, 1]])
        costs = r.bounds(p, q, y)
        self.assertEqual(int(costs["site"].sum()), 0)
        np.testing.assert_array_equal(
            costs["history"].sum(1), np.full((1, 2), (2 * r.UNIT) // 3)
        )
        w, _ = r.fixed(np.full(3, 0.125), np.full(3, 0.25), np.ones(3, dtype=int))
        self.assertEqual(w, 1)
        w, _ = r.fixed(np.full(3, 0.125), np.full(3, 0.25), np.zeros(3, dtype=int))
        self.assertEqual(w, 0)
