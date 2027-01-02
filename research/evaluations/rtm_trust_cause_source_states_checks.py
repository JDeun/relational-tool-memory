"""Validate row selection and normalization with explicit enumeration."""

import unittest

import numpy as np
import rtm_trust_cause_source_states as states


class States(unittest.TestCase):
    def test_enumerate(self):
        rng = np.random.default_rng(1756)
        z = rng.random((2, 5, 11, 4, 2))
        z /= z.sum((-2, -1), keepdims=True)
        got, n = states.recombine(*z)
        self.assertEqual(n, 0)
        for mask in range(16):
            rows = np.stack([z[(mask >> i) & 1, :, :, i, :] for i in range(4)], axis=-2)
            expect = rows[..., 1].sum(-1) / rows.sum((-2, -1))
            np.testing.assert_allclose(got[..., mask], expect, atol=1e-13, rtol=0)

    def test_empty_support(self):
        a = np.zeros((1, 4, 2))
        b = a.copy()
        a[0, 1, 1] = 1
        b[0, 2, 0] = 1
        p, n = states.recombine(a, b)
        self.assertEqual(n, 4)
        self.assertEqual(p[0, 2], 1)
        self.assertEqual(p[0, 4], 0.5)

    def test_first_delivery(self):
        q = np.full((2, 1, 1), 0.5)
        z = np.zeros((3, 1, 1, 4, 2))
        z[0, 0, 0, 1, 1] = 1
        z[1, 0, 0, 2, 0] = 1
        p = states.received((q, z), np.array([0]), np.array([0]), 0)
        e = states.early.RATES[0][0]
        np.testing.assert_allclose(p[0, :, 1, 1], [1 - e, e])
        np.testing.assert_allclose(p[0, :, 2, 0], [e, 1 - e])
