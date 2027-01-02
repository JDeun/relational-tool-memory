"""Scope estimates require no observed future target or hidden assignment."""

import unittest

import numpy as np
import rtm_trust_receipt_scope as scope


class ScopeTests(unittest.TestCase):
    def test_lookup(self):
        table = np.zeros((2, 99, 16, 16))
        for g in range(16):
            table[0, :, g, g] = 1
            table[1, :, g, 15 - g] = 1
        np.testing.assert_array_equal(
            scope.projection(table), np.tile([1] * 32 + [0] * 32, (99, 1))
        )

    def test_swapping(self):
        p = np.array([0.2, 0.3, 0.5])
        u = np.array([0.6, 0.3, 0.1])
        v = np.array([0.1, 0.5, 0.4])
        proj = np.eye(3)
        z, q, values = scope.summarize(p, u, v, proj)
        rz, rq, rv = scope.summarize(p, v, u, proj)
        self.assertAlmostEqual(z, rz)
        np.testing.assert_allclose(q, rq[::-1])
        np.testing.assert_allclose(values, rv[::-1])
        x, f = scope.features(q, values, q, values[:, 0])
        rx, rf = scope.features(rq, rv, rq, rv[:, 0])
        np.testing.assert_allclose(x, rx[::-1], atol=1e-12)
        for name in f:
            np.testing.assert_allclose(f[name], rf[name][::-1])

    def test_no_signal(self):
        pi = np.array([0.35, 0.65])
        u = np.array([0.75, 0.25])
        z, q, values = scope.summarize(pi, u, pi, np.eye(2))
        self.assertAlmostEqual(z, 1)
        np.testing.assert_allclose(values[1], 0, atol=1e-14)
        np.testing.assert_allclose(values[0], 0.25 * (pi - u) ** 2)
        np.testing.assert_allclose(q, 0.5)
        r = scope.summarize(pi, u, u, np.full((2, 9), 0.5))[2]
        np.testing.assert_allclose(r, 0, atol=1e-14)
