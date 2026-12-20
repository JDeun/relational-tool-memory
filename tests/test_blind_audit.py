"""Synthetic controls for conditional and independent signal calibration."""

import unittest

import numpy as np
from rtm_blind_audit import verify


def expectations(m, b, y):
    rm = 2 * ((m == y).sum(-1) + 1) / 18 - 1
    rb = 2 * ((b == y).sum(-1) + 1) / 18 - 1
    est = np.empty((48, 2, 2, 4))
    for i, u in enumerate((-1, 1)):
        for j, v in enumerate((-1, 1)):
            take = m * b == u * v
            est[:, i, j, 0] = v * (
                2 * ((take & (b == y)).sum(-1) + 1) / (take.sum(-1) + 2) - 1
            )
            est[:, i, j, 1] = np.tanh(u * np.arctanh(rm) + v * np.arctanh(rb))
            est[:, i, j, 2] = v * rb
            est[:, i, j, 3] = u * rm
    return est


class BlindAuditTest(unittest.TestCase):
    def setUp(self):
        self.m, self.b, self.y = np.random.default_rng(711).choice(
            [-1, 1], size=(3, 48, 16)
        )
        self.v = expectations(self.m, self.b, self.y)

    def test_independent_reference_and_sign_reversal(self):
        self.assertLess(verify(self.m, self.b, self.y, self.v), 1e-14)
        self.assertLess(
            verify(-self.m, -self.b, -self.y, -self.v[:, ::-1, ::-1]), 1e-14
        )
        for k in range(4):
            changed = self.v.copy()
            changed[47, 1, 0, k] += 2e-12
            with self.assertRaises(ValueError):
                verify(self.m, self.b, self.y, changed)
        self.v[0, 0, 0, 0] += 5e-13
        self.assertGreater(verify(self.m, self.b, self.y, self.v), 4e-13)

    def test_empty_class_and_perfect_histories(self):
        m = np.ones((48, 16), int)
        v = expectations(m, m, m)
        np.testing.assert_allclose(v[0, 0, 1], [0, 0, 8 / 9, -8 / 9])
        np.testing.assert_allclose(v[0, 1, 1], [8 / 9, 288 / 290, 8 / 9, 8 / 9])
        self.assertLess(verify(m, m, m, v), 1e-14)
        self.assertLess(verify(m, -m, m, expectations(m, -m, m)), 1e-14)

    def test_conditioning_on_agreement_with_a_perfect_memory(self):
        # Perfect memory, evenly split reference quality.
        m = np.ones((48, 16), int)
        b = m.copy()
        b[:, :8] = -1
        v = expectations(m, b, m)
        np.testing.assert_allclose(v[0, 0, 1], [-0.8, -8 / 9, 0, -8 / 9])
        self.assertLess(verify(m, b, m, v), 1e-14)

    def test_malformed(self):
        for bad in (
            self.m[:, :15],
            self.m.astype(float),
            self.m * 0,
            self.m * 2,
            self.m.astype(bool),
        ):
            with self.assertRaises(ValueError):
                verify(self.m, bad, self.y, self.v)
        for bad in (
            self.v[0],
            self.v.astype(int),
            np.full_like(self.v, np.nan),
            np.full_like(self.v, np.inf),
        ):
            with self.assertRaises(ValueError):
                verify(self.m, self.b, self.y, bad)
