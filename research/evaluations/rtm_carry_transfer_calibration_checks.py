"""Test panel isolation, residual erasure and direct readout reconstruction."""

import unittest

import numpy as np
import rtm_carry_transfer_calibration as model


class CalibrationChecks(unittest.TestCase):
    def test_split(self):
        rng = np.random.default_rng(205501)
        fold = np.arange(180) // 60
        c = np.column_stack([np.ones(180), rng.normal(size=(180, 3))])
        q, p, ext, y = rng.normal(size=(4, 180))
        mass = rng.uniform(0.1, 1, 180)
        s, w = model.crossfit(c, q, p, ext, y, mass, fold)
        for j in range(3):
            test = fold == j
            z = y.copy()
            z[test] += 50
            other, coef = model.crossfit(c, q, p, ext, z, mass, fold)
            np.testing.assert_array_equal(w[j], coef[j])
            np.testing.assert_array_equal(s[:, test], other[:, test])
            erased = model.design(c, q, q)[test]
            np.testing.assert_allclose(
                s[1, test], w[j, 0, 0] + erased @ w[j, 0, 1:], atol=1e-13
            )
        direct, _ = model.crossfit(c, q, q, q, y, mass, fold)
        np.testing.assert_allclose(
            direct, np.broadcast_to(direct[0], direct.shape), atol=1e-13
        )
        np.testing.assert_allclose(direct[0], s[2], atol=1e-13)

    def test_exact_direct(self):
        rng = np.random.default_rng(205502)
        x = rng.normal(size=(512, 2, 8))
        x[:, 1, 2] = rng.uniform(0.1, 0.9, len(x))
        x[:, 1, 4] = rng.integers(0, 2, len(x))
        f = model.basis.extended(x)
        y = f @ rng.normal(size=(256, 2))
        result = model.basis.project(x, y, np.ones(len(x)))
        self.assertTrue((result["trainingMSE"][0] > 1.0).all())
        np.testing.assert_allclose(f @ result["extended"], y, atol=1e-10, rtol=0)

    def test_weighted_scale(self):
        rng = np.random.default_rng(205503)
        f = rng.normal(size=(70, 11))
        f[:, 0] = 1
        y = rng.normal(size=70)
        mass = rng.integers(1, 5, len(f))
        beta = model.fit(f, y, mass)
        a = np.repeat(f, mass, axis=0)
        b = np.repeat(y, mass)
        other = model.fit(a, b, np.ones(len(a)))
        np.testing.assert_allclose(beta, other, atol=1e-12)
        self.assertEqual(float(beta[1]), 0)
