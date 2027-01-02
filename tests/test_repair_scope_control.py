"""Synthetic regression checks for the matched scope controls."""

import unittest

import numpy as np
from rtm_repair_scope_control import fit


class RepairScopeControlTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(6290)
        self.f = rng.normal(size=(96, 5)).astype(np.float32)
        self.h = rng.normal(size=(96, 2, 2, 7)).astype(np.float32)
        self.y = rng.permutation(np.repeat([0, 1], [29, 19])).astype(np.uint8)

    def test_primal_ridge_and_logistic_gradient(self):
        result = fit(self.f, self.h, self.y)
        self.assertTrue(
            all(
                isinstance(a, np.ndarray) and a.dtype == np.float64
                for a in result.values()
            )
        )
        self.assertEqual(result["logistic"].shape, (48,))
        self.assertEqual(result["ridge"].shape, (48,))
        h = self.h.astype(float)
        a = h[:, 0, 0] - h[:, 0, 1]
        b = h[:, 1, 0] - h[:, 1, 1]
        z = np.column_stack((a, b, a - b))
        z -= z[:48].mean(0)
        z /= np.linalg.norm(z[:48]) / np.sqrt(48)
        design = np.column_stack((np.ones(96), z))
        x = design[:48]
        penalty = np.eye(x.shape[1])
        penalty[0, 0] = 0
        coeff = np.linalg.solve(x.T @ x + penalty, x.T @ (1 - 2 * self.y.astype(float)))
        np.testing.assert_allclose(result["ridgeCoef"], coeff, atol=1e-13, rtol=0)
        np.testing.assert_allclose(
            result["ridge"], design[48:] @ coeff, atol=1e-13, rtol=0
        )

        f = self.f.astype(float)
        z = (f - f[:48].mean(0)) / f[:48].std(0)
        design = np.column_stack((np.ones(96), z))
        coef = result["logisticCoef"]
        p = 0.5 + 0.5 * np.tanh(design[:48] @ coef / 2)
        grad = design[:48].T @ (p - (1 - self.y))
        grad[1:] += coef[1:]
        np.testing.assert_allclose(grad, 0, atol=1e-12)
        np.testing.assert_allclose(result["logistic"], design[48:] @ coef, atol=1e-14)

    def test_held_row_isolation_and_no_input_mutation(self):
        original = [x.copy() for x in (self.f, self.h, self.y)]
        result = fit(self.f, self.h, self.y)
        for x, ref in zip((self.f, self.h, self.y), original, strict=True):
            np.testing.assert_array_equal(x, ref)
        self.f[66] *= 100
        self.h[66] *= 50
        changed = fit(self.f, self.h, self.y)
        for name, value in result.items():
            if name in ("logistic", "ridge"):
                self.assertNotEqual(value[18], changed[name][18])
                np.testing.assert_array_equal(
                    np.delete(value, 18), np.delete(changed[name], 18)
                )
            else:
                np.testing.assert_array_equal(value, changed[name])

    def test_constant_training_features_and_prior(self):
        f = np.ones((96, 5))
        h = np.zeros((96, 2, 2, 3))
        h[:48, 0, 0] = 0.1
        h[48:] = 7
        f[48:] = 50
        result = fit(f, h, self.y)
        np.testing.assert_array_equal(result["logisticScale"], 1e-8)
        np.testing.assert_allclose(result["logistic"], np.log(29 / 19), atol=1e-12)
        np.testing.assert_allclose(result["ridge"], 10 / 48, atol=1e-12)
        np.testing.assert_array_equal(result["ridgeCoef"][1:], 0)

    def test_reject_invalid_shapes_or_data(self):
        f, h, y = self.f, self.h, self.y
        for args in (
            (f[:95], h, y),
            (f[:, :4], h, y),
            (f, h[:, :, 0], y),
            (f, h[..., :0], y),
            (f, h, y[:, None]),
            (f, h, y[:47]),
            (f, h, y + 1),
            (np.full_like(f, np.inf), h, y),
            (f, np.full_like(h, np.nan), y),
        ):
            with self.assertRaises(ValueError):
                fit(*args)
