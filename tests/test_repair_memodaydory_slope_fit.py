"""Synthetic checks of the local derivative and matched late-read regressions."""

import json
import unittest

import numpy as np
from rtm_repair_memodaydory_slope_fit import fit, verify


def _example(n=9, d=5):
    rng = np.random.default_rng(1304)
    h = rng.normal(size=(n, d)).astype(np.float32)
    grad = rng.normal(size=(n, d)).astype(np.float32)
    m = rng.normal(size=n).astype(np.float32)
    yes = rng.random(n) > 0.5
    a = rng.normal(size=n)
    a[::4] = 0
    return h, grad, m, yes, a


class SlopeFitTest(unittest.TestCase):
    def test_exact_small_fit_and_signed_amplitudes(self):
        h = np.array([[2, 0], [0, 4], [0, 0]], np.float32)
        grad = np.array([[3, 0], [0, 4], [12, 9]], np.float32)
        m = np.zeros(3, np.float32)
        yes = np.array([True, False, False])
        a = np.array([1.0, -1.0, 0.0])
        result = fit(h, grad, m, yes, a)
        self.assertEqual(set(result), {"vector", "direct", "mean"})
        for value in result.values():
            self.assertIsInstance(value, np.ndarray)
            self.assertEqual(value.dtype, np.float32)
        self.assertEqual(result["mean"].shape, ())
        np.testing.assert_array_equal(
            result["vector"], np.array([0.6, 0.8], np.float32)
        )
        slope = grad[:2].astype(float) @ result["vector"].astype(float)
        np.testing.assert_array_equal(result["direct"], (slope / 2).astype(np.float32))
        self.assertEqual(result["mean"], np.float32(slope.mean()))
        report = verify(h, grad, m, yes, a, result)
        self.assertEqual(report["activeRows"], 2)
        self.assertEqual(report["activeFraction"], 2 / 3)
        self.assertAlmostEqual(report["trainingDerivative"], -2.5, places=6)
        self.assertAlmostEqual(report["directDerivative"], -1.25, places=6)
        json.dumps(report, allow_nan=False)

    def test_primal_solution_and_finite_difference(self):
        for n, d in ((6, 19), (27, 6), (4, 1)):
            with self.subTest(n=n, d=d):
                self._check_derivative(n, d)

    def _check_derivative(self, n, d):
        h, grad, m, yes, a = inputs = _example(n, d)
        h[1] = h[2]
        h[3] = 0
        originals = [x.copy() for x in inputs]
        params = fit(*inputs)
        summary = verify(*inputs, params)
        for x, original in zip(inputs, originals, strict=True):
            np.testing.assert_array_equal(x, original)
        keep = a != 0
        v = params["vector"].astype(float)
        gradient = grad.astype(float)

        def loss(t):
            logits = m.astype(float) + t * a * (gradient @ v)
            return np.logaddexp(0, np.where(yes, -logits, logits)).sum()

        step = 1e-5
        self.assertLess(loss(step), loss(0.0))
        numerical = (loss(step) - loss(-step)) / (2 * step)
        np.testing.assert_allclose(numerical, summary["trainingDerivative"], rtol=1e-7)
        x = h[keep].astype(float)
        x /= np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
        true = gradient[keep] @ v
        primal = np.linalg.solve(x.T @ x + np.eye(d), x.T @ true)
        np.testing.assert_allclose(params["direct"], primal, rtol=2e-7, atol=1e-12)
        np.testing.assert_array_equal(params["mean"], np.float32(true.mean()))
        proxy = x @ params["direct"].astype(float)
        self.assertAlmostEqual(
            summary["directShiftRMSE"],
            np.sqrt(np.mean(((proxy - true) * a[keep]) ** 2)),
        )

    def test_inactive_rows_irrelevant(self):
        h, grad, m, yes, a = inputs = _example(11, 8)
        active = a != 0
        params = fit(*inputs)
        restricted = fit(*(x[active] for x in inputs))
        for name in params:
            np.testing.assert_array_equal(params[name], restricted[name])
        h[~active] = 1e15
        grad[~active] = 1e15
        m[~active] = 1000
        yes[~active] ^= True
        again = fit(*inputs)
        for name in params:
            np.testing.assert_array_equal(params[name], again[name])
        verify(*inputs, params)

    def test_large_margin_and_zero_design(self):
        h = np.zeros((2, 2), np.float32)
        grad = np.eye(2, dtype=np.float32)
        m = np.array([1200, -1200], np.float32)
        yes = np.array([False, True])
        a = np.array([1.0, -2.0])
        with np.errstate(over="raise"):
            params = fit(h, grad, m, yes, a)
            verify(h, grad, m, yes, a, params)
        np.testing.assert_array_equal(params["direct"], np.zeros(2))
        np.testing.assert_allclose(params["vector"], np.array([-1, -2]) / np.sqrt(5))

    def test_invalid_array_and_shape(self):
        for i in range(5):
            inputs = list(_example())
            params = fit(*inputs)
            for value in (inputs[i][:-1], inputs[i].astype(np.int64)):
                malformed = inputs.copy()
                malformed[i] = value
                with self.assertRaises(ValueError):
                    fit(*malformed)
                with self.assertRaises(ValueError):
                    verify(*malformed, params)
            if i != 3:
                inputs[i].flat[0] = np.nan
                with self.assertRaises(ValueError):
                    fit(*inputs)
                with self.assertRaises(ValueError):
                    verify(*inputs, params)

    def test_malformed_stored_parameters(self):
        for name in ("vector", "direct", "mean"):
            inputs = _example()
            params = fit(*inputs)
            for bad in (params[name].astype(float), params[name].reshape(-1, 1), None):
                with self.assertRaises(ValueError):
                    verify(*inputs, {**params, name: bad})
            if name == "vector":
                with self.assertRaises(ValueError):
                    verify(*inputs, {**params, name: -params[name]})
            params[name].flat[0] += 0.05
            with self.assertRaises(ValueError):
                verify(*inputs, params)
            params[name].flat[0] = np.inf
            with self.assertRaises(ValueError):
                verify(*inputs, params)

    def test_no_signal(self):
        h = np.ones((2, 3), np.float32)
        grad = h.copy()
        m = np.zeros(2, np.float32)
        yes = np.ones(2, bool)
        params = fit(h, grad, m, yes, np.ones(2))
        for amplitudes in ([0, 0], [1, -1], [1e-15, 0], [1e9, -1e9 + 1e-4]):
            a = np.array(amplitudes, dtype=np.float64)
            with self.assertRaises(ValueError):
                fit(h, grad, m, yes, a)
            with self.assertRaises(ValueError):
                verify(h, grad, m, yes, a, params)


if __name__ == "__main__":
    unittest.main()
