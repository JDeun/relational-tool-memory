"""Check scalar controls with independent, fabricated endpoint calculations."""

import unittest

import numpy as np
from rtm_repair_memodaydory_cut_rule import amplitude, projected, score, tangent, unit


def _example(dtype=np.float64):
    x = np.arange(8 * 9, dtype=float).reshape(8, 9)
    g = (np.cos(x / 5) + np.sin(x / 7)).astype(dtype)
    b = np.linspace(-1.2, 0.9, 9)
    amp = np.array([0.1, -0.15, 0.0, 0.2, 0.0, -0.07, 0.01, -0.08])
    v = np.linspace(0.1, 0.9, 9) ** 2
    return g, b, amp, v


def _reference(x, b):
    return (x @ b) / np.sqrt((x * x).sum(axis=1))


class CutRuleTest(unittest.TestCase):
    def test_cap_sign_and_weaker_endpoint_selection(self):
        h = np.array(
            [[3, 4], [7, 0], [-10, 0], [6, 8], [0, -2], [4, 3], [4, -3], [1, 2]],
            np.float32,
        )
        w = np.array([2.0, 0.0])
        r = np.array([4.0, 0.0, 0.0, 0.0])
        expected = np.array([0.25, 0, 0, -0.5, 0.1, 0, 0, 0.05 * np.sqrt(5)])
        np.testing.assert_allclose(amplitude(h, w, r), expected, atol=1e-15)
        np.testing.assert_allclose(amplitude(h, w, -r), -expected, atol=1e-15)
        np.testing.assert_allclose(amplitude(h, -w, r), -expected, atol=1e-15)
        np.testing.assert_array_equal(unit(w), [1, 0])
        np.testing.assert_array_equal(unit(0 * w), [0, 0])
        np.testing.assert_array_equal(amplitude(h, 0 * w, r), 0)
        np.testing.assert_array_equal(amplitude(h, w, 0 * r), 0)

    def test_independent_pair_feature_formula(self):
        h, w, _, _ = _example()
        r = np.linspace(-0.6, 0.4, 2 * len(w))
        result = amplitude(h, w, r)
        self.assertEqual(result.dtype, np.float64)
        expected = np.zeros(8)
        for j in range(0, 8, 2):
            left, right = h[j : j + 2]
            ll, rr = np.linalg.norm(left), np.linalg.norm(right)
            a, b = left / ll, right / rr
            selected = int(abs(a @ w) > abs(b @ w))
            agreement = abs(a - b) @ r[: len(w)] + (a * b) @ r[len(w) :]
            polarity = np.sign((a, b)[1 - selected] @ w)
            expected[j + selected] = (
                polarity * np.clip(agreement, -1, 1) * min(ll, rr) / 20
            )
        np.testing.assert_allclose(result, expected, atol=1e-15)
        np.testing.assert_array_equal(unit(w), w / np.linalg.norm(w))

    def test_controls_and_centered_derivative(self):
        for dtype in (np.float32, np.float64):
            g, b, a, v = _example(dtype)
            for direction in (v, unit(v)):
                delta = a[:, None] * direction
                x = g.astype(float)
                base = _reference(x, b)
                exact = _reference(x + delta, b)
                step = 1e-5
                derivative = (
                    _reference(x + step * delta, b) - _reference(x - step * delta, b)
                ) / (2 * step)
                np.testing.assert_allclose(score(g, b), base, rtol=1e-13, atol=1e-14)
                np.testing.assert_allclose(
                    projected(g, b, a, direction), exact, rtol=1e-13, atol=1e-14
                )
                np.testing.assert_allclose(
                    tangent(g, b, a, direction), base + derivative, rtol=0, atol=1e-10
                )
                for method in (projected, tangent):
                    observed = method(g, b, a, direction)
                    self.assertEqual(observed.dtype, np.float64)
                    unchanged = a == 0
                    self.assertEqual(
                        observed[unchanged].tobytes(), score(g, b)[unchanged].tobytes()
                    )

    def test_cancelled_or_unreadable_direction(self):
        g = np.zeros((8, 2))
        g[:, 0] = 1
        v = np.array([1.0, 0.0])
        for method in (projected, tangent):
            for scale in (-1.0, -1.0 + 1e-10):
                with self.assertRaisesRegex(ValueError, "cancellation"):
                    method(g, v, np.full(8, scale), v)
            np.testing.assert_array_equal(method(g, v, np.ones(8), 0 * v), score(g, v))
        for bad in (0.0, 1e-300, 1e300):
            with self.assertRaises(ValueError):
                score(g * bad, v)

    def test_fail_closed_on_bad_shapes_and_nonfinite_values(self):
        g, b, a, v = _example()
        for func in (projected, tangent):
            for bad in (
                (g[:7], b, a, v),
                (g, b[:-1], a, v),
                (g, b, a[:, None], v),
                (g, b, a, v[:-1]),
                (g, b, a, v.astype(np.float32)),
                (g * np.nan, b, a, v),
                (g, b * np.inf, a, v),
                (g, b, a * np.nan, v),
                (g, b, a, v * np.nan),
            ):
                with self.assertRaises(ValueError):
                    func(*bad)
        with self.assertRaises(ValueError):
            amplitude(g, b, v)
        with self.assertRaises(ValueError):
            unit(b[:, None])
