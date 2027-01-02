"""The optimum may lie strictly between using and ignoring a report feature."""

import unittest

import numpy as np
from rtm_repair_memodaydory_budget import predict as budget
from rtm_repair_memodaydory_continuous import evaluate, extrema, predict
from rtm_repair_memodaydory_continuouscheck import verify
from rtm_repair_memodaydory_cross import predict as earlier
from test_repair_memodaydory_cross import synthetic


class TestContinuous(unittest.TestCase):
    def test_exterior_stationary_and_tangent(self):
        for height in (1.0, 2.0):
            low, high, left, right = extrema(
                -0.95,
                np.array([0.0, 1.0]),
                np.array([-2.0, height]),
                np.array([4.0, 0.0]),
                1.0,
            )
            self.assertAlmostEqual(low, left)
            self.assertAlmostEqual(left, right)
            self.assertLess(right, 0)
            self.assertAlmostEqual(high, 0.05)

    def test_constant_kink_and_invalid(self):
        x = np.array
        self.assertEqual(
            extrema(1.0, x([1.0]), x([2.0]), x([0.0]), 1.0), (2.0, 2.0, 2.0, 2.0)
        )
        self.assertEqual(
            extrema(0.0, x([1.0]), x([-2.0]), x([4.0]), 1.0), (-1.0, 1.0, -1.0, 1.0)
        )
        # Constant vertical projection inside the ball beats both endpoints.
        _, high, left, right = extrema(
            -0.48, x([0.0, 1.0]), x([-3.0, 0.5]), x([5.0, 0.0]), 1.0
        )
        self.assertAlmostEqual(high, 0.02)
        self.assertLess(max(left, right), 0)
        with self.assertRaises(ValueError):
            extrema(0.0, x([1.0]), x([1.0]), x([1.0]), 0.0)

    def test_random_interior_and_exterior(self):
        rng = np.random.default_rng(5485)
        alpha = np.linspace(0, 1, 2049)
        for d in (1, 4):
            for _ in range(40):
                g, v, w = rng.normal(size=(3, d))
                radius = rng.uniform(0.1, 2.0)
                low, high, _, _ = extrema(1.0, g, v, w, radius)
                points = v + alpha[:, None] * w
                grid = 1 + (points @ g) * radius / np.maximum(
                    radius, np.linalg.norm(points, axis=1)
                )
                tol = np.linalg.norm(w) * np.linalg.norm(g) / 4096 + 1e-12
                self.assertTrue(-1e-12 <= grid.min() - low <= tol)
                self.assertTrue(-1e-12 <= high - grid.max() <= tol)

    def test_blind_bounds(self):
        raw, y, group = synthetic()
        raw["norm"][:] = np.linspace(3, 17, 64)
        prior = budget(raw, y, group, earlier(raw, y, group))
        arrays = predict(raw, group, prior)
        check, lower, upper = verify(raw, group, prior, arrays)
        self.assertTrue(check["reproduced"])
        verdict = evaluate(y.astype(bool), arrays, lower, upper)
        self.assertEqual(verdict["newHits"][:2], [0, 0])
        for k in arrays:
            modified = arrays[k].copy()
            modified[0, 0] += 1
            with (
                self.subTest(k=k),
                self.assertRaises((AssertionError, ValueError, ArithmeticError)),
            ):
                verify(raw, group, prior, {**arrays, k: modified})
