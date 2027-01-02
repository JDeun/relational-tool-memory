"""Hand-constructed directional write checks with no model or trial inputs."""

import json
import math
import unittest

import numpy as np
from rtm_repair_memodaydory_compass_write import apply, audit


class CompassWrite(unittest.TestCase):
    def setUp(self):
        self.h = np.array(
            [[[3, 4, 0], [0, -5, 12]], [[2, 1, -3], [0, 0, 0]]], dtype=np.float32
        )
        self.theta = np.array([0, 3, 4, 0.125], dtype=np.float32)
        self.scale = np.array([[1, -0.5], [0.3, 0.7]], dtype=np.float64)

    def test_exact_pair_budget_and_scalar_formula(self):
        args = self.h, self.theta, self.scale
        before = tuple(x.copy() for x in args)
        result = apply(*args)
        self.assertEqual(result["delta"].shape, self.h.shape)
        self.assertEqual(result["edited"].dtype, np.float64)
        self.assertEqual(result["direct"].dtype, np.float64)
        self.assertEqual(result["edited32"].dtype, np.float32)
        self.assertEqual(result["direct32"].dtype, np.float32)
        np.testing.assert_array_equal(result["norms"], [[5, 13], [math.sqrt(14), 0]])
        np.testing.assert_allclose(
            result["delta"][0], [[0, 0.15, 0.2], [0, -0.075, -0.1]], rtol=1e-14, atol=0
        )
        np.testing.assert_array_equal(result["delta"][1], 0)
        expected = [
            [
                (4.15 * 3 + 0.2 * 4) / math.sqrt(9 + 4.15**2 + 0.2**2) + 0.125,
                (-5.075 * 3 + 11.9 * 4) / math.sqrt(5.075**2 + 11.9**2) + 0.125,
            ],
            [-9 / math.sqrt(14) + 0.125, 0.125],
        ]
        for name in ("edited", "direct"):
            np.testing.assert_allclose(result[name], expected, rtol=1e-14, atol=1e-14)
        for x, old in zip(args, before, strict=True):
            np.testing.assert_array_equal(x, old)
        info = audit(result)
        self.assertEqual(info["endpoints"], 4)
        self.assertLess(info["maxAbsError64"], 1e-13)
        json.dumps(info, allow_nan=False)

    def test_disabled_rows_are_bitwise_unchanged(self):
        self.scale[:, 0] = 0
        self.scale[0, 1] = 0
        result = apply(self.h, self.theta, self.scale)
        for dtype, key, bits in (
            (np.float32, "edited32", np.uint32),
            (np.float64, "edited", np.uint64),
        ):
            x = self.h.astype(dtype)
            w = self.theta.astype(dtype)
            original = (
                x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), dtype(1e-12))
            ) @ w[:-1] + w[-1]
            np.testing.assert_array_equal(result[key].view(bits), original.view(bits))
        np.testing.assert_array_equal(result["delta"], 0)
        audit(result)

    def test_zero_and_sub_epsilon_axes(self):
        self.theta[:3] = 0
        self.theta[-1] = -0.25
        zero = apply(self.h, self.theta, self.scale)
        for key in ("edited", "direct", "edited32", "direct32"):
            np.testing.assert_array_equal(zero[key], -0.25)
        np.testing.assert_array_equal(zero["delta"], 0)
        audit(zero)
        h = np.array([[[1.0, 2.0, 0.0], [3.0, 4.0, 0.0]]], dtype=np.float32)
        theta = np.array([1e-14, 0.0, 0.0, 0.0], dtype=np.float32)
        tiny = apply(h, theta, self.scale[:1])
        self.assertAlmostEqual(
            tiny["delta"][0, 0, 0], 0.05 * math.sqrt(5) * float(theta[0]) / 1e-12
        )
        np.testing.assert_allclose(tiny["direct"], tiny["edited"], atol=0, rtol=2e-15)
        audit(tiny)

    def test_drift_report_and_decision_failures(self):
        self.theta[:] = 0
        result = apply(self.h, self.theta, self.scale)
        result["direct32"][0, 0] = np.float32(0.25)
        info = audit(result)
        self.assertEqual(info["thresholdMismatches32"], 1)
        self.assertEqual(info["signMismatches32"], 1)
        self.assertEqual(info["positiveMismatches32"], 1)
        self.assertEqual(info["maxAbsError32"], 0.25)
        result["direct"][0, 0] = -1e-15
        with self.assertRaisesRegex(ArithmeticError, "sign"):
            audit(result)
        result["edited"][0, 0] = -0.25
        result["direct"][0, 0] = np.nextafter(-0.25, 0.0)
        with self.assertRaisesRegex(ArithmeticError, "threshold"):
            audit(result)
        result["direct"][0, 0] = -0.3
        with self.assertRaisesRegex(ArithmeticError, "readouts"):
            audit(result)

    def test_invalid_shapes_dtypes_and_finite_values(self):
        h, w, s = self.h, self.theta, self.scale
        for args in (
            (h[:0], w, s[:0]),
            (h[:, :1], w, s),
            (h.astype(np.float64), w, s),
            (h, w[:-1], s),
            (h, w, s.astype(np.float32)),
            (h, w, s[:, 0]),
            (h, w, s * 2),
            (h, w * np.nan, s),
            (h, w, s * np.nan),
        ):
            with self.assertRaises(ValueError):
                apply(*args)
        result = apply(h, w, s)
        for broken in (
            None,
            {},
            dict(result, norms=-result["norms"]),
            dict(result, direct=result["direct32"]),
        ):
            with self.assertRaises(ValueError):
                audit(broken)
