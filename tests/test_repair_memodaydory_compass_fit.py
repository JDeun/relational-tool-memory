"""Synthetic checks of normalized pair geometry and reversible unit ridge."""

import json
import unittest
from unittest.mock import patch

import numpy as np
from rtm_repair_memodaydory_compass_fit import audit, design, fit, predict


def synthetic(n=11, width=7):
    rng = np.random.default_rng(5687)
    h = rng.normal(size=(n, 2, width)).astype(np.float32)
    yes = np.array([[bool(i & 1), bool(i & 2)] for i in range(n)])
    return h, yes


class CompassFit(unittest.TestCase):
    def test_hand_geometry_and_signed_intercept(self):
        h = np.array(
            [
                [[3, 0], [0, 4]],
                [[3, 0], [0, 4]],
                [[-7, 0], [-1, 0]],
                [[0, 0], [0, 0]],
                [[1, 0], [-8, 0]],
            ],
            dtype=np.float32,
        )
        signs = np.array([1, -1, -1, 1, 1], dtype=np.int8)
        expected = np.array(
            [
                np.array([1, 1, 2]) / np.sqrt(6),
                np.array([1, -1, 0]) / np.sqrt(2),
                [0, 0, 0],
                [0, 0, 1],
                [0, 0, 1],
            ]
        )
        x = design(h, signs)
        self.assertEqual(x.dtype, np.float64)
        np.testing.assert_allclose(x, expected, rtol=1e-14, atol=0)
        weight = np.array([3, 4, -0.5], dtype=np.float32)
        scores = predict(h, signs, weight)
        self.assertEqual(scores.dtype, np.float64)
        np.testing.assert_allclose(scores, expected @ weight)
        np.testing.assert_allclose(predict(h[:, ::-1], signs, weight), signs * scores)

    def test_both_normalization_floors(self):
        h = np.zeros((2, 2, 1), dtype=np.float32)
        h[0, 0, 0] = 1e-29
        h[1, 1, 0] = 1e-14
        x = design(h, np.array([-1, 1], dtype=np.float32))
        self.assertAlmostEqual(x[0, 0], float(h[0, 0, 0]) / 1e-24, places=17)
        self.assertEqual(x[0, 1], 0)
        ratio = float(h[1, 1, 0]) / 1e-12
        np.testing.assert_allclose(
            x[1], [ratio / np.hypot(ratio, 2), 2 / np.hypot(ratio, 2)]
        )

    def test_intercept_regularization_and_zero_design(self):
        h = np.zeros((1, 2, 2), dtype=np.float32)
        for answer in (True, False):
            yes = np.array([[answer, answer]])
            w = fit(h, yes)
            self.assertEqual(w.dtype, np.float32)
            np.testing.assert_array_equal(w, [0, 0, 0.5 if answer else -0.5])
            self.assertTrue(audit(h, yes, w)["verified"])
        yes = np.array([[True, False]])
        np.testing.assert_array_equal(fit(h, yes), [0, 0, 0])

    def test_fresh_primal_fit_both_aspect_ratios_and_recovery(self):
        for n, width in ((11, 7), (6, 21)):
            h, yes = synthetic(n, width)
            saved = h.copy(), yes.copy()
            signs = np.where(yes[:, 0] == yes[:, 1], 1, -1)
            x = design(h, signs)
            target = 2.0 * yes[:, 0] - 1.0
            reference = np.linalg.solve(np.eye(width + 1) + x.T @ x, x.T @ target)
            w = fit(h, yes)
            self.assertEqual(w.shape, (width + 1,))
            np.testing.assert_array_equal(w, reference.astype(np.float32))
            report = audit(h, yes, w)
            self.assertEqual(report, json.loads(json.dumps(report, allow_nan=False)))
            self.assertTrue(report["roundedExact"])
            self.assertTrue(report["restoredWeightExact"])
            self.assertTrue(report["restoredLogitsExact"])
            self.assertLess(report["maxUnroundedError"], 1e-12)
            self.assertLess(report["maxFitSwapError"], 1e-7)
            self.assertLess(report["maxQuerySwapError"], 1e-12)
            self.assertGreater(report["editWeightChange"], 0)
            self.assertGreater(report["editLogitChange"], 0)
            np.testing.assert_array_equal(h, saved[0])
            np.testing.assert_array_equal(yes, saved[1])

    def test_independent_audit_detects_damage(self):
        h, yes = synthetic()
        w = fit(h, yes)
        wrong = w.copy()
        wrong[0] = np.nextafter(wrong[0], np.float32(np.inf))
        with self.assertRaises(ValueError):
            audit(h, yes, wrong)
        svd = np.linalg.svd

        def bad_svd(*args, **kwargs):
            u, singular, vt = svd(*args, **kwargs)
            return u, singular * 0, vt

        with (
            patch.object(np.linalg, "svd", bad_svd),
            self.assertRaises(ArithmeticError),
        ):
            audit(h, yes, w)

    def test_malformed_inputs(self):
        h, yes = synthetic()
        s = np.ones(len(h))
        w = fit(h, yes)
        for bad in (h[:0], h[:, :, :0], h[:, :1], h[0], h.astype(float), h * np.nan):
            with self.assertRaises(ValueError):
                design(bad, s)
        for bad in (s[:-1], s[:, None], s.astype(bool), s * 0, s * np.inf, s * 2):
            with self.assertRaises(ValueError):
                design(h, bad)
        for bad in (yes[:-1], yes.astype(int), yes[:, 0], None):
            with self.assertRaises(ValueError):
                fit(h, bad)
        for bad in (w[:-1], w.astype(float), w[:, None], w * np.nan, None):
            with self.assertRaises(ValueError):
                predict(h, s, bad)
