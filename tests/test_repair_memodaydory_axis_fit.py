"""Synthetic signed ridge branches and train-only centering checks."""

import json
import unittest
from unittest.mock import patch

import numpy as np
from rtm_repair_memodaydory_axis_fit import MODES, audit, fit, predict
from rtm_repair_memodaydory_compass_fit import design


def toy():
    rng = np.random.default_rng(925)
    h = rng.normal(size=(13, 2, 8)).astype(np.float32)
    yes = np.array([[bool(i & 1), bool(i & 2)] for i in range(len(h))])
    signs = np.where(yes[:, 0] == yes[:, 1], 1, -1)
    return h, yes, signs


class AxisFit(unittest.TestCase):
    def test_both_branches_against_fresh_primal(self):
        h, yes, s = toy()
        x = design(h, s)
        for mode in MODES:
            w, centers = fit(h, yes, mode)
            self.assertEqual(w.shape, (2, 9))
            self.assertEqual(centers.shape, w.shape)
            self.assertEqual(w.dtype, np.float32)
            self.assertEqual(centers.dtype, np.float64)
            for i, sign in enumerate((1, -1)):
                rows = x[s == sign]
                if i == 0 and mode == "centered":
                    center = np.mean(rows, axis=0)
                    np.testing.assert_array_equal(center, centers[0])
                    rows -= center
                    rows /= np.sqrt((rows * rows).sum(axis=1, keepdims=True))
                else:
                    self.assertFalse(centers[i].any())
                target = 2 * yes[s == sign, 0].astype(float) - 1
                expected = np.linalg.solve(
                    np.eye(rows.shape[1]) + rows.T @ rows, rows.T @ target
                )
                np.testing.assert_array_equal(w[i], expected.astype(np.float32))
        separate = fit(h, yes, "separate")
        centered = fit(h, yes, "centered")
        np.testing.assert_array_equal(centered[0][1], separate[0][1])
        self.assertFalse(np.array_equal(centered[0][0], separate[0][0]))

    def test_held_queries_cannot_recenter(self):
        h, yes, s = toy()
        params = fit(h[4:], yes[4:], "centered")
        before = tuple(a.copy() for a in params)
        query = h[:4]
        signs = s[:4]
        x = design(query, signs)
        expected = []
        for row, sign in zip(x, signs, strict=True):
            group = int(sign < 0)
            if group == 0:
                row = row - params[1][0]
                row = row / max(np.linalg.norm(row), 1e-12)
            expected.append(row @ params[0][group].astype(float))
        values = predict(query, signs, params)
        self.assertEqual(values.dtype, np.float64)
        np.testing.assert_allclose(values, expected, atol=1e-14, rtol=1e-14)
        other = query.copy()
        other[1:] *= -2
        self.assertAlmostEqual(predict(other, signs, params)[0], values[0], places=13)
        for a, b in zip(params, before, strict=True):
            np.testing.assert_array_equal(a, b)

    def test_tiny_opposing_design_must_not_be_renormalized(self):
        h = np.zeros((1, 2, 1), dtype=np.float32)
        h[0, 0, 0] = 1e-30
        yes = np.array([[True, False]])
        s = np.array([-1])
        x = float(h[0, 0, 0]) / 1e-24
        expected = np.float32(x / (1.0 + x * x))
        for mode in MODES:
            params = fit(h, yes, mode)
            self.assertEqual(params[0][1, 0], expected)
            self.assertFalse(params[1].any())
            self.assertAlmostEqual(
                predict(h, s, params)[0], x * float(expected), places=22
            )

    def test_one_row_and_no_observation_branch(self):
        h = np.zeros((1, 2, 2), dtype=np.float32)
        yes = np.ones((1, 2), dtype=bool)
        w, c = fit(h, yes, "centered")
        self.assertFalse(w.any())
        np.testing.assert_array_equal(c[0], [0, 0, 1])
        self.assertFalse(c[1].any())
        separate = fit(h, yes, "separate")
        np.testing.assert_array_equal(separate[0][0], [0, 0, 0.5])
        self.assertFalse(separate[0][1].any())
        self.assertTrue(audit(h, yes, "centered", (w, c))["verified"])

    def test_exchange_restoration_and_isolation(self):
        h, yes, s = toy()
        for mode in MODES:
            before = h.copy(), yes.copy()
            params = fit(h, yes, mode)
            report = audit(h, yes, mode, params)
            self.assertEqual(json.loads(json.dumps(report, allow_nan=False)), report)
            self.assertTrue(report["verified"])
            self.assertTrue(report["branchIsolation"])
            self.assertTrue(report["restoredWeightExact"])
            self.assertTrue(report["restoredCentersExact"])
            self.assertTrue(report["restoredLogitsExact"])
            self.assertLess(report["maxUnroundedError"], 1e-12)
            self.assertGreater(report["editWeightChange"], 0)
            np.testing.assert_array_equal(h, before[0])
            np.testing.assert_array_equal(yes, before[1])
            np.testing.assert_allclose(
                predict(h[:, ::-1], s, params), s * predict(h, s, params), atol=1e-12
            )
            revised = yes.copy()
            revised[0] ^= True
            changed = fit(h, revised, mode)
            np.testing.assert_array_equal(changed[0][1], params[0][1])
            np.testing.assert_array_equal(changed[1], params[1])

    def test_bad_inputs_and_damaged_fit(self):
        h, yes, s = toy()
        mode = "centered"
        w, c = fit(h, yes, mode)
        for bad in ("bad", True, None):
            with self.assertRaises(ValueError):
                fit(h, yes, bad)
        for bad in (yes.astype(int), yes[:-1], yes[:, 0]):
            with self.assertRaises(ValueError):
                fit(h, bad, mode)
        for bad in (h.astype(float), h * np.nan, h[:, :1]):
            with self.assertRaises(ValueError):
                fit(bad, yes, mode)
        for bad in (
            None,
            (w,),
            (w[0], c),
            (w.astype(float), c),
            (w, c.astype(np.float32)),
            (w, c + 1),
            (w * np.nan, c),
        ):
            with self.assertRaises(ValueError):
                predict(h, s, bad)
        with self.assertRaises(ValueError):
            predict(h, s * 0, (w, c))
        with self.assertRaises(ValueError):
            audit(h, yes, mode, (-w, c))
        with self.assertRaises(ValueError):
            audit(h, yes, mode, (w, c * 0))
        original = np.linalg.svd

        def damaged(*args, **kwargs):
            u, singular, vt = original(*args, **kwargs)
            return u, singular * 0, vt

        with (
            patch.object(np.linalg, "svd", damaged),
            self.assertRaises(ArithmeticError),
        ):
            audit(h, yes, mode, (w, c))
