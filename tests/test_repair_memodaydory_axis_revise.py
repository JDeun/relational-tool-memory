"""Synthetic centered-axis revisions against direct primal ridge fits."""

import json
import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaydory_axis_revise as study
from rtm_repair_memodaydory_compass_fit import design


def toy():
    rng = np.random.default_rng(735)
    # Unsorted, interleaved scenarios and reversed question order.
    groups = np.tile(np.array([42, 3, 11], dtype=np.int64), 4)
    kinds = np.repeat(np.array([1, 0, 1, 0], dtype=np.int64), 3)
    yes = np.stack((groups == 11, (groups == 11) ^ (kinds == 1)), axis=1)
    train = rng.normal(size=(12, 2, 7)).astype(np.float32)
    test = rng.normal(size=(6, 2, 7)).astype(np.float32)
    z = rng.normal(size=(52, len(test)))
    z[:, 0] = 0.0
    # Same-negative then opposing (-,+) is code 8, (+,+) then (+,-) code 7.
    z[[2 + 8, 19 + 7, 36 + 8]] = z[0]
    return train, test, yes, groups, kinds, z


def primal(h, test, labels, scores):
    signs = np.where(labels[:, 0] == labels[:, 1], 1, -1)
    query = np.where(scores > 0, -1, 1)
    x, q = design(h, signs), design(test, query)
    result = np.zeros(len(q))
    for s in (-1, 1):
        a, b = x[signs == s], q[query == s]
        target = np.where(labels[signs == s, 0], 1.0, -1.0)
        if s > 0 and len(a):
            center = a.mean(axis=0)
            for rows in (a, b):
                rows -= center
                rows /= np.maximum(np.linalg.norm(rows, axis=1, keepdims=True), 1e-12)
        w = np.linalg.solve(a.T @ a + np.eye(a.shape[1]), a.T @ target)
        result[query == s] = b @ w.astype(np.float32).astype(np.float64)
    return result


class AxisRevisions(unittest.TestCase):
    def test_every_variant_and_exact_restoration(self):
        args = toy()
        train, test, yes, groups, kinds, z = args
        before = [a.copy() for a in args]
        raw = study.stress(*args)
        plan = [(-1, -2)] + [(g, i) for g in (3, 11, 42) for i in range(-1, 16)]
        self.assertEqual(raw["manifest"].dtype, np.int64)
        self.assertEqual(raw["restored"].dtype, np.bool_)
        self.assertEqual(raw["p"].dtype, np.float64)
        np.testing.assert_array_equal(raw["manifest"], plan)
        np.testing.assert_array_equal(np.flatnonzero(raw["restored"]), [0, 10, 26, 44])
        for v, (g, code) in enumerate(plan):
            keep = groups != g if code == -1 else np.ones(len(yes), dtype=bool)
            labels = yes.copy()
            if code >= 0:
                for kind in range(2):
                    question = (groups == g) & (kinds == kind)
                    labels[question] = [
                        bool(code & (1 << (2 * kind + j))) for j in (0, 1)
                    ]
            expected = primal(train[keep], test, labels[keep], z[v])
            np.testing.assert_allclose(raw["p"][v], expected, atol=2e-11, rtol=2e-11)
            if raw["restored"][v]:
                self.assertEqual(raw["p"][v].tobytes(), raw["p"][0].tobytes())
        with (
            patch.object(study.axis, "fit", side_effect=AssertionError),
            patch.object(study.axis, "predict", side_effect=AssertionError),
        ):
            report = study.audit(*args, raw)
        self.assertEqual(report, json.loads(json.dumps(report, allow_nan=False)))
        self.assertEqual(report["variants"], 52)
        self.assertEqual(report["restored"], 4)
        self.assertTrue(report["verified"])
        for observed, original in zip(args, before, strict=True):
            np.testing.assert_array_equal(observed, original)

    def test_query_sign_changes_do_not_leak_between_variants(self):
        args = toy()
        z = args[-1].copy()
        z[1] = np.where(z[1] > 0, -1, 1)
        baseline = study.stress(*args)["p"]
        other = study.stress(*args[:-1], z)["p"]
        self.assertFalse(np.array_equal(baseline[1], other[1]))
        np.testing.assert_array_equal(baseline[0], other[0])
        np.testing.assert_array_equal(baseline[2:], other[2:])

    def test_one_group_zero_fit_and_strict_boundary_checks(self):
        h = np.array(
            [[[1], [-1]], [[1], [-1]], [[1], [-1]], [[1], [1]]], dtype=np.float32
        )
        labels = np.array([[1, 0], [1, 0], [0, 1], [0, 1]], dtype=bool)
        groups = np.zeros(4, dtype=np.int64)
        kinds = np.array([0, 0, 1, 1], dtype=np.int64)
        args = h, h[:1], labels, groups, kinds, np.ones((18, 1))
        raw = study.stress(*args)
        p = raw["p"]
        self.assertEqual(p[0, 0], 0.25)
        self.assertEqual(p[1, 0], 0.0)
        self.assertTrue(study.audit(*args, raw)["verified"])
        p[1, 0] = 1e-12
        with self.assertRaisesRegex(ValueError, "Sign mismatch"):
            study.audit(*args, raw)
        p[1, 0] = 0.0
        p[raw["restored"], 0] = np.nextafter(0.25, 0.0)
        with self.assertRaisesRegex(ValueError, "Threshold mismatch"):
            study.audit(*args, raw)

    def test_detects_corruption_and_changed_restoration(self):
        args = toy()
        raw = study.stress(*args)
        for key, index, replacement in (
            ("manifest", (1, 0), 7),
            ("restored", 1, True),
            ("p", (2, 1), 3.0),
            ("p", (10, 2), np.nextafter(raw["p"][10, 2], np.inf)),
        ):
            changed = {name: a.copy() for name, a in raw.items()}
            changed[key][index] = replacement
            with self.assertRaises(ValueError):
                study.audit(*args, changed)
        z = args[-1].copy()
        z[10, 1] += 0.01
        with self.assertRaises(ValueError):
            study.stress(*args[:-1], z)
        with self.assertRaises(ValueError):
            study.audit(*args[:-1], z, raw)

        original_fit = study.axis.fit
        calls = 0

        def damaged(*values):
            nonlocal calls
            w, center = original_fit(*values)
            if calls == 10:
                center[0, 0] = np.nextafter(center[0, 0], np.inf)
            calls += 1
            return w, center

        with (
            patch.object(study.axis, "fit", damaged),
            self.assertRaises(ArithmeticError),
        ):
            study.stress(*args)

    def test_invalid_inputs(self):
        train, test, yes, groups, kinds, z = args = toy()
        mismatched = yes.copy()
        mismatched[0, 1] ^= True
        for i, bad in (
            (0, train.astype(float)),
            (0, train[:, :1]),
            (1, test[:, :, :-1]),
            (1, test * np.nan),
            (2, mismatched),
            (2, yes.astype(int)),
            (3, groups.astype(np.int32)),
            (3, -groups),
            (4, kinds + 1),
            (4, kinds * 0),
            (5, z[:-1]),
            (5, z.astype(np.float32)),
            (5, np.full_like(z, np.inf)),
        ):
            invalid = list(args)
            invalid[i] = bad
            with self.assertRaises(ValueError):
                study.stress(*invalid)
