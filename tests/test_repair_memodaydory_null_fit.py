"""Synthetic whole-scenario checks against primal and dual ridge solutions."""

import unittest

import numpy as np
from rtm_repair_memodaydory_null_fit import operators


def _example(d, dtype=np.float64):
    seq = np.arange(64 * d, dtype=float).reshape(64, d)
    x = (np.sin(seq * 0.11) + np.cos(seq**2 * 0.03)).astype(dtype)
    x[4] = 0
    # A permutation that deliberately places each scenario across batches.
    layout = np.arange(32).reshape(4, 8).T[:, ::-1]
    h = x.reshape(32, 2, d)[layout].reshape(8, 8, d)
    return x, h, layout


def _reference(x):
    unit = x.astype(np.float64)
    unit /= np.maximum(np.linalg.norm(unit, axis=1, keepdims=True), 1e-15)
    pairs = [
        np.r_[abs(a - b), a * b] for a, b in zip(unit[::2], unit[1::2], strict=True)
    ]
    return unit, np.array(pairs)


class NullFitTest(unittest.TestCase):
    def test_operator_against_direct_primal_and_dual(self):
        for d, dtype in ((5, np.float32), (73, np.float64)):
            x, h, layout = _example(d, dtype)
            before = h.copy()
            answer, relation = operators(h, layout)
            self.assertEqual(answer.shape, (64, 64))
            self.assertEqual(relation.shape, (32, 32))
            for op, features in zip((answer, relation), _reference(x), strict=True):
                self.assertEqual(op.dtype, np.float64)
                n = len(op)
                labels = np.where((np.arange(n) * 19) % 7 < 3, 1.0, -1.0)
                scores = op @ labels
                for group in np.split(np.arange(n), 8):
                    train = np.setdiff1d(np.arange(n), group)
                    X, Y = features[train], labels[train]
                    primal = np.linalg.solve(X.T @ X + np.eye(X.shape[1]), X.T @ Y)
                    dual = np.linalg.solve(X @ X.T + np.eye(len(X)), Y)
                    for w in (primal, X.T @ dual):
                        np.testing.assert_allclose(
                            scores[group], features[group] @ w, rtol=1e-11, atol=1e-12
                        )
            np.testing.assert_array_equal(h, before)

    def test_no_own_labels_even_with_duplicates(self):
        x, h, layout = _example(6)
        h[:] = x[0]
        for op in operators(h, layout):
            target = np.ones(len(op))
            for group in np.split(np.arange(len(op)), 8):
                np.testing.assert_array_equal(op[np.ix_(group, group)], 0)
                flipped = target.copy()
                flipped[group] = -1
                np.testing.assert_array_equal(
                    (op @ target)[group], (op @ flipped)[group]
                )
                self.assertFalse(np.array_equal(op @ target, op @ flipped))
            # Identical features give a constant off-block influence k/(1+Nk).
            k = 1.0 if len(op) == 64 else np.sum((x[0] / np.linalg.norm(x[0])) ** 4)
            n = len(op) * 7 // 8
            np.testing.assert_allclose(op @ target, n * k / (1 + n * k), atol=1e-13)

    def test_physical_permutation_zero_rows_and_extremes(self):
        x, h, layout = _example(4)
        for u, v in zip(
            operators(h, layout),
            operators(x.reshape(8, 8, 4), np.arange(32).reshape(8, 4)),
            strict=True,
        ):
            np.testing.assert_array_equal(u, v)
        for op in operators(np.zeros_like(h), layout):
            np.testing.assert_array_equal(op, 0)
        signed = np.sign(h)
        extremes = signed.copy()
        extremes[0] *= np.finfo(float).max
        extremes[1] *= np.nextafter(0.0, 1.0)
        for u, v in zip(
            operators(signed, layout), operators(extremes, layout), strict=True
        ):
            np.testing.assert_array_equal(u, v)

    def test_shape_dtype_and_slot_checks(self):
        _, h, layout = _example(3)
        for bad in (h[0], h[:, :7], h[:, :, :0], h.astype(np.float16), h * np.nan):
            with self.assertRaises(ValueError):
                operators(bad, layout)
        for bad in (layout.ravel(), layout.astype(float), layout + 1, layout * 0):
            with self.assertRaises(ValueError):
                operators(h, bad)
