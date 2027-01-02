"""Primal and held-tool checks with synthetic vectors only."""

import unittest

import numpy as np
from rtm_repair_memodaydory_recap_fit import balanced, fold


def _primal(x, y):
    weights = np.where(y, len(y) / (2 * y.sum()), len(y) / (2 * (~y).sum()))
    lhs = x.T @ (weights[:, None] * x) + np.eye(x.shape[1])
    rhs = x.T @ (weights * np.where(y, 1.0, -1.0))
    return np.linalg.solve(lhs, rhs)


def _panel():
    rng = np.random.default_rng(983211)
    h = rng.standard_normal((8, 16, 7)).astype(np.float32)
    h[0, 0] = 0
    h[2, 3] = h[2, 2]
    h[6, 14:] = 0
    y = rng.random(h.shape[:2]) < 0.21
    return h, y


class RecapFitTest(unittest.TestCase):
    def test_unbalanced_and_rank_deficient(self):
        x = np.array([[1, 2], [0, 0], [1, 2], [3, 6], [-1, -2]], dtype=np.float64)
        y = np.array([False, False, False, True, False])
        result = balanced(x, y)
        self.assertEqual(result.shape, (2,))
        self.assertEqual(result.dtype, np.float64)
        np.testing.assert_allclose(result, _primal(x, y), atol=1e-12, rtol=1e-12)
        np.testing.assert_allclose(balanced(x, ~y), -result, atol=1e-12, rtol=1e-12)

    def test_single_class_and_zero_features(self):
        x = np.arange(18, dtype=np.float64).reshape(6, 3)
        for label in (False, True):
            w = balanced(x, np.full(6, label))
            np.testing.assert_array_equal(w, np.zeros(3))
        np.testing.assert_array_equal(
            balanced(np.zeros_like(x), np.arange(6) < 2), np.zeros(3)
        )

    def test_fold_primal(self):
        h, y = _panel()
        x = h.astype(np.float64)
        length = np.linalg.norm(x, axis=-1, keepdims=True)
        x = x / np.where(length == 0, 1, length)
        left, right = x[:, ::2], x[:, 1::2]
        pairs = np.concatenate((np.abs(left - right), left * right), axis=-1)
        same = y[:, ::2] == y[:, 1::2]
        for index in range(8):
            keep = np.arange(8) != index
            result = fold(h, y, index)
            for state, label, weight, score in (
                (x, y, "w", "individual"),
                (pairs, same, "r", "relation"),
            ):
                width = state.shape[-1]
                w = _primal(state[keep].reshape(-1, width), label[keep].ravel())
                expected = state[index] @ w
                for k, value in ((weight, w), (score, expected)):
                    self.assertEqual(result[k].shape, value.shape)
                    np.testing.assert_allclose(result[k], value, atol=1e-11, rtol=1e-11)

    def test_no_self_leakage(self):
        h, y = _panel()
        held = 4
        changed = y.copy()
        changed[held, ::2] ^= True
        before = fold(h, y, held)
        after = fold(h, changed, held)
        for k in ("individual", "relation", "w", "r"):
            np.testing.assert_array_equal(before[k], after[k])

    def test_swap_every_pair(self):
        h, y = _panel()
        swap = np.arange(16) ^ 1
        before = fold(h, y, 6)
        after = fold(h[:, swap], y[:, swap], 6)
        for k in ("w", "r", "relation"):
            np.testing.assert_allclose(before[k], after[k], atol=1e-11, rtol=1e-11)
        np.testing.assert_allclose(
            before["individual"][swap], after["individual"], atol=1e-11, rtol=1e-11
        )
