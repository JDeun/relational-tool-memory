"""Fabricated primal solutions, message geometry and pair symmetry."""

import unittest

import numpy as np
from rtm_repair_memodaydory_capsule_fit import fit, propose


def _sample(dtype=np.float64):
    index = np.arange(5 * 8 * 7).reshape(5, 8, 7)
    h = np.cos(0.39 * index + 0.011 * index**2).astype(dtype)
    y = (np.arange(40).reshape(5, 8) ** 2 % 13) < 6
    return h, y


def _primal(x, y):
    return np.linalg.solve(x.T @ x + np.eye(x.shape[1]), x.T @ (2.0 * y - 1.0))


def _row_oracle(h, w, r):
    rows = h.astype(float)
    norms = np.linalg.norm(rows, axis=1)
    x = rows / np.where(norms > 0, norms, 1)[:, None]
    result = {key: [] for key in ("level", "relation", "message", "delta")}
    for i in range(8):
        j = i + 1 if i % 2 == 0 else i - 1
        a, b = x[i], x[j]
        rel = np.r_[abs(a - b), a * b] @ r
        m = np.tanh(rel) * np.tanh(b @ w)
        u = w / (np.linalg.norm(w) or 1)
        raw = m * u + np.tanh(rel) * (b - (a @ b) * a)
        cap = 0.05 * min(norms[i], norms[j])
        result["level"].append(a @ w)
        if i % 2 == 0:
            result["relation"].append(rel)
        result["message"].append(m)
        result["delta"].append(cap * raw / max(1.0, np.linalg.norm(raw)))
    return result


class CapsuleFitTest(unittest.TestCase):
    def test_independent_primal_and_scalar_formula(self):
        for dtype in (np.float32, np.float64):
            h, y = _sample(dtype)
            w, r = fit(h[:-1], y[:-1])
            x = h[:-1].astype(float).reshape(-1, 7)
            x /= np.linalg.norm(x, axis=1, keepdims=True)
            a, b = x[::2], x[1::2]
            features = np.column_stack((abs(a - b), a * b))
            agreement = y[:-1, ::2] == y[:-1, 1::2]
            np.testing.assert_allclose(w, _primal(x, y[:-1].ravel()), atol=1e-13)
            np.testing.assert_allclose(
                r, _primal(features, agreement.ravel()), atol=1e-13
            )
            kept = h[-1].copy()
            trace = propose(h[-1], w, r)
            oracle = _row_oracle(h[-1], w, r)
            self.assertEqual(set(trace), set(oracle))
            for key, value in trace.items():
                self.assertEqual(value.dtype, np.float64)
                np.testing.assert_allclose(value, oracle[key], rtol=1e-12, atol=1e-14)
            np.testing.assert_array_equal(h[-1], kept)

    def test_pair_permutation_reversal_removal_and_scaling(self):
        h, y = _sample()
        w, r = fit(h[:-1], y[:-1])
        x = h[-1]
        rows = [7, 6, 2, 3, 1, 0, 4, 5]
        before = propose(x, w, r)
        after = propose(x[rows], w, r)
        reverse = propose(x, w, -r)
        erase = propose(x, w, 0 * r)
        self.assertGreater(np.linalg.norm(before["delta"]), 0)
        for key, values in before.items():
            perm = [3, 1, 0, 2] if key == "relation" else rows
            np.testing.assert_allclose(after[key], values[perm], atol=1e-14)
            if key != "level":
                np.testing.assert_allclose(reverse[key], -values, atol=1e-14)
                np.testing.assert_array_equal(erase[key], 0)
        np.testing.assert_allclose(
            propose(4 * x, w, r)["delta"], 4 * before["delta"], atol=1e-14
        )

    def test_geometry_cap_and_zero_direction(self):
        h = np.tile([[2.0, 0.0], [0.0, 5.0]], (4, 1))
        w = np.full(2, 30.0)
        r = np.full(4, 30.0)
        delta = propose(h, w, r)["delta"]
        np.testing.assert_allclose(np.linalg.norm(delta, axis=1), 0.1, atol=1e-15)
        trace = propose(h, w * 0, r)
        np.testing.assert_array_equal(trace["message"], 0)
        np.testing.assert_allclose(
            trace["delta"], np.tile([[0.0, 0.1], [0.1, 0.0]], (4, 1))
        )
        np.testing.assert_array_equal((trace["delta"] * h).sum(axis=1), 0)
        h[0] = 0
        np.testing.assert_array_equal(propose(h, w, r)["delta"][:2], 0)
        h[2] = h[3]
        np.testing.assert_array_equal(propose(h, w * 0, r)["delta"][2:4], 0)
        np.testing.assert_array_equal(propose(h * 0, w, r)["delta"], 0)

    def test_extreme_states_and_invalid_arguments(self):
        h, y = _sample()
        w, r = fit(h, y)
        x = np.sign(h[0]) * np.finfo(float).max
        self.assertTrue(np.isfinite(propose(x, w, r)["delta"]).all())
        for args in (
            (h, w, r),
            (h[0, :7], w, r),
            (h[0].astype(np.float16), w, r),
            (h[0] * np.nan, w, r),
            (h[0], w[:-1], r),
            (h[0], w, r.astype(np.float32)),
            (h[0], w, r * np.nan),
            (h[0], w, w),
        ):
            with self.assertRaises(ValueError):
                propose(*args)
        for args in (
            (h[:0], y[:0]),
            (h, y.astype(int)),
            (h[:, :7], y[:, :7]),
            (h * np.nan, y),
        ):
            with self.assertRaises(ValueError):
                fit(*args)
