"""Independent primal and permutation checks with fabricated spans only."""

import math
import unittest

import numpy as np
from rtm_repair_memodaydory_sprout_fit import fit, move


def _sample():
    z = np.arange(8 * 8 * 5, dtype=float).reshape(8, 8, 5)
    record = np.sin(z * 0.37)
    question = np.cos(z * z * 0.015)
    h1 = np.sin(z * z * 0.03 + 1).astype(np.float32)
    record[1, 0] = 0
    question[4, 2] = 0
    h1[6, 7] = 0
    y = np.arange(64).reshape(8, 8) ** 2 % 37 < 19
    return record, question, h1, y


def _unit(v):
    return v / (np.linalg.norm(v) or 1.0)


def _oracle(record, question, h1):
    xs = []
    for a, b in zip(record.reshape(64, -1), question.reshape(64, -1), strict=True):
        u, v = _unit(a), _unit(b)
        xs.append(_unit(np.r_[u, v, _unit(u * v), _unit(abs(u - v))]))
    pairs = [np.r_[abs(a - b), a * b] for a, b in zip(xs[::2], xs[1::2], strict=True)]
    late = [_unit(z.astype(float)) for z in h1.reshape(64, -1)]
    return (
        np.array(xs).reshape(8, 8, -1),
        np.array(pairs).reshape(8, 4, -1),
        np.array(late).reshape(8, 8, -1),
    )


def _primal(x, y, keep):
    data = x[keep].reshape(-1, x.shape[-1])
    labels = 2.0 * y[keep].ravel() - 1
    return np.linalg.solve(data.T @ data + np.eye(x.shape[-1]), data.T @ labels)


def _apply(p, norm):
    return move(p["level"], p["relation"], p["weight"], p["scales"], norm)


class SproutFitTest(unittest.TestCase):
    def test_independent_nested_primal(self):
        a, b, h, y = _sample()
        p = fit(a, b, h, y)
        self.assertEqual(set(p), {"level", "relation", "late", "weight", "scales"})
        for x in p.values():
            self.assertEqual(x.dtype, np.float64)
        individual, pair, late = _oracle(a, b, h)
        same = y[:, ::2] == y[:, 1::2]
        for col, (name, x, target) in enumerate(
            (("level", individual, y), ("relation", pair, same), ("late", late, y))
        ):
            for i in range(8):
                outer = [j for j in range(8) if j != i]
                w = _primal(x, target, outer)
                if name == "late":
                    np.testing.assert_allclose(
                        p["weight"][i], w, atol=1e-12, rtol=1e-12
                    )
                np.testing.assert_allclose(p[name][i], x[i] @ w, atol=1e-12, rtol=1e-12)
                inner = []
                for j in outer:
                    six = [k for k in outer if j != k]
                    inner.extend(x[j] @ _primal(x, target, six))
                self.assertAlmostEqual(
                    p["scales"][i, col], np.sqrt(np.mean(np.square(inner))), places=12
                )

    def test_no_own_labels_or_calibration_leakage(self):
        a, b, h, y = _sample()
        ref = fit(a, b, h, y)
        for i in (0, 4, 7):
            changed = y.copy()
            changed[i, ::2] ^= True
            after = fit(a, b, h, changed)
            for key in ref:
                np.testing.assert_array_equal(after[key][i], ref[key][i])
            x, q, z = a.copy(), b.copy(), h.copy()
            x[i], q[i], z[i] = -x[i], q[i, ::-1].copy(), z[i, ::-1].copy()
            shifted = fit(x, q, z, y)
            for key in ("weight", "scales"):
                np.testing.assert_array_equal(shifted[key][i], ref[key][i])

    def test_scalar_interaction_and_exchange(self):
        a, b, h, y = _sample()
        ref = fit(a, b, h, y)
        norm = 0.1 + np.arange(64).reshape(8, 8) / 31
        effect = _apply(ref, norm)
        self.assertEqual(
            set(effect), {"unary", "message", "joint", "amplitude", "delta"}
        )
        for value in effect.values():
            self.assertEqual(value.dtype, np.float64)
        for i in range(8):
            t, u, _ = ref["scales"][i]
            for j in range(8):
                other = j + 1 if not j % 2 else j - 1
                s = ref["level"][i, j]
                v = ref["level"][i, other]
                r = ref["relation"][i, j // 2]
                m = math.atanh(
                    math.tanh(r / math.hypot(r, u)) * math.tanh(v / math.hypot(v, t))
                )
                own = s / math.hypot(s, t)
                amp = 0.05 * min(norm[i, j], norm[i, other]) * m
                self.assertAlmostEqual(effect["unary"][i, j], own)
                self.assertAlmostEqual(effect["message"][i, j], m)
                self.assertAlmostEqual(effect["joint"][i, j], own + m)
                self.assertAlmostEqual(effect["amplitude"][i, j], amp)
                np.testing.assert_allclose(
                    effect["delta"][i, j], amp * _unit(ref["weight"][i]), atol=1e-14
                )
        rows = [3, 2, 6, 7, 1, 0, 5, 4]
        changed = fit(a[:, rows], b[:, rows], h[:, rows], y[:, rows])
        flipped = _apply(changed, norm[:, rows])
        for key in effect:
            np.testing.assert_allclose(
                flipped[key], effect[key][:, rows], atol=1e-12, rtol=1e-12
            )

    def test_zero_rows_scales_and_direction(self):
        a, b, h, y = _sample()
        p = fit(0 * a, 0 * b, 0 * h, y)
        for value in p.values():
            np.testing.assert_array_equal(value, 0)
        n = np.ones((8, 8))
        got = fit(a, b, h, y)
        for key in ("level", "relation", "scales", "weight"):
            result = _apply({**got, key: got[key] * 0}, n)
            np.testing.assert_array_equal(result["delta"], 0)
        n[:, 0] = 0
        np.testing.assert_array_equal(_apply(got, n)["delta"][:, :2], 0)

    def test_invalid_inputs(self):
        a, b, h, y = _sample()
        for args in (
            (a[:7], b, h, y),
            (a, b.astype(np.float32), h, y),
            (a, b, h.astype(float), y),
            (a, b, h, y.astype(int)),
            (a, np.nan * b, h, y),
        ):
            with self.assertRaises(ValueError):
                fit(*args)
        p = fit(a, b, h, y)
        n = np.ones((8, 8))
        for bad in (
            {"weight": a},
            {"relation": n},
            {"scales": -p["scales"]},
            {"level": n * np.nan},
        ):
            with self.assertRaises(ValueError):
                _apply({**p, **bad}, n)
        with self.assertRaises(ValueError):
            _apply(p, -n)
